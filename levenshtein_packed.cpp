// Exact byte Levenshtein distances with the packed SIMD algorithm (CPU + GPU through Alpaka).
#include "backendRegistry.hpp"

#include <alpaka/alpaka.hpp>
#include <alpaka/intrinsic.hpp>
#include <alpaka/onAcc/warp.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace alpaka;
using namespace lev::alpaka;
using onAcc::concepts::Acc;
using Byte = unsigned char;
using Size = std::size_t;
using Bits64 = std::uint64_t;

constexpr Size pairs(Size count) noexcept { return count * (count - 1) / 2; }

template<std::unsigned_integral T>
ALPAKA_FN_HOST_ACC constexpr T triangle(T count, T i, T j) {
    return i * (2 * count - 1 - i) / 2 + j - i - 1;
}

template<alpaka::concepts::Simd V>
constexpr auto complementSimd(V const& rows) {
    using Block = alpaka::GetValueType_t<V>;
    return rows ^ V::fill(std::numeric_limits<Block>::max());
}

// ---------------------------------------------------------------------------
// Shared host preparation: word metadata, dense byte classes, uniform counts.
// ---------------------------------------------------------------------------

struct WordInfo {
    std::string_view bytes;
    Size index = 0;
    std::array<std::uint64_t, 4> support{};
    std::uint64_t hash = 1469598103934665603ull;
    bool uniform = false;
    Byte uniformChar = 0;
};

struct DenseMap {
    std::array<Byte, 256> id{};
    unsigned classes = 0;
};

void prepareHost(char** input, Size count, std::vector<WordInfo>& words,
                 std::vector<std::uint32_t>& uniformCounts, std::array<int, 256>& uniformIdx,
                 DenseMap& dense) {
    words.resize(count);
    std::array<int, 256> byteId;
    byteId.fill(-1);
    int present = 0;
    uniformIdx.fill(-1);
    unsigned uniformCount = 0;

    for (Size i = 0; i < count; ++i) {
        WordInfo& wi = words[i];
        std::string_view w{input[i]};
        wi.bytes = w;
        wi.index = i;
        wi.support = {};
        wi.hash = 1469598103934665603ull;
        wi.uniform = true;
        wi.uniformChar = 0;
        Byte first = 0;
        if (!w.empty()) {
            first = static_cast<Byte>(w.front());
            wi.uniformChar = first;
        }
        for (char ch : w) {
            Byte c = static_cast<Byte>(ch);
            if (c != first) wi.uniform = false;
            wi.support[c >> 6] |= std::uint64_t{1} << (c & 63);
            wi.hash = (wi.hash ^ c) * 1099511628211ull;
            if (byteId[c] < 0) byteId[c] = present++;
        }
        if (wi.uniform && !w.empty() && uniformIdx[first] < 0) {
            uniformIdx[first] = static_cast<int>(uniformCount++);
        }
    }

    // Byte 0 is absent from NUL-terminated words. Keep one zero-mask absent row when possible.
    if (present < 256) {
        dense.classes = static_cast<unsigned>(present) + 1u;
        for (int c = 0; c < 256; ++c)
            dense.id[static_cast<Size>(c)]
                = byteId[static_cast<Size>(c)] >= 0 ? static_cast<Byte>(byteId[static_cast<Size>(c)])
                                                     : static_cast<Byte>(present);
    } else {
        dense.classes = 256;
        for (int c = 0; c < 256; ++c)
            dense.id[static_cast<Size>(c)] = static_cast<Byte>(byteId[static_cast<Size>(c)]);
    }

    uniformCounts.assign(count * Size{uniformCount}, 0u);
    if (uniformCount != 0) {
        for (Size i = 0; i < count; ++i) {
            for (char ch : words[i].bytes) {
                int u = uniformIdx[static_cast<Byte>(ch)];
                if (u >= 0) ++uniformCounts[i * Size{uniformCount} + static_cast<Size>(u)];
            }
        }
    }
}

bool hostO1Shortcut(WordInfo const& a, WordInfo const& b, std::vector<std::uint32_t> const& uniformCounts,
                    unsigned uniformCount, std::array<int, 256> const& uniformIdx, long& out) {
    Size const la = a.bytes.size();
    Size const lb = b.bytes.size();
    if (la == 0 || lb == 0) {
        out = static_cast<long>(std::max(la, lb));
        return true;
    }
    if (a.uniform || b.uniform) {
        WordInfo const& run = a.uniform ? a : b;
        WordInfo const& other = a.uniform ? b : a;
        Size const k = run.bytes.size();
        Size const l = other.bytes.size();
        int const ui = uniformIdx[run.uniformChar];
        Size hits = 0;
        if (ui >= 0 && uniformCount != 0) {
            hits = std::min(k, Size{uniformCounts[other.index * Size{uniformCount} + static_cast<Size>(ui)]});
        }
        out = static_cast<long>(std::max(k, l) - hits);
        return true;
    }
    bool const disjoint = ((a.support[0] & b.support[0]) | (a.support[1] & b.support[1])
                           | (a.support[2] & b.support[2]) | (a.support[3] & b.support[3]))
        == 0;
    if (disjoint) {
        out = static_cast<long>(std::max(la, lb));
        return true;
    }
    return false;
}

struct PairWork {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    std::uint64_t rank = 0;
};

// ---------------------------------------------------------------------------
// GPU placement: precomputed class masks, device prep kernel, blocked wavefront,
// occupancy-floor wave planner, subsequence certificate, and long-word fallback.
// ---------------------------------------------------------------------------

namespace gpu {

namespace warp = alpaka::onAcc::warp;
constexpr auto whole = warp::participation::wholeWarp;
constexpr std::uint32_t MAX_B = 6;
constexpr std::uint64_t MASK_TABLE_LIMIT_BYTES = 8ull << 20;
#ifndef LEV_PACKED_TARGET_WARPS_PER_SM
#    define LEV_PACKED_TARGET_WARPS_PER_SM 4
#endif
constexpr Size TARGET_WARPS_PER_SM = LEV_PACKED_TARGET_WARPS_PER_SM;
#ifndef LEV_WARPS_PER_BLOCK
#    define LEV_WARPS_PER_BLOCK 1
#endif
constexpr Size max_warps_per_block = std::max(Size{1}, Size{LEV_WARPS_PER_BLOCK});
constexpr std::uint32_t INVALID_PAIR = 0xFFFFFFFFu;
constexpr std::uint32_t C_ADV = 12;
constexpr std::uint32_t C_SHFL = 2;

struct WordDesc {
    std::uint64_t byteOffset = 0;
    std::uint64_t length = 0;
    std::uint32_t blocks = 0;
    std::uint32_t maskOffset = 0;
    std::uint32_t blockStride = 0;
    std::uint32_t maskTaskBase = 0;
};

struct PairDesc {
    std::uint32_t wa = 0;
    std::uint32_t wb = 0;
    std::uint64_t rank = 0;
    std::uint64_t textOffset = 0;
    std::uint32_t textLen = 0;
    std::uint32_t patLen = 0;
    std::uint32_t blocks = 0;
    std::uint32_t maskOffset = 0;
    std::uint32_t blockStride = 0;
};

struct WaveTask {
    std::uint32_t g = 1;
    std::uint32_t b = 1;
    std::uint64_t pairBase = 0;
};

struct FallbackTask {
    std::uint32_t pairIndex = 0;
    std::uint32_t patWord = 0;
    std::uint32_t textWord = 0;
    std::uint64_t workspaceOffset = 0;
};

struct Layout {
    std::uint64_t packedOff = 0;
    std::uint64_t classOff = 0;
    std::uint64_t wordOff = 0;
    std::uint64_t pairOff = 0;
    std::uint64_t resolvedOff = 0;
    std::uint64_t waveOff = 0;
    std::uint64_t waveIdxOff = 0;
    std::uint64_t fallbackOff = 0;
};

struct ConfigChoice {
    bool ok = false;
    std::uint32_t g = 1;
    std::uint32_t b = 1;
    std::uint32_t h = 0;
    std::uint32_t P = 0;
    std::uint64_t cost = 0;
};

ConfigChoice chooseConfig(std::uint32_t B, std::uint32_t S, std::uint32_t W, std::uint32_t gMinExclusive) {
    ConfigChoice best{};
    for (std::uint32_t g = 1; g <= W; g <<= 1) {
        if (g <= gMinExclusive || W % g != 0) continue;
        for (std::uint32_t b = 1; b <= MAX_B; ++b) {
            if (B > g * b) continue;
            std::uint32_t h = (B + b - 1u) / b;
            if (h == 0 || h > g) continue;
            std::uint64_t ticks = std::uint64_t{S} + h - 1u;
            if (ticks > std::numeric_limits<std::uint32_t>::max()) continue;
            std::uint64_t ops = ticks * (std::uint64_t{b} * C_ADV + (h > 1 ? C_SHFL : 0u));
            std::uint64_t cost = ops * g; // proportional to the per-pair amortized cost / P
            if (!best.ok || cost < best.cost) {
                best = {true, g, b, h, W / g, cost};
            }
        }
    }
    return best;
}

struct GpuPlan {
    bool fast = false;
    std::uint32_t patWord = 0;
    std::uint32_t textWord = 0;
    std::uint32_t g = 0;
    std::uint32_t b = 0;
    std::uint32_t h = 0;
    std::uint32_t P = 0;
    std::uint64_t cost = 0;
};

struct GpuScratch {
    std::vector<WordInfo> words;
    std::vector<std::uint32_t> uniformCounts;
    std::array<int, 256> uniformIdx{};
    std::vector<WordDesc> wordDescs;
    std::vector<Byte> packed;
    std::vector<PairDesc> pairDescs;
    std::vector<GpuPlan> plans;
    std::vector<WaveTask> waves;
    std::vector<std::uint32_t> waveIndex;
    std::vector<FallbackTask> fallbacks;
    std::vector<std::uint32_t> order;
    std::vector<PairWork> plannedWork;
    DenseMap dense;
};

auto& persistent(Size size, auto&& allocate) {
    static auto buffer = allocate(std::max<Size>(size, Size{1}));
    if (static_cast<Size>(buffer.getExtents().x()) < size) buffer = allocate(size);
    return buffer;
}

inline auto makeThreadSpec(auto const& device, Size count, alpaka::concepts::Executor auto executor) {
    auto const props = device.getDeviceProperties();
    Size const warpSize = std::max(Size{1}, Size(props.warpSize));
    Size const maxThreads = std::max(Size{1}, Size(props.maxThreadsPerBlock));
    Size width = warpSize;
    if (warpSize > 1) {
        width = std::min(maxThreads, warpSize * 4);
        width = (width / warpSize) * warpSize;
        if (width < warpSize) width = warpSize;
    } else {
        width = 1;
    }
    Size const frames = divCeil(count, width);
    return onHost::FrameSpec{Vec{frames}, Vec{width}, executor};
}

inline auto makeWarpSpec(auto const& device, Size count, alpaka::concepts::Executor auto executor, Size warpSize,
                         Size& launchedWarps) {
    auto const props = device.getDeviceProperties();
    Size const maxThreads = std::max(Size{1}, Size(props.maxThreadsPerBlock));
    Size const maxWarps = std::max(Size{1}, maxThreads / std::max(Size{1}, warpSize));
    Size warpsPerBlock = std::min(max_warps_per_block, maxWarps);
    if (warpsPerBlock < 1) warpsPerBlock = 1;
    if (warpSize <= 1) warpsPerBlock = 1;
    Size const frames = divCeil(count, warpsPerBlock);
    launchedWarps = frames * warpsPerBlock;
    return onHost::FrameSpec{Vec{frames}, Vec{warpsPerBlock * warpSize}, executor};
}

ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isSubsequenceDevice(const Byte* packed, WordDesc const& a, WordDesc const& b) {
    if (a.length == 0) return true;
    const Byte* pa = packed + a.byteOffset;
    const Byte* pb = packed + b.byteOffset;
    std::uint64_t i = 0;
    for (std::uint64_t j = 0; j < b.length; ++j) {
        if (pa[i] == pb[j]) {
            ++i;
            if (i == a.length) return true;
        }
    }
    return false;
}

struct PrepKernel {
    ALPAKA_FN_ACC void operator()(Acc auto const& acc, Byte* meta, Layout layout, std::uint32_t wordCount,
                                  std::uint32_t pairCount, std::uint32_t totalMaskWords, std::uint32_t* masks,
                                  long* scores) const {
        const Size totalTasks = Size{totalMaskWords} + Size{pairCount};
        for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{totalTasks})) {
            std::uint64_t task = static_cast<std::uint64_t>(idx.x());
            if (task >= totalTasks) continue;
            const WordDesc* words = reinterpret_cast<const WordDesc*>(meta + layout.wordOff);
            const Byte* packed = meta + layout.packedOff;
            const Byte* byteClass = meta + layout.classOff;
            if (task < totalMaskWords) {
                std::uint32_t t = static_cast<std::uint32_t>(task);
                std::uint32_t lo = 0, hi = wordCount;
                while (lo < hi) {
                    std::uint32_t mid = (lo + hi) / 2;
                    if (words[mid].maskTaskBase <= t)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                std::uint32_t wi = lo - 1;
                WordDesc const d = words[wi];
                std::uint32_t off = t - d.maskTaskBase;
                std::uint32_t stride = d.blockStride;
                std::uint32_t cls = off / stride;
                std::uint32_t block = off % stride;
                std::uint32_t m = 0;
                std::uint64_t base = std::uint64_t{block} * 32;
                for (std::uint32_t bit = 0; bit < 32; ++bit) {
                    std::uint64_t pos = base + bit;
                    if (pos < d.length) {
                        Byte b = packed[d.byteOffset + pos];
                        if (static_cast<std::uint32_t>(byteClass[b]) == cls) m |= (std::uint32_t{1} << bit);
                    }
                }
                masks[d.maskOffset + off] = m;
            } else {
                std::uint32_t slot = static_cast<std::uint32_t>(task - totalMaskWords);
                PairDesc const* pairs = reinterpret_cast<const PairDesc*>(meta + layout.pairOff);
                PairDesc const d = pairs[slot];
                WordDesc a = words[d.wa];
                WordDesc b = words[d.wb];
                if (a.length > b.length) {
                    WordDesc tmp = a;
                    a = b;
                    b = tmp;
                }
                bool sub = isSubsequenceDevice(packed, a, b);
                if (sub) scores[d.rank] = static_cast<long>(b.length - a.length);
                meta[layout.resolvedOff + slot] = sub ? Byte{1} : Byte{0};
            }
        }
    }
};

ALPAKA_FN_ACC ALPAKA_FN_INLINE std::uint32_t tailMask(std::uint32_t len) {
    std::uint32_t bits = len & 31u;
    return bits ? ((std::uint32_t{1} << bits) - 1u) : 0xFFFFFFFFu;
}

struct WaveKernel {
    ALPAKA_FN_ACC void operator()(Acc auto const& acc, const Byte* meta, Layout layout, std::uint32_t pairCount,
                                  std::uint32_t numWaves, std::uint64_t waveSlotCount, std::uint64_t launchedWarps,
                                  const std::uint32_t* masks, long* scores) const {
        std::uint32_t const W = warp::getSize(acc);
        std::uint32_t const lane = warp::getLaneIdx(acc);
        for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::linearWarpsInGrid, IdxRange{launchedWarps})) {
            std::uint64_t waveIdx = static_cast<std::uint64_t>(idx.x());
            if (waveIdx >= numWaves) continue;
            const WaveTask* waves = reinterpret_cast<const WaveTask*>(meta + layout.waveOff);
            const std::uint32_t* waveIndex = reinterpret_cast<const std::uint32_t*>(meta + layout.waveIdxOff);
            const PairDesc* pairs = reinterpret_cast<const PairDesc*>(meta + layout.pairOff);
            const Byte* resolved = meta + layout.resolvedOff;
            const Byte* packed = meta + layout.packedOff;
            const Byte* byteClass = meta + layout.classOff;

            WaveTask const wave = waves[waveIdx];
            std::uint32_t const g = wave.g;
            std::uint32_t const b = wave.b;
            std::uint32_t const rel = lane & (g - 1u);
            std::uint32_t const grp = lane / g;
            std::uint64_t slotPos = wave.pairBase + grp;
            std::uint32_t slotIndex = slotPos < waveSlotCount ? waveIndex[slotPos] : INVALID_PAIR;
            bool const valid = slotIndex != INVALID_PAIR && slotIndex < pairCount;
            PairDesc d{};
            if (valid) d = pairs[slotIndex];
            bool const resolvedFlag = valid && resolved[slotIndex] != 0;
            std::uint32_t const B = valid ? d.blocks : 0u;
            std::uint32_t const S = valid ? d.textLen : 0u;
            std::uint32_t const patLen = valid ? d.patLen : 0u;
            std::uint32_t const h = B ? (B + b - 1u) / b : 0u;
            std::uint32_t const blkBase = rel * b;
            std::uint32_t const localCount = (valid && !resolvedFlag && blkBase < B) ? std::min(b, B - blkBase) : 0u;
            std::uint32_t const lastBlock = B ? B - 1u : 0u;

            std::uint32_t waveTicks = (valid && !resolvedFlag && B) ? (S + h - 1u) : 0u;
            for (std::uint32_t off = W / 2; off; off >>= 1)
                waveTicks = std::max(waveTicks, warp::shflDown(acc, whole, waveTicks, off, W));
            waveTicks = warp::shfl(acc, whole, waveTicks, 0u, W);
            if (waveTicks == 0) continue;

            std::uint32_t vp[MAX_B];
            std::uint32_t vn[MAX_B];
            for (std::uint32_t s = 0; s < MAX_B; ++s) {
                vp[s] = 0xFFFFFFFFu;
                vn[s] = 0u;
            }
            std::uint32_t incoming = 0;
            const Byte* text = packed + (valid ? d.textOffset : std::uint64_t{0});

            for (std::uint32_t t = 0; t < waveTicks; ++t) {
                std::int64_t j = std::int64_t{t} - std::int64_t{rel};
                bool const active = valid && !resolvedFlag && B > 0 && rel < h && j >= 0 && j < std::int64_t{S};
                std::uint32_t outgoing = 0;
                if (active) {
                    Byte ch = text[static_cast<std::uint64_t>(j)];
                    std::uint32_t cls = byteClass[ch];
                    const std::uint32_t* row = masks + d.maskOffset + cls * d.blockStride + blkBase;
                    std::uint32_t pc, nc;
                    if (rel == 0) {
                        pc = 1;
                        nc = 0;
                    } else {
                        pc = incoming & 1u;
                        nc = (incoming >> 1) & 1u;
                    }
                    for (std::uint32_t s = 0; s < localCount; ++s) {
                        std::uint32_t eq = row[s];
                        std::uint32_t vc = eq | vn[s];
                        std::uint32_t matched = eq | nc;
                        std::uint32_t diag = (((matched & vp[s]) + vp[s]) ^ vp[s]) | matched;
                        std::uint32_t hp = vn[s] | ~(diag | vp[s]);
                        std::uint32_t hn = vp[s] & diag;
                        std::uint32_t npc = hp >> 31;
                        std::uint32_t nnc = hn >> 31;
                        hp = (hp << 1) | pc;
                        hn = (hn << 1) | nc;
                        vp[s] = hn | ~(vc | hp);
                        vn[s] = hp & vc;
                        pc = npc;
                        nc = nnc;
                    }
                    outgoing = pc | (nc << 1);
                }
                if (g > 1) incoming = warp::shflUp(acc, whole, outgoing, 1u, g);
            }

            std::int32_t dsum = 0;
            if (valid && !resolvedFlag) {
                for (std::uint32_t s = 0; s < localCount; ++s) {
                    std::uint32_t block = blkBase + s;
                    std::uint32_t live = (block == lastBlock) ? tailMask(patLen) : 0xFFFFFFFFu;
                    dsum += alpaka::popcount(vp[s] & live) - alpaka::popcount(vn[s] & live);
                }
            }
            for (std::uint32_t off = g / 2; off; off >>= 1)
                dsum += warp::shflDown(acc, whole, dsum, off, g);
            if (valid && !resolvedFlag && rel == 0)
                scores[d.rank] = static_cast<long>(d.textLen) + static_cast<long>(dsum);
        }
    }
};

struct FallbackKernel {
    ALPAKA_FN_ACC void operator()(Acc auto const& acc, const Byte* meta, Layout layout, std::uint32_t pairCount,
                                  std::uint32_t fallbackCount, std::uint64_t launchedWarps,
                                  std::uint32_t* workspace, long* scores) const {
        std::uint32_t const W = warp::getSize(acc);
        std::uint32_t const lane = warp::getLaneIdx(acc);
        for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::linearWarpsInGrid, IdxRange{launchedWarps})) {
            std::uint64_t taskIdx = static_cast<std::uint64_t>(idx.x());
            if (taskIdx >= fallbackCount) continue;
            const FallbackTask* tasks = reinterpret_cast<const FallbackTask*>(meta + layout.fallbackOff);
            const PairDesc* pairs = reinterpret_cast<const PairDesc*>(meta + layout.pairOff);
            const WordDesc* words = reinterpret_cast<const WordDesc*>(meta + layout.wordOff);
            const Byte* resolved = meta + layout.resolvedOff;
            const Byte* packed = meta + layout.packedOff;
            FallbackTask const ft = tasks[taskIdx];
            if (ft.pairIndex >= pairCount || resolved[ft.pairIndex] != 0) continue;
            PairDesc const pd = pairs[ft.pairIndex];
            WordDesc const pat = words[ft.patWord];
            WordDesc const txt = words[ft.textWord];
            std::uint64_t const blocks = pat.length / 32 + (pat.length % 32 ? 1 : 0);
            if (blocks == 0) {
                if (lane == 0) scores[pd.rank] = static_cast<long>(txt.length);
                continue;
            }
            std::uint32_t* vp = workspace + ft.workspaceOffset;
            std::uint32_t* vn = vp + blocks;
            if (lane == 0) {
                for (std::uint64_t b = 0; b < blocks; ++b) {
                    vp[b] = 0xFFFFFFFFu;
                    vn[b] = 0u;
                }
            }
            const Byte* patBytes = packed + pat.byteOffset;
            const Byte* txtBytes = packed + txt.byteOffset;
            for (std::uint64_t j = 0; j < txt.length; ++j) {
                Byte ch = txtBytes[j];
                std::uint32_t pc = 1, nc = 0;
                for (std::uint64_t b = 0; b < blocks; ++b) {
                    std::uint64_t pos = b * 32 + lane;
                    int match = (lane < 32 && pos < pat.length && patBytes[pos] == ch) ? 1 : 0;
                    auto bits = warp::ballot(acc, whole, match);
                    std::uint32_t eq = static_cast<std::uint32_t>(bits);
                    if (lane == 0) {
                        std::uint32_t vpv = vp[b];
                        std::uint32_t vnv = vn[b];
                        std::uint32_t vc = eq | vnv;
                        std::uint32_t matched = eq | nc;
                        std::uint32_t diag = (((matched & vpv) + vpv) ^ vpv) | matched;
                        std::uint32_t hp = vnv | ~(diag | vpv);
                        std::uint32_t hn = vpv & diag;
                        std::uint32_t npc = hp >> 31;
                        std::uint32_t nnc = hn >> 31;
                        hp = (hp << 1) | pc;
                        hn = (hn << 1) | nc;
                        vp[b] = hn | ~(vc | hp);
                        vn[b] = hp & vc;
                        pc = npc;
                        nc = nnc;
                    }
                }
            }
            if (lane == 0) {
                std::int64_t dist = static_cast<std::int64_t>(txt.length);
                for (std::uint64_t b = 0; b < blocks; ++b) {
                    std::uint32_t live = (b + 1 == blocks) ? tailMask(static_cast<std::uint32_t>(pat.length)) : 0xFFFFFFFFu;
                    dist += static_cast<std::int64_t>(alpaka::popcount(vp[b] & live))
                        - static_cast<std::int64_t>(alpaka::popcount(vn[b] & live));
                }
                scores[pd.rank] = static_cast<long>(dist);
            }
        }
    }
};

struct SchedEvent {
    double penalty;
    std::uint32_t pair;
    std::uint32_t gFrom;
};
struct SchedGreater {
    bool operator()(SchedEvent const& a, SchedEvent const& b) const noexcept { return a.penalty > b.penalty; }
};

template<std::size_t BackendIndex>
void run(alpaka::concepts::Executor auto executor, char** input, Size count, long* output) {
    constexpr auto backend = std::get<BackendIndex>(backends);
    static auto device = onHost::makeDeviceSelector(backend).makeDevice(0);
    static auto queue = device.makeQueue(queueKind::blocking);
    auto const props = device.getDeviceProperties();
    Size const Wsize = std::max(Size{1}, Size(props.warpSize));
    std::uint32_t const W = static_cast<std::uint32_t>(Wsize);

    static thread_local GpuScratch scratch;
    Size const pairCount = pairs(count);
    if (pairCount == 0) return;

    prepareHost(input, count, scratch.words, scratch.uniformCounts, scratch.uniformIdx, scratch.dense);
    Size const uniformCount = [&] {
        unsigned c = 0;
        for (int v : scratch.uniformIdx)
            if (v >= 0) ++c;
        return static_cast<Size>(c);
    }();

    // Packed bytes: leading zeros, each word followed by W zero bytes for safe dummy reads.
    Size const pad = Wsize;
    Size totalPacked = pad;
    for (auto const& wi : scratch.words) totalPacked += wi.bytes.size() + pad;
    scratch.packed.assign(totalPacked, Byte{0});
    scratch.wordDescs.resize(count);
    Size cursor = pad;
    for (Size i = 0; i < count; ++i) {
        WordDesc d{};
        d.byteOffset = cursor;
        d.length = scratch.words[i].bytes.size();
        std::uint64_t blocks = d.length / 32 + (d.length % 32 ? 1 : 0);
        d.blocks = blocks <= std::numeric_limits<std::uint32_t>::max() ? static_cast<std::uint32_t>(blocks) : 0u;
        if (!scratch.words[i].bytes.empty()) {
            std::memcpy(scratch.packed.data() + cursor, scratch.words[i].bytes.data(), scratch.words[i].bytes.size());
        }
        cursor += scratch.words[i].bytes.size() + pad;
        scratch.wordDescs[i] = d;
    }

    // Decide whether the mask table fits the cap, and lay out class-major masks.
    std::uint32_t const maxFastBlocks = W * MAX_B;
    std::uint64_t totalMaskEntries = 0;
    for (Size i = 0; i < count; ++i) {
        std::uint64_t blocks = scratch.wordDescs[i].length / 32 + (scratch.wordDescs[i].length % 32 ? 1 : 0);
        if (blocks > 0 && blocks <= maxFastBlocks) {
            std::uint32_t stride = static_cast<std::uint32_t>(((blocks + 3u) / 4u) * 4u);
            totalMaskEntries += std::uint64_t{scratch.dense.classes} * stride;
        }
    }
    bool const masksEnabled = totalMaskEntries * sizeof(std::uint32_t) <= MASK_TABLE_LIMIT_BYTES;
    std::uint32_t totalMaskWords = 0;
    if (masksEnabled) {
        std::uint32_t taskCursor = 0;
        std::uint32_t maskCursor = 0;
        for (Size i = 0; i < count; ++i) {
            WordDesc& d = scratch.wordDescs[i];
            std::uint64_t blocks = d.length / 32 + (d.length % 32 ? 1 : 0);
            if (blocks > 0 && blocks <= maxFastBlocks) {
                std::uint32_t stride = static_cast<std::uint32_t>(((blocks + 3u) / 4u) * 4u);
                d.blockStride = stride;
                d.maskOffset = maskCursor;
                d.maskTaskBase = taskCursor;
                std::uint32_t entries = scratch.dense.classes * stride;
                taskCursor += entries;
                maskCursor += entries;
            } else {
                d.blockStride = 0;
                d.maskOffset = 0;
                d.maskTaskBase = taskCursor;
            }
        }
        totalMaskWords = taskCursor;
    } else {
        for (auto& d : scratch.wordDescs) {
            d.blockStride = 0;
            d.maskOffset = 0;
            d.maskTaskBase = 0;
        }
    }

    // O(1) host shortcuts; unresolved pairs become descriptors.
    scratch.pairDescs.clear();
    scratch.plans.clear();
    scratch.plannedWork.clear();
    scratch.pairDescs.reserve(pairCount);
    scratch.plans.reserve(pairCount);
    for (Size i = 0; i < count; ++i) {
        for (Size j = i + 1; j < count; ++j) {
            std::uint64_t rank = triangle<std::uint64_t>(static_cast<std::uint64_t>(count), i, j);
            long value = 0;
            if (hostO1Shortcut(scratch.words[i], scratch.words[j], scratch.uniformCounts,
                               static_cast<unsigned>(uniformCount), scratch.uniformIdx, value)) {
                output[rank] = value;
            } else {
                PairDesc d{};
                d.wa = static_cast<std::uint32_t>(i);
                d.wb = static_cast<std::uint32_t>(j);
                d.rank = rank;
                scratch.pairDescs.push_back(d);
                scratch.plans.push_back(GpuPlan{});
            }
        }
    }
    Size const numPlanned = scratch.pairDescs.size();
    if (numPlanned == 0) return;

    // Orient and configure each pair: fast packed wavefront or exact warp fallback.
    scratch.fallbacks.clear();
    std::uint64_t workspaceWords = 0;
    Size numFast = 0;
    auto candidate = [&](std::uint32_t patWord, std::uint32_t textWord, ConfigChoice& cfg) -> bool {
        if (!masksEnabled) return false;
        WordDesc const& pat = scratch.wordDescs[patWord];
        WordDesc const& text = scratch.wordDescs[textWord];
        if (pat.blockStride == 0 || pat.blocks == 0 || pat.length > std::numeric_limits<std::uint32_t>::max()
            || text.length > std::numeric_limits<std::uint32_t>::max())
            return false;
        if (pat.blocks > W * MAX_B) return false;
        cfg = chooseConfig(pat.blocks, static_cast<std::uint32_t>(text.length), W, 0);
        return cfg.ok;
    };

    for (Size pi = 0; pi < numPlanned; ++pi) {
        PairDesc& pd = scratch.pairDescs[pi];
        GpuPlan plan{};
        ConfigChoice c1{}, c2{};
        bool const ok1 = candidate(pd.wa, pd.wb, c1);
        bool const ok2 = candidate(pd.wb, pd.wa, c2);
        bool useFast = false;
        if (ok1 && (!ok2 || c1.cost <= c2.cost)) {
            useFast = true;
            plan.fast = true;
            plan.patWord = pd.wa;
            plan.textWord = pd.wb;
            plan.g = c1.g;
            plan.b = c1.b;
            plan.h = c1.h;
            plan.P = c1.P;
            plan.cost = c1.cost;
            WordDesc const& pat = scratch.wordDescs[pd.wa];
            WordDesc const& text = scratch.wordDescs[pd.wb];
            pd.textOffset = text.byteOffset;
            pd.textLen = static_cast<std::uint32_t>(text.length);
            pd.patLen = static_cast<std::uint32_t>(pat.length);
            pd.blocks = pat.blocks;
            pd.maskOffset = pat.maskOffset;
            pd.blockStride = pat.blockStride;
        } else if (ok2) {
            useFast = true;
            plan.fast = true;
            plan.patWord = pd.wb;
            plan.textWord = pd.wa;
            plan.g = c2.g;
            plan.b = c2.b;
            plan.h = c2.h;
            plan.P = c2.P;
            plan.cost = c2.cost;
            WordDesc const& pat = scratch.wordDescs[pd.wb];
            WordDesc const& text = scratch.wordDescs[pd.wa];
            pd.textOffset = text.byteOffset;
            pd.textLen = static_cast<std::uint32_t>(text.length);
            pd.patLen = static_cast<std::uint32_t>(pat.length);
            pd.blocks = pat.blocks;
            pd.maskOffset = pat.maskOffset;
            pd.blockStride = pat.blockStride;
        }
        if (useFast) {
            scratch.plans[pi] = plan;
            ++numFast;
        } else {
            // Fallback orientation: minimize ceil(pattern/32) * text.
            std::uint64_t la = scratch.wordDescs[pd.wa].length;
            std::uint64_t lb = scratch.wordDescs[pd.wb].length;
            std::uint64_t ba = la / 32 + (la % 32 ? 1 : 0);
            std::uint64_t bb = lb / 32 + (lb % 32 ? 1 : 0);
            long double costA = static_cast<long double>(ba) * static_cast<long double>(lb);
            long double costB = static_cast<long double>(bb) * static_cast<long double>(la);
            std::uint32_t patWord = costA <= costB ? pd.wa : pd.wb;
            std::uint32_t textWord = costA <= costB ? pd.wb : pd.wa;
            std::uint64_t patBlocks = costA <= costB ? ba : bb;
            if (patBlocks == 0) patBlocks = 1;
            FallbackTask ft{static_cast<std::uint32_t>(pi), patWord, textWord, workspaceWords};
            workspaceWords += 2 * patBlocks;
            scratch.fallbacks.push_back(ft);
            scratch.plans[pi] = plan;
        }
    }

    // Occupancy-floor scheduler: unpack cheap pairs into narrower lane groups when below the target.
    scratch.waves.clear();
    scratch.waveIndex.clear();
    if (numFast != 0) {
        std::array<std::array<std::uint32_t, 7>, 16> buckets{};
        auto bucketOf = [](std::uint32_t g) { return static_cast<unsigned>(std::countr_zero(g)); };
        for (Size pi = 0; pi < numPlanned; ++pi) {
            if (!scratch.plans[pi].fast) continue;
            ++buckets[bucketOf(scratch.plans[pi].g)][scratch.plans[pi].b];
        }
        auto waveCountOf = [&]() {
            Size wc = 0;
            for (unsigned gi = 0; gi < 16; ++gi) {
                std::uint32_t g = std::uint32_t{1} << gi;
                if (g > W || W % g != 0) continue;
                std::uint32_t P = W / g;
                for (std::uint32_t bb = 1; bb <= MAX_B; ++bb) {
                    std::uint32_t n = buckets[gi][bb];
                    if (n) wc += (Size{n} + P - 1) / P;
                }
            }
            return wc;
        };
        Size waveCount = waveCountOf();
        Size const smCount = std::max<Size>(1, Size(props.multiProcessorCount));
        Size const targetWarps = std::min(numFast, std::max<Size>(200, smCount * TARGET_WARPS_PER_SM));
        std::priority_queue<SchedEvent, std::vector<SchedEvent>, SchedGreater> queueEvents;
        auto pushEvent = [&](std::uint32_t pi) {
            GpuPlan const& pl = scratch.plans[pi];
            if (!pl.fast || pl.g >= W) return;
            ConfigChoice alt = chooseConfig(scratch.pairDescs[pi].blocks, scratch.pairDescs[pi].textLen, W, pl.g);
            if (!alt.ok) return;
            double dc = alt.cost > pl.cost ? static_cast<double>(alt.cost - pl.cost) : 0.0;
            std::uint32_t dw = pl.P > alt.P ? pl.P - alt.P : 1u;
            queueEvents.push({dc / static_cast<double>(dw), pi, pl.g});
        };
        if (waveCount < targetWarps) {
            for (Size pi = 0; pi < numPlanned; ++pi)
                if (scratch.plans[pi].fast) pushEvent(static_cast<std::uint32_t>(pi));
            while (waveCount < targetWarps && !queueEvents.empty()) {
                SchedEvent ev = queueEvents.top();
                queueEvents.pop();
                GpuPlan& pl = scratch.plans[ev.pair];
                if (!pl.fast || pl.g != ev.gFrom) continue;
                ConfigChoice alt = chooseConfig(scratch.pairDescs[ev.pair].blocks, scratch.pairDescs[ev.pair].textLen, W,
                                                pl.g);
                if (!alt.ok) continue;
                --buckets[bucketOf(pl.g)][pl.b];
                pl.g = alt.g;
                pl.b = alt.b;
                pl.h = alt.h;
                pl.P = alt.P;
                pl.cost = alt.cost;
                ++buckets[bucketOf(pl.g)][pl.b];
                waveCount = waveCountOf();
                pushEvent(ev.pair);
            }
        }

        scratch.order.clear();
        for (Size pi = 0; pi < numPlanned; ++pi)
            if (scratch.plans[pi].fast) scratch.order.push_back(static_cast<std::uint32_t>(pi));
        std::sort(scratch.order.begin(), scratch.order.end(), [&](std::uint32_t a, std::uint32_t b) {
            GpuPlan const& pa = scratch.plans[a];
            GpuPlan const& pb = scratch.plans[b];
            if (pa.g != pb.g) return pa.g < pb.g;
            if (pa.b != pb.b) return pa.b < pb.b;
            std::uint32_t ta = scratch.pairDescs[a].textLen;
            std::uint32_t tb = scratch.pairDescs[b].textLen;
            if (ta != tb) return ta > tb;
            return a < b;
        });
        for (Size pos = 0; pos < scratch.order.size();) {
            std::uint32_t pi = scratch.order[pos];
            std::uint32_t g = scratch.plans[pi].g;
            std::uint32_t b = scratch.plans[pi].b;
            Size end = pos;
            while (end < scratch.order.size() && scratch.plans[scratch.order[end]].g == g
                   && scratch.plans[scratch.order[end]].b == b)
                ++end;
            std::uint32_t P = W / g;
            for (Size chunk = pos; chunk < end; chunk += P) {
                WaveTask wt{g, b, static_cast<std::uint64_t>(scratch.waveIndex.size())};
                scratch.waves.push_back(wt);
                std::uint32_t cnt = 0;
                for (Size k = chunk; k < end && cnt < P; ++k, ++cnt) scratch.waveIndex.push_back(scratch.order[k]);
                for (; cnt < P; ++cnt) scratch.waveIndex.push_back(INVALID_PAIR);
            }
            pos = end;
        }
    } else {
        scratch.waves.clear();
        scratch.waveIndex.clear();
    }

    // Single staging layout -> one host-to-device copy of all metadata and descriptors.
    auto align64 = [](std::uint64_t x) { return (x + 63ull) & ~63ull; };
    std::uint64_t lay = 0;
    Layout lo{};
    auto take = [&](std::uint64_t bytes) {
        std::uint64_t off = lay;
        lay = align64(lay + bytes);
        return off;
    };
    lo.packedOff = take(scratch.packed.size());
    lo.classOff = take(256);
    lo.wordOff = take(scratch.wordDescs.size() * sizeof(WordDesc));
    lo.pairOff = take(scratch.pairDescs.size() * sizeof(PairDesc));
    lo.resolvedOff = take(scratch.pairDescs.size());
    lo.waveOff = take(scratch.waves.size() * sizeof(WaveTask));
    lo.waveIdxOff = take(scratch.waveIndex.size() * sizeof(std::uint32_t));
    lo.fallbackOff = take(scratch.fallbacks.size() * sizeof(FallbackTask));
    Size const metaBytes = std::max<Size>(1, static_cast<Size>(lay));

    auto& staging = persistent(metaBytes, [](Size n) { return onHost::allocMapped<Byte>(device, n); });
    auto& metaDev = persistent(metaBytes, [](Size n) { return onHost::alloc<Byte>(device, n); });
    Byte* hostMeta = staging.data();
    auto put = [&](std::uint64_t off, auto const* ptr, Size bytes) {
        if (bytes != 0) std::memcpy(hostMeta + off, ptr, bytes);
    };
    put(lo.packedOff, scratch.packed.data(), scratch.packed.size());
    put(lo.classOff, scratch.dense.id.data(), 256);
    put(lo.wordOff, scratch.wordDescs.data(), scratch.wordDescs.size() * sizeof(WordDesc));
    put(lo.pairOff, scratch.pairDescs.data(), scratch.pairDescs.size() * sizeof(PairDesc));
    std::memset(hostMeta + lo.resolvedOff, 0, scratch.pairDescs.size());
    put(lo.waveOff, scratch.waves.data(), scratch.waves.size() * sizeof(WaveTask));
    put(lo.waveIdxOff, scratch.waveIndex.data(), scratch.waveIndex.size() * sizeof(std::uint32_t));
    put(lo.fallbackOff, scratch.fallbacks.data(), scratch.fallbacks.size() * sizeof(FallbackTask));

    auto& masksBuf = persistent(std::max<Size>(1, Size{totalMaskWords}),
                                [](Size n) { return onHost::alloc<std::uint32_t>(device, n); });
    auto& scoresBuf = persistent(pairCount, [](Size n) { return onHost::allocMapped<long>(device, n); });
    auto& workspaceBuf = persistent(std::max<Size>(1, static_cast<Size>(workspaceWords)),
                                    [](Size n) { return onHost::alloc<std::uint32_t>(device, n); });

    onHost::memcpy(queue, metaDev, staging, metaBytes);
    Size const prepTasks = Size{totalMaskWords} + numPlanned;
    if (prepTasks != 0) {
        auto spec = makeThreadSpec(device, prepTasks, executor);
        queue.enqueue(spec, KernelBundle{PrepKernel{}, metaDev.data(), lo, static_cast<std::uint32_t>(count),
                                         static_cast<std::uint32_t>(numPlanned), totalMaskWords, masksBuf.data(),
                                         scoresBuf.data()});
    }
    if (!scratch.waves.empty()) {
        Size launched = 0;
        auto spec = makeWarpSpec(device, scratch.waves.size(), executor, Wsize, launched);
        queue.enqueue(spec, KernelBundle{WaveKernel{}, static_cast<const Byte*>(metaDev.data()), lo,
                                         static_cast<std::uint32_t>(numPlanned),
                                         static_cast<std::uint32_t>(scratch.waves.size()),
                                         static_cast<std::uint64_t>(scratch.waveIndex.size()), launched,
                                         static_cast<const std::uint32_t*>(masksBuf.data()), scoresBuf.data()});
    }
    if (!scratch.fallbacks.empty()) {
        Size launched = 0;
        auto spec = makeWarpSpec(device, scratch.fallbacks.size(), executor, Wsize, launched);
        queue.enqueue(spec, KernelBundle{FallbackKernel{}, static_cast<const Byte*>(metaDev.data()), lo,
                                         static_cast<std::uint32_t>(numPlanned),
                                         static_cast<std::uint32_t>(scratch.fallbacks.size()), launched,
                                         workspaceBuf.data(), scoresBuf.data()});
    }
    onHost::wait(queue);
    for (auto const& d : scratch.pairDescs) output[d.rank] = scoresBuf.data()[d.rank];
}

} // namespace gpu

// ---------------------------------------------------------------------------
// CPU placement: adaptive 8/16/32/64-bit pattern-major SIMD packs, padded-height
// batches, dense class mask tables, persistent host buffers.
// ---------------------------------------------------------------------------

namespace cpu {

constexpr std::uint64_t SUBSEQ_PROBE_BUDGET = 32768;
constexpr std::uint32_t FLAT_MAX_PACKS = 4;

template<class Block>
constexpr unsigned lanesOf = alpaka::getArchSimdWidth<Block>(alpaka::api::host, alpaka::deviceKind::cpu);

template<Size Count>
ALPAKA_FN_INLINE void each_index(std::invocable<Size> auto&& visit) noexcept {
    alpaka::apply([&](auto... i) ALPAKA_LAMBDA_INLINE { (visit(i), ...); },
                  alpaka::iotaCVec<Size, Count>());
}

template<alpaka::concepts::Simd Pack>
ALPAKA_FN_INLINE Pack loadSimd(typename Pack::value_type const* source) {
    Pack values;
    values.copyFrom(source, alpaka::AutoAligned{});
    return values;
}

template<class Block>
ALPAKA_FN_INLINE int popcountBlock(Block value) {
    if constexpr (sizeof(Block) == 8) {
        return static_cast<int>(alpaka::popcount(static_cast<std::uint64_t>(value)));
    } else {
        return static_cast<int>(alpaka::popcount(static_cast<std::uint32_t>(value)));
    }
}

template<class Block>
ALPAKA_FN_INLINE Block liveMaskFor(std::uint64_t len, std::uint64_t blockIndex, unsigned bits) {
    std::uint64_t start = blockIndex * static_cast<std::uint64_t>(bits);
    if (len <= start) return Block{0};
    std::uint64_t rem = len - start;
    if (rem >= bits) return std::numeric_limits<Block>::max();
    return static_cast<Block>((static_cast<Block>(1) << static_cast<unsigned>(rem)) - static_cast<Block>(1));
}

template<class V>
ALPAKA_FN_INLINE void stepFlat(V& vp, V& vn, V const& eq) {
    using T = alpaka::GetValueType_t<V>;
    V const one = V::fill(T{1});
    V const zero = V::fill(T{0});
    V vc = eq | vn;
    V matched = eq;
    V diag = (((matched & vp) + vp) ^ vp) | matched;
    V hp = vn | complementSimd(diag | vp);
    V hn = vp & diag;
    V hpShift = hp + hp + one;
    V hnShift = hn + hn + zero;
    vp = hnShift | complementSimd(vc | hpShift);
    vn = hpShift & vc;
}

template<class V>
ALPAKA_FN_INLINE void stepBlock(V& vp, V& vn, V const& eq, V& pc, V& nc) {
    using T = alpaka::GetValueType_t<V>;
    V vc = eq | vn;
    V matched = eq | nc;
    V diag = (((matched & vp) + vp) ^ vp) | matched;
    V hp = vn | complementSimd(diag | vp);
    V hn = vp & diag;
    V npc = hp >> static_cast<T>(std::numeric_limits<T>::digits - 1);
    V nnc = hn >> static_cast<T>(std::numeric_limits<T>::digits - 1);
    hp = hp + hp + pc;
    hn = hn + hn + nc;
    vp = hn | complementSimd(vc | hp);
    vn = hp & vc;
    pc = npc;
    nc = nnc;
}

struct CpuText {
    const char* data = nullptr;
    std::uint64_t size = 0;
};

struct CpuSlot {
    std::uint64_t rank = 0;
    std::uint64_t len = 0;
};

struct CpuBatch {
    std::uint32_t textWord = 0;
    std::uint32_t kind = 0;
    std::uint64_t height = 1;
    std::uint32_t packs = 1;
    std::uint64_t pitch = 0;
    std::uint64_t slotBase = 0;
    std::uint32_t numPatterns = 0;
    std::uint64_t maskOffset = 0;
};

struct CpuWork {
    const CpuText* texts = nullptr;
    const CpuSlot* slots = nullptr;
    const CpuBatch* batches = nullptr;
    std::uint64_t batchCount = 0;
    const Byte* byteClass = nullptr;
    const std::uint8_t* masks8 = nullptr;
    const std::uint16_t* masks16 = nullptr;
    const std::uint32_t* masks32 = nullptr;
    const std::uint64_t* masks64 = nullptr;
    long* output = nullptr;
};

template<class Block, unsigned R>
void flatScan(CpuWork const* work, CpuBatch const& b, Block const* masks) {
    using V = alpaka::Simd<Block, lanesOf<Block>>;
    constexpr unsigned L = lanesOf<Block>;
    std::array<V, R> vp;
    std::array<V, R> vn;
    V const allOnes = V::fill(std::numeric_limits<Block>::max());
    V const zero = V::fill(Block{0});
    for (unsigned r = 0; r < R; ++r) {
        vp[r] = allOnes;
        vn[r] = zero;
    }
    CpuText const text = work->texts[b.textWord];
    Block const* base = masks + b.maskOffset;
    std::uint64_t const pitch = b.pitch;
    for (std::uint64_t j = 0; j < text.size; ++j) {
        Byte c = static_cast<Byte>(text.data[j]);
        std::uint64_t cls = work->byteClass[c];
        Block const* row = base + static_cast<Size>(cls) * pitch;
        each_index<R>([&](Size r) ALPAKA_LAMBDA_INLINE {
            V eq = loadSimd<V>(row + r * L);
            stepFlat(vp[r], vn[r], eq);
        });
    }
    CpuSlot const* slots = work->slots + b.slotBase;
    for (std::uint32_t i = 0; i < b.numPatterns; ++i) {
        std::uint32_t pack = i / L;
        std::uint32_t lane = i % L;
        Block live = liveMaskFor<Block>(slots[i].len, 0, sizeof(Block) * 8u);
        Block pv = static_cast<Block>(vp[pack][lane] & live);
        Block nv = static_cast<Block>(vn[pack][lane] & live);
        std::int64_t dist = static_cast<std::int64_t>(text.size)
            + static_cast<std::int64_t>(popcountBlock(pv)) - static_cast<std::int64_t>(popcountBlock(nv));
        work->output[slots[i].rank] = static_cast<long>(dist);
    }
}

constexpr unsigned MAX_BOUNDED_HEIGHT = 20;

template<class V>
struct BoundedColumn {
    V vp;
    V vn;
};

template<class V>
struct BoundedCarry {
    V pc;
    V nc;
};

template<class V>
constexpr Size boundedSectionSteps = V::width() == 1 ? 3 : V::width() == 2 ? 5 : V::width() >= 8 ? 1 : 2;

template<class V, Size Active, Size Steps>
ALPAKA_FN_INLINE void boundedColumns(std::array<BoundedColumn<V>, Active>& state,
                                     std::array<BoundedCarry<V>, Steps>& carry,
                                     std::array<const std::uint64_t*, Steps> const& rows, std::uint64_t pitch) {
    each_index<Active>([&](Size h) ALPAKA_LAMBDA_INLINE {
        for (Size i = 0; i < Steps; ++i) {
            V eq = loadSimd<V>(rows[i] + h * static_cast<Size>(pitch));
            stepBlock(state[h].vp, state[h].vn, eq, carry[i].pc, carry[i].nc);
        }
    });
}

template<class V, Size Active>
void boundedSection(BoundedColumn<V>* output, const std::uint64_t* base, std::uint64_t height, std::uint64_t pitch,
                    std::uint64_t first, CpuText const& text, const Byte* byteClass, std::uint64_t begin,
                    std::uint64_t count) {
    constexpr Size Steps = boundedSectionSteps<V>;
    using Block = std::uint64_t;
    std::array<BoundedColumn<V>, Active> state;
    std::copy_n(output, Active, state.begin());
    V const one = V::fill(Block{1});
    V const zero = V::fill(Block{0});
    std::uint64_t pos = 0;
    for (; pos + Steps <= count; pos += Steps) {
        std::array<BoundedCarry<V>, Steps> carry;
        for (Size i = 0; i < Steps; ++i) carry[i] = {one, zero};
        std::array<const Block*, Steps> rows;
        for (Size i = 0; i < Steps; ++i) {
            Byte c = static_cast<Byte>(text.data[begin + pos + i]);
            std::uint64_t cls = byteClass[c];
            rows[i] = base + cls * height * pitch + first * pitch;
        }
        boundedColumns<V, Active, Steps>(state, carry, rows, pitch);
    }
    for (; pos < count; ++pos) {
        V pc = one;
        V nc = zero;
        std::uint64_t cls = byteClass[static_cast<Byte>(text.data[begin + pos])];
        const Block* row = base + cls * height * pitch + first * pitch;
        each_index<Active>([&](Size h) ALPAKA_LAMBDA_INLINE {
            V eq = loadSimd<V>(row + h * static_cast<Size>(pitch));
            stepBlock(state[h].vp, state[h].vn, eq, pc, nc);
        });
    }
    std::copy_n(state.begin(), Active, output);
}

template<class V, Size... I>
auto boundedSectionTableImpl(std::index_sequence<I...>) {
    using Fn = void (*)(BoundedColumn<V>*, const std::uint64_t*, std::uint64_t, std::uint64_t, std::uint64_t,
                        CpuText const&, const Byte*, std::uint64_t, std::uint64_t);
    return std::array<Fn, sizeof...(I)>{&boundedSection<V, I + 1>...};
}

template<class Block>
bool tallBoundedScan(CpuWork const* work, CpuBatch const& b, Block const* masks) {
    if constexpr (!std::is_same_v<Block, std::uint64_t>) {
        return false;
    } else {
        using V = alpaka::Simd<Block, lanesOf<Block>>;
        constexpr unsigned L = lanesOf<Block>;
        CpuSlot const* slots = work->slots + b.slotBase;
        std::uint64_t actualHeight = 0;
        std::uint64_t shortest = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t longest = 0;
        for (std::uint32_t i = 0; i < b.numPatterns; ++i) {
            std::uint64_t len = slots[i].len;
            std::uint64_t blocks = len / 64 + (len % 64 ? 1 : 0);
            actualHeight = std::max(actualHeight, blocks);
            shortest = std::min(shortest, len);
            longest = std::max(longest, len);
        }
        if (actualHeight == 0 || actualHeight > MAX_BOUNDED_HEIGHT) return false;
        CpuText const text = work->texts[b.textWord];
        std::array<BoundedColumn<V>, MAX_BOUNDED_HEIGHT> stateFull;
        V const allOnes = V::fill(std::numeric_limits<Block>::max());
        V const zero = V::fill(Block{0});
        for (std::uint64_t h = 0; h < actualHeight; ++h) stateFull[h] = {allOnes, zero};

        using Savings = std::array<Size, L>;
        auto includeSavings = [&](Savings& savings, std::uint64_t h) {
            for (unsigned lane = 0; lane < L; ++lane) {
                std::uint64_t live = lane < b.numPatterns ? liveMaskFor<Block>(slots[lane].len, h, 64) : 0;
                if (live == 0) continue;
                Block liveB = static_cast<Block>(live);
                Block pv = static_cast<Block>(stateFull[h].vp[lane] & liveB);
                Block nv = static_cast<Block>(stateFull[h].vn[lane] & liveB);
                int liveBits = popcountBlock(liveB);
                int sum = popcountBlock(pv) - popcountBlock(nv);
                savings[lane] += static_cast<Size>(liveBits - sum);
            }
        };
        auto maxSavings = [](Savings const& s) {
            Size m = 0;
            for (Size x : s) m = std::max(m, x);
            return m;
        };
        auto minSavings = [](Savings const& s) {
            Size m = std::numeric_limits<Size>::max();
            for (Size x : s) m = std::min(m, x);
            return m;
        };

        std::uint64_t const n = text.size;
        std::uint64_t const top = n + (n - std::min(shortest, n));
        std::uint64_t const bottom = longest + (longest - std::min(longest, n));
        std::uint64_t const gap = shortest - std::min(shortest, n);
        std::uint64_t improvement = 0;
        Savings retired{};
        std::uint64_t first = 0;
        std::uint64_t end = 0;
        constexpr Size Steps = boundedSectionSteps<V>;
        constexpr std::uint64_t interval = L >= 8 ? 48 : 20;
        static auto const sections = boundedSectionTableImpl<V>(
            std::make_index_sequence<MAX_BOUNDED_HEIGHT>{});
        std::uint64_t j = 0;
        const Block* base = masks + b.maskOffset;
        std::uint64_t const tableHeight = b.height;
        std::uint64_t const pitch = b.pitch;
        while (n - j >= Steps) {
            std::uint64_t count = std::min(n - j, interval) / Steps * Steps;
            while (first + 1 < actualHeight && first < end) {
                Savings next = retired;
                includeSavings(next, first);
                if (2 * j + improvement <= top + maxSavings(next)) break;
                retired = next;
                ++first;
            }
            std::uint64_t probe = std::min(actualHeight - 1, (j + gap + 32) / 64);
            Savings savings = retired;
            std::uint64_t h = first;
            if (first < probe && probe <= end) {
                for (; h < probe; ++h) includeSavings(savings, h);
                Size const least = minSavings(savings);
                std::uint64_t const cost = std::max(j + gap, probe * 64) - gap;
                if (least > cost) improvement = std::max(improvement, least - cost);
            }
            if (end < actualHeight) {
                for (; h < end; ++h) includeSavings(savings, h);
                std::uint64_t const last = count + (bottom - improvement + maxSavings(savings)) / 2;
                std::uint64_t const bcount = (last + 63) / 64;
                end = std::clamp(bcount, end, actualHeight);
            }
            if (end > first) {
                std::uint64_t const active = end - first;
                sections[active - 1](stateFull.data() + first, base, tableHeight, pitch, first, text,
                                     work->byteClass, j, count);
            }
            j += count;
        }
        for (; j < n; ++j) {
            V pc = V::fill(Block{1});
            V nc = zero;
            std::uint64_t cls = work->byteClass[static_cast<Byte>(text.data[j])];
            const Block* row = base + cls * tableHeight * pitch;
            for (std::uint64_t h = 0; h < actualHeight; ++h) {
                V eq = loadSimd<V>(row + static_cast<Size>(h) * static_cast<Size>(pitch));
                stepBlock(stateFull[h].vp, stateFull[h].vn, eq, pc, nc);
            }
        }
        for (std::uint32_t i = 0; i < b.numPatterns; ++i) {
            std::uint64_t len = slots[i].len;
            std::uint64_t blocks = len / 64 + (len % 64 ? 1 : 0);
            std::int64_t dist = static_cast<std::int64_t>(text.size);
            for (std::uint64_t h = 0; h < blocks; ++h) {
                Block live = liveMaskFor<Block>(len, h, 64);
                Block pv = static_cast<Block>(stateFull[h].vp[i] & live);
                Block nv = static_cast<Block>(stateFull[h].vn[i] & live);
                dist += static_cast<std::int64_t>(popcountBlock(pv))
                    - static_cast<std::int64_t>(popcountBlock(nv));
            }
            work->output[slots[i].rank] = static_cast<long>(dist);
        }
        return true;
    }
}

template<class Block>
void tallPanelScan(CpuWork const* work, CpuBatch const& b, Block const* masks) {
    using V = alpaka::Simd<Block, lanesOf<Block>>;
    constexpr unsigned L = lanesOf<Block>;
    constexpr unsigned Panel = 4;
    static_assert(2 * L <= 64, "carry buffer supports at most 32 lanes");
    static thread_local std::vector<std::uint64_t> carry;
    CpuText const text = work->texts[b.textWord];
    if (carry.size() < static_cast<Size>(text.size)) carry.resize(static_cast<Size>(text.size));
    Block const* base = masks + b.maskOffset;
    std::uint64_t const pitch = b.pitch;
    std::uint64_t const height = b.height;
    CpuSlot const* slots = work->slots + b.slotBase;
    std::array<std::int64_t, L> accum{};

    for (std::uint64_t p = 0; p < height; p += Panel) {
        std::array<V, Panel> vp;
        std::array<V, Panel> vn;
        V const allOnes = V::fill(std::numeric_limits<Block>::max());
        V const zero = V::fill(Block{0});
        for (unsigned s = 0; s < Panel; ++s) {
            vp[s] = allOnes;
            vn[s] = zero;
        }
        for (std::uint64_t j = 0; j < text.size; ++j) {
            Byte c = static_cast<Byte>(text.data[j]);
            std::uint64_t cls = work->byteClass[c];
            Block const* table = base + static_cast<Size>(cls) * static_cast<Size>(height) * static_cast<Size>(pitch)
                + static_cast<Size>(p) * static_cast<Size>(pitch);
            V pc;
            V nc;
            if (p == 0) {
                pc = V::fill(Block{1});
                nc = zero;
            } else {
                std::uint64_t bits = carry[static_cast<Size>(j)];
                pc = V([&](Size lane) ALPAKA_LAMBDA_INLINE { return static_cast<Block>((bits >> lane) & 1ull); });
                nc = V([&](Size lane) ALPAKA_LAMBDA_INLINE {
                    return static_cast<Block>((bits >> (static_cast<unsigned>(L) + lane)) & 1ull);
                });
            }
            each_index<Panel>([&](Size s) ALPAKA_LAMBDA_INLINE {
                V eq = loadSimd<V>(table + s * pitch);
                stepBlock(vp[s], vn[s], eq, pc, nc);
            });
            if (p + Panel < height) {
                std::uint64_t bits = 0;
                for (unsigned lane = 0; lane < L; ++lane) {
                    if (static_cast<Block>(pc[lane]) & Block{1}) bits |= std::uint64_t{1} << lane;
                    if (static_cast<Block>(nc[lane]) & Block{1}) bits |= std::uint64_t{1} << (L + lane);
                }
                carry[static_cast<Size>(j)] = bits;
            }
        }
        for (std::uint32_t i = 0; i < b.numPatterns; ++i) {
            std::uint64_t len = slots[i].len;
            for (unsigned s = 0; s < Panel; ++s) {
                std::uint64_t h = p + s;
                if (h >= height) break;
                Block live = liveMaskFor<Block>(len, h, sizeof(Block) * 8u);
                if (live == Block{0}) continue;
                Block pv = static_cast<Block>(vp[s][i] & live);
                Block nv = static_cast<Block>(vn[s][i] & live);
                accum[i] += static_cast<std::int64_t>(popcountBlock(pv))
                    - static_cast<std::int64_t>(popcountBlock(nv));
            }
        }
    }
    for (std::uint32_t i = 0; i < b.numPatterns; ++i) {
        work->output[slots[i].rank] = static_cast<long>(static_cast<std::int64_t>(text.size) + accum[i]);
    }
}

template<class Block>
void dispatchFlat(CpuWork const* work, CpuBatch const& b, Block const* masks) {
    if (b.packs == 1)
        flatScan<Block, 1>(work, b, masks);
    else if (b.packs == 2)
        flatScan<Block, 2>(work, b, masks);
    else if (b.packs == 3)
        flatScan<Block, 3>(work, b, masks);
    else
        flatScan<Block, 4>(work, b, masks);
}

void runBatch(CpuWork const* work, Size idx) {
    CpuBatch const& b = work->batches[idx];
    switch (b.kind) {
    case 0:
        dispatchFlat<std::uint8_t>(work, b, work->masks8);
        break;
    case 1:
        dispatchFlat<std::uint16_t>(work, b, work->masks16);
        break;
    case 2:
        dispatchFlat<std::uint32_t>(work, b, work->masks32);
        break;
    default:
        if (b.height == 1) {
            dispatchFlat<std::uint64_t>(work, b, work->masks64);
        } else {
            if (!tallBoundedScan<std::uint64_t>(work, b, work->masks64))
                tallPanelScan<std::uint64_t>(work, b, work->masks64);
        }
        break;
    }
}

struct CpuScan {
    static constexpr auto ompSchedule = OmpSchedule::dynamicBlocks;
    ALPAKA_FN_ACC void operator()(Acc auto const& acc, CpuWork const* work) const {
        for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{work->batchCount})) {
            runBatch(work, static_cast<Size>(idx.x()));
        }
    }
};

struct CpuPattern {
    std::uint32_t wordId = 0;
    std::uint64_t rank = 0;
    std::uint64_t len = 0;
    std::uint64_t blocks = 0;
};

struct OrientedWork {
    std::uint32_t textWord = 0;
    std::uint32_t patWord = 0;
    std::uint64_t rank = 0;
};

struct CpuScratch {
    std::vector<WordInfo> words;
    std::vector<std::uint32_t> uniformCounts;
    std::array<int, 256> uniformIdx{};
    std::vector<PairWork> planned, nextPlanned;
    std::vector<OrientedWork> oriented, sorted;
    std::vector<std::uint32_t> textCounts, textOffsets, textCursor;
    std::array<std::vector<CpuPattern>, 4> buckets;
    std::vector<CpuPattern> flat64, tall64;
    std::vector<CpuText> texts;
    std::vector<CpuSlot> slots;
    std::vector<CpuBatch> batches;
    std::vector<std::uint8_t> masks8;
    std::vector<std::uint16_t> masks16;
    std::vector<std::uint32_t> masks32;
    std::vector<std::uint64_t> masks64;
    std::array<std::uint64_t, 4> maskUsed{};
    DenseMap dense;
};

template<class Block>
void zeroAndMark(std::vector<Block>& buffer, std::uint64_t& used, std::uint32_t classes, std::uint64_t height,
                 std::uint64_t pitch, std::vector<CpuPattern> const& pats, Size begin, Size end,
                 std::vector<WordInfo> const& words, DenseMap const& dense, unsigned bits) {
    std::uint64_t entries = std::uint64_t{classes} * height * pitch;
    std::uint64_t total = used + entries;
    if (buffer.size() < total) buffer.resize(static_cast<Size>(total));
    std::fill(buffer.begin() + static_cast<std::ptrdiff_t>(used),
              buffer.begin() + static_cast<std::ptrdiff_t>(total), Block{0});
    for (Size lane = 0; lane < end - begin; ++lane) {
        CpuPattern const& p = pats[begin + lane];
        std::string_view w = words[p.wordId].bytes;
        for (std::uint64_t pos = 0; pos < p.len; ++pos) {
            Byte c = static_cast<Byte>(w[static_cast<Size>(pos)]);
            std::uint64_t cls = dense.id[c];
            std::uint64_t h = pos / bits;
            unsigned bit = static_cast<unsigned>(pos % bits);
            std::uint64_t index = used + (cls * height + h) * pitch + lane;
            buffer[static_cast<Size>(index)] |= static_cast<Block>(static_cast<Block>(1) << bit);
        }
    }
    used = total;
}

template<class Block>
void appendFlatBatches(CpuScratch& scratch, unsigned kind, std::vector<CpuPattern> const& pats,
                       std::uint32_t textWord, std::uint32_t classes) {
    constexpr unsigned L = lanesOf<Block>;
    Size const chunkMax = Size{FLAT_MAX_PACKS} * L;
    std::vector<Block>& buffer = [&]() -> std::vector<Block>& {
        if constexpr (std::is_same_v<Block, std::uint8_t>) return scratch.masks8;
        else if constexpr (std::is_same_v<Block, std::uint16_t>) return scratch.masks16;
        else if constexpr (std::is_same_v<Block, std::uint32_t>) return scratch.masks32;
        else return scratch.masks64;
    }();
    unsigned bits = sizeof(Block) * 8u;
    for (Size begin = 0; begin < pats.size(); begin += chunkMax) {
        Size end = std::min(pats.size(), begin + chunkMax);
        std::uint32_t count = static_cast<std::uint32_t>(end - begin);
        std::uint32_t packs = (count + L - 1u) / L;
        if (packs < 1u) packs = 1u;
        if (packs > FLAT_MAX_PACKS) packs = FLAT_MAX_PACKS;
        std::uint64_t pitch = std::uint64_t{packs} * L;
        std::uint64_t off = scratch.maskUsed[kind];
        zeroAndMark<Block>(buffer, scratch.maskUsed[kind], classes, 1, pitch, pats, begin, end, scratch.words,
                           scratch.dense, bits);
        CpuBatch b{};
        b.textWord = textWord;
        b.kind = kind;
        b.height = 1;
        b.packs = packs;
        b.pitch = pitch;
        b.slotBase = scratch.slots.size();
        b.numPatterns = count;
        b.maskOffset = off;
        scratch.batches.push_back(b);
        for (Size k = begin; k < end; ++k) scratch.slots.push_back(CpuSlot{pats[k].rank, pats[k].len});
    }
}

template<std::size_t BackendIndex>
void run(alpaka::concepts::Executor auto executor, char** input, Size count, long* output) {
    constexpr auto backend = std::get<BackendIndex>(backends);
    static auto device = onHost::makeDeviceSelector(backend).makeDevice(0);
    static auto queue = device.makeQueue(queueKind::blocking);
    static thread_local CpuScratch scratch;

    for (auto& v : scratch.buckets) v.clear();
    scratch.flat64.clear();
    scratch.tall64.clear();
    scratch.texts.clear();
    scratch.slots.clear();
    scratch.batches.clear();
    scratch.maskUsed.fill(0);

    Size const pairCount = pairs(count);
    if (pairCount == 0) return;

    prepareHost(input, count, scratch.words, scratch.uniformCounts, scratch.uniformIdx, scratch.dense);
    Size const uniformCount = [&] {
        unsigned c = 0;
        for (int v : scratch.uniformIdx)
            if (v >= 0) ++c;
        return static_cast<Size>(c);
    }();

    // Exact O(1) shortcuts.
    scratch.planned.clear();
    for (Size i = 0; i < count; ++i) {
        for (Size j = i + 1; j < count; ++j) {
            std::uint64_t rank = triangle<std::uint64_t>(static_cast<std::uint64_t>(count), i, j);
            long value = 0;
            if (hostO1Shortcut(scratch.words[i], scratch.words[j], scratch.uniformCounts,
                               static_cast<unsigned>(uniformCount), scratch.uniformIdx, value)) {
                output[rank] = value;
            } else {
                scratch.planned.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), rank});
            }
        }
    }

    // Bounded subsequence/duplicate certificate pass, sorted by estimated DP saving.
    auto saving = [&](PairWork const& p) {
        Size la = scratch.words[p.a].bytes.size();
        Size lb = scratch.words[p.b].bytes.size();
        Size sh = std::min(la, lb);
        Size lo = std::max(la, lb);
        return static_cast<double>(sh) * static_cast<double>((lo + 63) / 64);
    };
    std::sort(scratch.planned.begin(), scratch.planned.end(),
              [&](PairWork const& x, PairWork const& y) { return saving(x) > saving(y); });
    std::uint64_t budget = SUBSEQ_PROBE_BUDGET;
    scratch.nextPlanned.clear();
    for (PairWork const& p : scratch.planned) {
        WordInfo const& wa = scratch.words[p.a];
        WordInfo const& wb = scratch.words[p.b];
        std::uint64_t la = wa.bytes.size();
        std::uint64_t lb = wb.bytes.size();
        if (la == lb) {
            if (la != 0 && wa.hash == wb.hash && budget >= la) {
                budget -= la;
                if (std::memcmp(wa.bytes.data(), wb.bytes.data(), static_cast<Size>(la)) == 0) {
                    output[p.rank] = 0;
                    continue;
                }
            }
        } else if (budget != 0) {
            WordInfo const& sh = la < lb ? wa : wb;
            WordInfo const& lo = la < lb ? wb : wa;
            std::uint64_t shLen = sh.bytes.size();
            bool certified = true;
            const char* s = sh.bytes.data();
            const char* l = lo.bytes.data();
            const char* end = l + lo.bytes.size();
            const char* cur = l;
            for (std::uint64_t i = 0; i < shLen; ++i) {
                if (budget == 0) {
                    certified = false;
                    break;
                }
                --budget;
                const char* found = static_cast<const char*>(
                    std::memchr(cur, static_cast<unsigned char>(s[i]), static_cast<Size>(end - cur)));
                if (found == nullptr) {
                    certified = false;
                    break;
                }
                cur = found + 1;
            }
            if (certified) {
                output[p.rank] = static_cast<long>(lo.bytes.size() - shLen);
                continue;
            }
        }
        scratch.nextPlanned.push_back(p);
    }
    scratch.planned.swap(scratch.nextPlanned);
    if (scratch.planned.empty()) return;

    scratch.texts.resize(count);
    for (Size i = 0; i < count; ++i)
        scratch.texts[i] = {scratch.words[i].bytes.data(), static_cast<std::uint64_t>(scratch.words[i].bytes.size())};

    // Orientation heuristic and grouping by text word.
    scratch.oriented.clear();
    for (PairWork const& p : scratch.planned) {
        Size la = scratch.words[p.a].bytes.size();
        Size lb = scratch.words[p.b].bytes.size();
        std::uint32_t shorterWord, longerWord;
        Size sLen, lLen;
        if (la < lb) {
            shorterWord = p.a;
            longerWord = p.b;
            sLen = la;
            lLen = lb;
        } else if (lb < la) {
            shorterWord = p.b;
            longerWord = p.a;
            sLen = lb;
            lLen = la;
        } else {
            shorterWord = p.a;
            longerWord = p.b;
            sLen = la;
            lLen = la;
        }
        (void) lLen;
        std::uint32_t textWord, patWord;
        if (sLen <= 64) {
            textWord = longerWord;
            patWord = shorterWord;
        } else {
            textWord = shorterWord;
            patWord = longerWord;
        }
        scratch.oriented.push_back({textWord, patWord, p.rank});
    }
    scratch.textCounts.assign(count, 0);
    for (auto const& o : scratch.oriented) ++scratch.textCounts[o.textWord];
    scratch.textOffsets.resize(count + 1);
    scratch.textOffsets[0] = 0;
    for (Size i = 0; i < count; ++i) scratch.textOffsets[i + 1] = scratch.textOffsets[i] + scratch.textCounts[i];
    scratch.textCursor = scratch.textOffsets;
    scratch.sorted.resize(scratch.oriented.size());
    for (auto const& o : scratch.oriented) scratch.sorted[scratch.textCursor[o.textWord]++] = o;

    unsigned const classes = scratch.dense.classes;
    for (Size t = 0; t < count; ++t) {
        Size begin = scratch.textOffsets[t];
        Size end = scratch.textOffsets[t + 1];
        if (begin == end) continue;
        for (auto& v : scratch.buckets) v.clear();
        scratch.flat64.clear();
        scratch.tall64.clear();
        for (Size k = begin; k < end; ++k) {
            OrientedWork const& o = scratch.sorted[k];
            Size len = scratch.words[o.patWord].bytes.size();
            unsigned kind, bits;
            if (len <= 8) {
                kind = 0;
                bits = 8;
            } else if (len <= 16) {
                kind = 1;
                bits = 16;
            } else if (len <= 32) {
                kind = 2;
                bits = 32;
            } else {
                kind = 3;
                bits = 64;
            }
            std::uint64_t blocks = len / bits + (len % bits ? 1 : 0);
            CpuPattern cp{o.patWord, o.rank, len, blocks};
            if (kind == 3)
                (len <= 64 ? scratch.flat64 : scratch.tall64).push_back(cp);
            else
                scratch.buckets[kind].push_back(cp);
        }
        appendFlatBatches<std::uint8_t>(scratch, 0, scratch.buckets[0], static_cast<std::uint32_t>(t), classes);
        appendFlatBatches<std::uint16_t>(scratch, 1, scratch.buckets[1], static_cast<std::uint32_t>(t), classes);
        appendFlatBatches<std::uint32_t>(scratch, 2, scratch.buckets[2], static_cast<std::uint32_t>(t), classes);
        appendFlatBatches<std::uint64_t>(scratch, 3, scratch.flat64, static_cast<std::uint32_t>(t), classes);

        if (!scratch.tall64.empty()) {
            std::sort(scratch.tall64.begin(), scratch.tall64.end(), [](CpuPattern const& a, CpuPattern const& b) {
                if (a.blocks != b.blocks) return a.blocks > b.blocks;
                return a.len > b.len;
            });
            constexpr unsigned L = lanesOf<std::uint64_t>;
            for (Size tb = 0; tb < scratch.tall64.size(); tb += L) {
                Size te = std::min(scratch.tall64.size(), tb + L);
                std::uint64_t height = 1;
                for (Size k = tb; k < te; ++k) height = std::max(height, scratch.tall64[k].blocks);
                if (height > MAX_BOUNDED_HEIGHT) height = ((height + 3u) / 4u) * 4u;
                std::uint64_t off = scratch.maskUsed[3];
                zeroAndMark<std::uint64_t>(scratch.masks64, scratch.maskUsed[3], classes, height, L,
                                           scratch.tall64, tb, te, scratch.words, scratch.dense, 64);
                CpuBatch b{};
                b.textWord = static_cast<std::uint32_t>(t);
                b.kind = 3;
                b.height = height;
                b.packs = 1;
                b.pitch = L;
                b.slotBase = scratch.slots.size();
                b.numPatterns = static_cast<std::uint32_t>(te - tb);
                b.maskOffset = off;
                scratch.batches.push_back(b);
                for (Size k = tb; k < te; ++k) scratch.slots.push_back(CpuSlot{scratch.tall64[k].rank, scratch.tall64[k].len});
            }
        }
    }

    if (scratch.batches.empty()) return;
    CpuWork work{};
    work.texts = scratch.texts.data();
    work.slots = scratch.slots.data();
    work.batches = scratch.batches.data();
    work.batchCount = scratch.batches.size();
    work.byteClass = scratch.dense.id.data();
    work.masks8 = scratch.masks8.data();
    work.masks16 = scratch.masks16.data();
    work.masks32 = scratch.masks32.data();
    work.masks64 = scratch.masks64.data();
    work.output = output;

    auto const spec = onHost::FrameSpec{Vec{scratch.batches.size()}, Vec{Size{1}}, executor};
    queue.enqueue(spec, KernelBundle{CpuScan{}, &work});
    onHost::wait(queue);
}

} // namespace cpu

struct Compute {
    template<std::size_t BackendIndex>
    static void run(char** input, int count, long* result) {
        constexpr auto backend = std::get<BackendIndex>(backends);
        constexpr auto executor = getExecutor(backend);
        if (count < 2) return;
        if constexpr (getApi(backend) == api::host)
            cpu::run<BackendIndex>(executor, input, static_cast<Size>(count), result);
        else
            gpu::run<BackendIndex>(executor, input, static_cast<Size>(count), result);
    }
};

} // namespace

LEV_ALPAKA_DEFINE_BACKEND_EXPORTS(Compute)
