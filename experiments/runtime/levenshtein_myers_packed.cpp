// Exact byte Levenshtein distances with the MyersPacked SIMD algorithm (CPU + GPU through Alpaka).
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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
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
    std::array<std::uint32_t, 256> counts{};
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
                 DenseMap& dense, bool collectCounts = false) {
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
        if (collectCounts) wi.counts.fill(0u);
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
            if (collectCounts) ++wi.counts[c];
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
                    unsigned uniformCount, std::array<int, 256> const& uniformIdx, long& out,
                    unsigned* kindOut = nullptr) {
    Size const la = a.bytes.size();
    Size const lb = b.bytes.size();
    if (la == 0 || lb == 0) {
        out = static_cast<long>(std::max(la, lb));
        if (kindOut) *kindOut = 1;
        return true;
    }
    if (a.uniform || b.uniform) {
        if (kindOut) *kindOut = 2;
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
        if (kindOut) *kindOut = 3;
        return true;
    }
    return false;
}

bool hostDuplicate(WordInfo const& a, WordInfo const& b) {
    Size const la = a.bytes.size();
    if (la == 0 || la != b.bytes.size() || a.hash != b.hash) return false;
    return std::memcmp(a.bytes.data(), b.bytes.data(), la) == 0;
}

// Necessary condition for the shorter word to be a subsequence of the longer one.
bool hostSubsequenceCandidate(WordInfo const& a, WordInfo const& b) {
    Size const la = a.bytes.size();
    Size const lb = b.bytes.size();
    if (la == 0 || lb == 0 || la == lb) return false;
    WordInfo const& sh = la < lb ? a : b;
    WordInfo const& lo = la < lb ? b : a;
    for (unsigned w = 0; w < 4; ++w)
        if ((sh.support[w] & ~lo.support[w]) != 0) return false;
    for (unsigned w = 0; w < 4; ++w) {
        std::uint64_t bits = sh.support[w];
        while (bits != 0) {
            unsigned const bit = static_cast<unsigned>(std::countr_zero(bits));
            bits &= bits - 1;
            unsigned const c = w * 64u + bit;
            if (sh.counts[c] > lo.counts[c]) return false;
        }
    }
    return true;
}

bool hostSubsequenceShortcut(WordInfo const& a, WordInfo const& b, long& out) {
    if (!hostSubsequenceCandidate(a, b)) return false;
    WordInfo const& sh = a.bytes.size() < b.bytes.size() ? a : b;
    WordInfo const& lo = a.bytes.size() < b.bytes.size() ? b : a;
    char const* s = sh.bytes.data();
    char const* l = lo.bytes.data();
    char const* end = l + lo.bytes.size();
    char const* cur = l;
    for (Size i = 0; i < sh.bytes.size(); ++i) {
        char const* const found = static_cast<char const*>(
            std::memchr(cur, static_cast<unsigned char>(s[i]), static_cast<Size>(end - cur)));
        if (found == nullptr) return false;
        cur = found + 1;
    }
    out = static_cast<long>(lo.bytes.size() - sh.bytes.size());
    return true;
}

struct PairWork {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    std::uint64_t rank = 0;
    double score = 0.0;
};

// ---------------------------------------------------------------------------
// GPU placement: precomputed class masks, device prep kernel, blocked wavefront,
// occupancy-floor wave planner, subsequence certificate, and long-word fallback.
// ---------------------------------------------------------------------------

namespace gpu {

namespace warp = alpaka::onAcc::warp;
constexpr auto whole = warp::participation::wholeWarp;
constexpr std::uint32_t MAX_B = 6;
// b values with a compile-time specialized tick loop. Larger b uses the generic
// global-memory wave path, which stays exact for unusual tall patterns.
constexpr std::uint32_t FAST_B_MAX = 4;
constexpr std::uint64_t MASK_TABLE_LIMIT_BYTES = 8ull << 20;
#ifndef LEV_PACKED_TARGET_WARPS_PER_SM
#    define LEV_PACKED_TARGET_WARPS_PER_SM 4
#endif
#ifndef LEV_WARPS_PER_BLOCK
#    define LEV_WARPS_PER_BLOCK 1
#endif
constexpr Size max_warps_per_block = std::max(Size{1}, Size{LEV_WARPS_PER_BLOCK});
constexpr std::uint32_t INVALID_PAIR = 0xFFFFFFFFu;
constexpr std::uint32_t C_ADV = 12;
constexpr std::uint32_t C_SHFL = 2;
// Pack multiple pairs per warp only when the shorter (text) word is short.
// Longer texts stay at one warp per pair to avoid losing latency hiding.
constexpr std::uint32_t PACK_TEXT_MAX = 64;
// Largest text staged in shared memory per group. Longer texts use the exact
// global-text path while keeping the shared match masks.
constexpr std::uint32_t TEXT_STAGE_LIMIT = 4096;
constexpr std::uint32_t SHARED_MASK_FLAG = 1u;
constexpr std::uint32_t SHARED_TEXT_FLAG = 2u;
// Shared masks in [class][lane] order, built by the warp from the pattern.
constexpr std::uint32_t TALL_LAYOUT_FLAG = 4u;
constexpr unsigned WAVE_BUCKET_G = 10;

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
    std::uint64_t patOffset = 0;
    std::uint32_t patWord = 0;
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
    std::uint32_t maskSlotWords = 0;
    std::uint32_t textSlotBytes = 0;
    std::uint32_t arenaMaskBytes = 0;
    std::uint32_t textBase = 0;
    std::uint32_t arenaBytes = 0;
    std::uint32_t flags = 0;
    std::uint32_t waveTicks = 0;
};

struct TallTask {
    std::uint32_t pairIndex = INVALID_PAIR;
    std::uint32_t textBase = 0;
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
    std::uint64_t tallOff = 0;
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

ConfigChoice chooseConfig(std::uint32_t B, std::uint32_t S, std::uint32_t W, bool allowPacking) {
    ConfigChoice best{};
    if (!allowPacking) {
        if (B == 0 || W == 0) return best;
        std::uint32_t b = (B + W - 1u) / W;
        if (b == 0 || b > MAX_B) return best;
        std::uint32_t h = (B + b - 1u) / b;
        if (h == 0 || h > W) return best;
        std::uint64_t ticks = std::uint64_t{S} + h - 1u;
        if (ticks > std::numeric_limits<std::uint32_t>::max()) return best;
        std::uint64_t ops = ticks * (std::uint64_t{b} * C_ADV + (h > 1 ? C_SHFL : 0u));
        std::uint64_t cost = ops * W;
        return {true, W, b, h, 1u, cost};
    }
    for (std::uint32_t g = 1; g <= W && g != 0; g <<= 1) {
        if (W % g != 0) continue;
        for (std::uint32_t b = 1; b <= FAST_B_MAX; ++b) {
            if (B > g * b) continue;
            std::uint32_t h = (B + b - 1u) / b;
            if (h == 0 || h > g) continue;
            std::uint64_t ticks = std::uint64_t{S} + h - 1u;
            if (ticks > std::numeric_limits<std::uint32_t>::max()) continue;
            std::uint64_t ops = ticks * (std::uint64_t{b} * C_ADV + (h > 1 ? C_SHFL : 0u));
            std::uint64_t cost = ops * g;
            if (!best.ok || cost < best.cost) best = {true, g, b, h, W / g, cost};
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

struct GpuHostShortcut {
    std::uint64_t rank = 0;
    long value = 0;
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
    std::vector<TallTask> tallTasks;
    std::uint32_t tallMaxArena = 0;
    std::vector<FallbackTask> fallbacks;
    std::vector<Byte> needMask;
    std::array<std::array<std::vector<std::uint32_t>, MAX_B + 1>, WAVE_BUCKET_G> buckets;
    std::vector<PairWork> plannedWork;
    DenseMap dense;
    // Cached input and plan/device state. cacheValid is set only after a miss
    // has uploaded metadata and built masks, so a hit can reuse device state.
    std::vector<char> cachedBytes;
    std::vector<std::uint64_t> cachedLengths;
    std::size_t cachedWordCount = 0;
    bool cacheValid = false;
    std::vector<GpuHostShortcut> hostShortcuts;
    Layout layout{};
    Size metaBytes = 0;
    std::uint32_t totalMaskWords = 0;
    std::uint64_t workspaceWords = 0;
    bool masksEnabled = false;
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

struct MaskBuildKernel {
    ALPAKA_FN_ACC void operator()(Acc auto const& acc, const Byte* meta, Layout layout, std::uint32_t wordCount,
                                  std::uint32_t classes, std::uint32_t totalMaskWords, std::uint32_t* masks) const {
        const WordDesc* words = reinterpret_cast<const WordDesc*>(meta + layout.wordOff);
        const Byte* packed = meta + layout.packedOff;
        for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{totalMaskWords})) {
            std::uint32_t const i = static_cast<std::uint32_t>(idx.x());
            if (i >= totalMaskWords) continue;
            std::uint32_t lo = 0, hi = wordCount;
            while (lo < hi) {
                std::uint32_t const mid = (lo + hi) / 2;
                if (words[mid].maskOffset <= i)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo == 0) continue;
            WordDesc const d = words[lo - 1];
            if (d.blockStride == 0 || d.blocks == 0) continue;
            std::uint32_t const local = i - d.maskOffset;
            std::uint32_t const cls = local / d.blocks;
            if (cls >= classes) continue;
            std::uint32_t const block = local - cls * d.blocks;
            std::uint64_t const bitBase = std::uint64_t{block} * 32u;
            std::uint64_t const endPos = bitBase + 32u;
            std::uint64_t const limit = d.length < endPos ? d.length : endPos;
            std::uint32_t mask = 0u;
            for (std::uint64_t pos = bitBase; pos < limit; ++pos) {
                Byte const clsByte = packed[d.byteOffset + pos];
                if (static_cast<std::uint32_t>(clsByte) == cls)
                    mask |= (std::uint32_t{1} << static_cast<std::uint32_t>(pos - bitBase));
            }
            masks[i] = mask;
        }
    }
};

ALPAKA_FN_ACC ALPAKA_FN_INLINE std::uint32_t tailMask(std::uint32_t len) {
    std::uint32_t bits = len & 31u;
    return bits ? ((std::uint32_t{1} << bits) - 1u) : 0xFFFFFFFFu;
}

struct BlockStep {
    std::uint32_t vp;
    std::uint32_t vn;
    std::uint32_t pc;
    std::uint32_t nc;
};

ALPAKA_FN_ACC ALPAKA_FN_INLINE BlockStep blockStep(std::uint32_t vp, std::uint32_t vn, std::uint32_t eq,
                                                   std::uint32_t pc, std::uint32_t nc) {
    std::uint32_t vc = eq | vn;
    std::uint32_t sum = ((eq & vp) + vp) + nc;
    std::uint32_t hp = vn | ~(vp | eq | sum);
    std::uint32_t hn = vp & (eq | ~sum);
    std::uint32_t npc = hp >> 31;
    std::uint32_t nnc = hn >> 31;
    hp = (hp << 1) | pc;
    hn = (hn << 1) | nc;
    std::uint32_t nvp = hn | ~(vc | hp);
    std::uint32_t nvn = hp & vc;
    return {nvp, nvn, npc, nnc};
}

// One pair per warp with one 32-bit pattern block per lane (B <= W). The
// vertical and horizontal differences use the same formulation as
// levenshtein.cpp. The direct class masks are staged as [class][lane], so each
// lane reads its own bank, and the text is staged as dense classes with W
// zero-padding classes on both sides.
struct TallNothing {
    constexpr void operator()(const auto&) const {}
};

template<class V>
struct TallChanges {
    using Block = alpaka::GetValueType_t<V>;
    V positive, negative;

    static constexpr TallChanges ascending() { return {~V{}, V{}}; }
    constexpr int sum(Block rows) const {
        const Block live = ~Block{} >> (std::numeric_limits<Block>::digits - rows);
        return alpaka::popcount(positive & live) - alpaka::popcount(negative & live);
    }
};

template<class V>
struct TallCarry {
    using Block = alpaka::GetValueType_t<V>;
    V not_positive, negative;

    constexpr TallCarry below(const TallCarry& carry) const {
        return {(not_positive << Block{1}) | carry.not_positive, (negative << Block{1}) | carry.negative};
    }
    constexpr TallCarry last() const {
        constexpr Block row = std::numeric_limits<Block>::digits - 1;
        return {not_positive >> row, negative >> row};
    }
};

template<class V, class Between = TallNothing>
ALPAKA_FN_INLINE constexpr TallCarry<V> tallAdvance(TallChanges<V>& column, const V& matches,
                                                    const TallCarry<V>& carry, Between&& between = {},
                                                    bool commit = true) {
    auto& [up, down] = column;
    const auto& free = matches | down;
    const auto& sum = ((matches & up) + up) + carry.negative;
    const TallCarry<V> across{(up | matches | sum) & ~down, up & (matches | ~sum)};
    between(across);
    if (commit) {
        const auto& above = across.below(carry);
        up = (above.negative & free) | (above.not_positive & ~free);
        down = free & ~above.not_positive;
    }
    return across.last();
}

struct TallKernel {
    std::uint32_t dynSharedMemBytes = 0;

    ALPAKA_FN_ACC void operator()(Acc auto const& acc, const Byte* meta, Layout layout, std::uint32_t pairCount,
                                  std::uint32_t taskCount, std::uint32_t classes, std::uint32_t padClass,
                                  long* scores) const {
        constexpr std::uint32_t Wc = ALPAKA_TYPEOF(acc)::getWarpSize();
        std::uint32_t const lane = warp::getLaneIdx(acc);
        std::uint32_t* const shared = onAcc::getDynSharedMem<std::uint32_t>(acc);
        Byte* const sharedBytes = reinterpret_cast<Byte*>(shared);
        const TallTask* tasks = reinterpret_cast<const TallTask*>(meta + layout.tallOff);
        const PairDesc* pairs = reinterpret_cast<const PairDesc*>(meta + layout.pairOff);
        const Byte* resolved = meta + layout.resolvedOff;
        const Byte* packed = meta + layout.packedOff;
        for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::linearWarpsInGrid, IdxRange{taskCount})) {
            std::uint32_t const taskId = static_cast<std::uint32_t>(idx.x());
            if (taskId >= taskCount) continue;
            TallTask const task = tasks[taskId];
            std::uint32_t const slot = task.pairIndex;
            if (slot >= pairCount || resolved[slot] != 0) continue;
            PairDesc const d = pairs[slot];
            using Bits = std::uint32_t;
            std::uint32_t const B = d.blocks;
            if (B == 0u) continue;
            std::uint32_t const S = d.textLen;
            std::uint32_t* const maskTable = shared;
#pragma unroll 4
            for (std::uint32_t c = 0; c < classes; ++c) maskTable[c * Wc + lane] = 0u;
            if (lane < B) {
                std::uint32_t const first = lane * 32u;
                std::uint32_t const remain = d.patLen > first ? d.patLen - first : 0u;
                std::uint32_t const count = remain < 32u ? remain : 32u;
                Byte const* const pat = packed + d.patOffset + first;
                std::uint32_t* const maskLane = maskTable + lane;
#pragma unroll 4
                for (std::uint32_t i = 0; i < count; ++i) {
                    std::uint32_t const cls = static_cast<std::uint32_t>(pat[i]);
                    maskLane[cls * Wc] |= (std::uint32_t{1} << i);
                }
            }
            Byte* const buf = sharedBytes + task.textBase;
            Byte const* const src = packed + d.textOffset;
#pragma unroll 4
            for (std::uint32_t i = lane; i < S; i += Wc) buf[Wc + i] = src[i];
            buf[lane] = static_cast<Byte>(padClass);
            buf[Wc + S + lane] = static_cast<Byte>(padClass);
            onAcc::syncBlockThreads(acc);

            Byte const* const source = sharedBytes + task.textBase + (Wc - lane);
            std::uint32_t const* const tableLane = shared + lane;
            auto column = TallChanges<Bits>::ascending();
            TallCarry<Bits> above{.not_positive = ~Bits{0}, .negative = 0};
            const TallCarry<Bits> zero{};
            auto exchange = [&](const TallCarry<Bits>& across) {
                above = {warp::shflUp(acc, whole, across.not_positive, 1u),
                         warp::shflUp(acc, whole, across.negative, 1u)};
            };
            auto step = [&](const Bits& matches) {
                const TallCarry<Bits> carry = lane ? above.last() : zero;
                tallAdvance(column, matches, carry, exchange, true);
            };
            auto eqAt = [&](std::uint32_t t) ALPAKA_LAMBDA_INLINE -> Bits {
                return tableLane[static_cast<std::uint32_t>(source[t]) * Wc];
            };
            std::uint32_t const last = B - 1u;
            if (S >= Wc) {
                for (std::uint32_t t = 0; t < Wc; ++t) step(eqAt(t));
                Bits matches = eqAt(Wc);
#pragma unroll 4
                for (std::uint32_t t = Wc; t < S; ++t) {
                    const Bits next = eqAt(t + 1u);
                    step(matches);
                    matches = next;
                }
                for (std::uint32_t s = 0; s < last; ++s) {
                    const Bits next = eqAt(S + s);
                    const TallCarry<Bits> carry = lane ? above.last() : zero;
                    tallAdvance(column, next, carry, exchange, s < lane);
                }
            } else {
                // Short text with one warp per pair: the prologue commits every tick,
                // then the last lanes finish their staggered tail.
                for (std::uint32_t t = 0; t < S; ++t) step(eqAt(t));
                for (std::uint32_t s = 0; s < last; ++s) {
                    const Bits next = eqAt(S + s);
                    const TallCarry<Bits> carry = lane ? above.last() : zero;
                    tallAdvance(column, next, carry, exchange, s < lane);
                }
            }
            std::uint32_t const first = lane * 32u;
            std::uint32_t const remaining = d.patLen > first ? d.patLen - first : 0u;
            int delta = remaining ? column.sum(remaining < 32u ? remaining : 32u) : 0;
            for (std::uint32_t stepSize = Wc / 2u; stepSize != 0u; stepSize >>= 1)
                delta += warp::shflDown(acc, whole, delta, stepSize);
            if (lane == 0u) scores[d.rank] = static_cast<long>(d.textLen) + static_cast<long>(delta);
        }
    }
};

// One pair per warp (g == W). Text and masks are in shared memory (or text is
// read from global memory for texts longer than the staging window).
template<std::uint32_t TB, bool SharedText>
ALPAKA_FN_ACC ALPAKA_FN_INLINE void runSingleShared(Acc auto const& acc, WaveTask const& wave, PairDesc const& d,
                                                    std::uint32_t lane, std::uint32_t padClass,
                                                    Byte const* packed, Byte const* byteClass,
                                                    std::uint32_t const* shared, Byte const* sharedBytes,
                                                    long* scores) {
    constexpr std::uint32_t Wc = ALPAKA_TYPEOF(acc)::getWarpSize();
    std::uint32_t const rel = lane;
    std::uint32_t const B = d.blocks;
    std::uint32_t const S = d.textLen;
    std::uint32_t const h = (B + TB - 1u) / TB;
    std::uint32_t const laneBlock = rel * TB;

    std::uint32_t vp[TB];
    std::uint32_t vn[TB];
#pragma unroll
    for (std::uint32_t s = 0; s < TB; ++s) {
        vp[s] = 0xFFFFFFFFu;
        vn[s] = 0u;
    }
    std::uint32_t incoming = 0u;
    std::uint32_t const* maskPtr = shared + laneBlock;
    Byte const* textLane = SharedText ? (sharedBytes + wave.textBase + (Wc - rel)) : nullptr;

    auto loadCls = [&](std::uint32_t t) ALPAKA_LAMBDA_INLINE -> std::uint32_t {
        if constexpr (SharedText) {
            return static_cast<std::uint32_t>(textLane[t]);
        } else {
            bool const in = (t >= rel) && ((t - rel) < S);
            std::uint32_t const jj = in ? (t - rel) : 0u;
            return in ? static_cast<std::uint32_t>(packed[d.textOffset + jj]) : padClass;
        }
    };
    auto loadEqSet = [&](std::uint32_t t, std::uint32_t (&out)[TB]) ALPAKA_LAMBDA_INLINE {
        std::uint32_t const cls = loadCls(t);
        std::uint32_t const* row = maskPtr + cls * B;
#pragma unroll
        for (std::uint32_t s = 0; s < TB; ++s) out[s] = row[s];
    };
    auto shflCarry = [&](std::uint32_t out) ALPAKA_LAMBDA_INLINE -> std::uint32_t {
        return warp::shflUp(acc, whole, out, 1u, Wc);
    };
    auto applyTick = [&](std::uint32_t const (&eq)[TB], bool commit) ALPAKA_LAMBDA_INLINE {
        std::uint32_t const pc0 = (rel == 0u) ? 1u : (incoming & 1u);
        std::uint32_t const nc0 = (rel == 0u) ? 0u : ((incoming >> 1) & 1u);
        std::uint32_t pc = pc0;
        std::uint32_t nc = nc0;
        if constexpr (TB == 1) {
            BlockStep st = blockStep(vp[0], vn[0], eq[0], pc, nc);
            vp[0] = commit ? st.vp : vp[0];
            vn[0] = commit ? st.vn : vn[0];
            pc = st.pc;
            nc = st.nc;
            std::uint32_t const outgoing = commit ? (pc | (nc << 1)) : 0u;
            incoming = shflCarry(outgoing);
        } else {
            bool const laneHasBlock = (rel < h);
#pragma unroll
            for (std::uint32_t s = 0; s < TB; ++s) {
                BlockStep st = blockStep(vp[s], vn[s], eq[s], pc, nc);
                bool const apply = commit && (laneBlock + s < B);
                vp[s] = apply ? st.vp : vp[s];
                vn[s] = apply ? st.vn : vn[s];
                pc = apply ? st.pc : pc;
                nc = apply ? st.nc : nc;
            }
            std::uint32_t const outgoing = (commit && laneHasBlock) ? (pc | (nc << 1)) : 0u;
            incoming = shflCarry(outgoing);
        }
    };

    std::uint32_t const proEnd = S < Wc ? S : Wc;
    std::uint32_t eq[TB];
#pragma unroll 4
    for (std::uint32_t t = 0; t < proEnd; ++t) {
        std::uint32_t cur[TB];
        loadEqSet(t, cur);
        applyTick(cur, true);
    }
    if (proEnd < S) {
        loadEqSet(proEnd, eq);
#pragma unroll 4
        for (std::uint32_t t = proEnd; t < S; ++t) {
            std::uint32_t next[TB];
            loadEqSet(t + 1u, next);
            applyTick(eq, true);
#pragma unroll
            for (std::uint32_t s = 0; s < TB; ++s) eq[s] = next[s];
        }
    } else if (h > 1u) {
        loadEqSet(S, eq);
    }
#pragma unroll 4
    for (std::uint32_t s = 0; s + 1u < h; ++s) {
        std::uint32_t next[TB];
        loadEqSet(S + s + 1u, next);
        bool const commit = (s < rel);
        applyTick(eq, commit);
#pragma unroll
        for (std::uint32_t k = 0; k < TB; ++k) eq[k] = next[k];
    }

    std::int32_t dsum = 0;
#pragma unroll
    for (std::uint32_t s = 0; s < TB; ++s) {
        std::uint32_t const blk = laneBlock + s;
        std::uint32_t const live = (blk + 1u == B) ? tailMask(d.patLen) : 0xFFFFFFFFu;
        std::int32_t const diff = alpaka::popcount(vp[s] & live) - alpaka::popcount(vn[s] & live);
        dsum += (blk < B) ? diff : 0;
    }
    for (std::uint32_t off = Wc / 2u; off != 0u; off >>= 1)
        dsum += warp::shflDown(acc, whole, dsum, off, Wc);
    if (rel == 0u) scores[d.rank] = static_cast<long>(d.textLen) + static_cast<long>(dsum);
}

// Multiple pairs per warp (g < W), shared masks and shared text.
template<std::uint32_t TB>
ALPAKA_FN_ACC ALPAKA_FN_INLINE void runGroupShared(Acc auto const& acc, WaveTask const& wave, PairDesc const& d,
                                                   bool groupActive, std::uint32_t rel, std::uint32_t g,
                                                   std::uint32_t readGrp, std::uint32_t padClass,
                                                   Byte const* packed, Byte const* byteClass,
                                                   std::uint32_t const* shared, Byte const* sharedBytes,
                                                   long* scores) {
    std::uint32_t const B = d.blocks;
    std::uint32_t const S = groupActive ? d.textLen : 0u;
    std::uint32_t const h = (B + TB - 1u) / TB;
    std::uint32_t const laneBlock = rel * TB;

    std::uint32_t vp[TB];
    std::uint32_t vn[TB];
#pragma unroll
    for (std::uint32_t s = 0; s < TB; ++s) {
        vp[s] = 0xFFFFFFFFu;
        vn[s] = 0u;
    }
    std::uint32_t incoming = 0u;

    std::uint32_t const* maskPtr =
        shared + readGrp * wave.maskSlotWords + laneBlock;
    Byte const* textLane = sharedBytes + wave.textBase + readGrp * wave.textSlotBytes + (g - rel);

    auto loadEqSet = [&](std::uint32_t t, std::uint32_t (&out)[TB]) ALPAKA_LAMBDA_INLINE {
        std::uint32_t const cls = static_cast<std::uint32_t>(textLane[t]);
        std::uint32_t const* row = maskPtr + cls * B;
#pragma unroll
        for (std::uint32_t s = 0; s < TB; ++s) out[s] = row[s];
    };
    auto applyTick = [&](std::uint32_t const (&eq)[TB], bool commit) ALPAKA_LAMBDA_INLINE {
        std::uint32_t const pc0 = (rel == 0u) ? 1u : (incoming & 1u);
        std::uint32_t const nc0 = (rel == 0u) ? 0u : ((incoming >> 1) & 1u);
        std::uint32_t pc = pc0;
        std::uint32_t nc = nc0;
        if constexpr (TB == 1) {
            BlockStep st = blockStep(vp[0], vn[0], eq[0], pc, nc);
            vp[0] = commit ? st.vp : vp[0];
            vn[0] = commit ? st.vn : vn[0];
            pc = st.pc;
            nc = st.nc;
            std::uint32_t const outgoing = commit ? (pc | (nc << 1)) : 0u;
            incoming = warp::shflUp(acc, whole, outgoing, 1u, g);
        } else {
            bool const laneHasBlock = (rel < h);
#pragma unroll
            for (std::uint32_t s = 0; s < TB; ++s) {
                BlockStep st = blockStep(vp[s], vn[s], eq[s], pc, nc);
                bool const apply = commit && (laneBlock + s < B);
                vp[s] = apply ? st.vp : vp[s];
                vn[s] = apply ? st.vn : vn[s];
                pc = apply ? st.pc : pc;
                nc = apply ? st.nc : nc;
            }
            std::uint32_t const outgoing = (commit && laneHasBlock) ? (pc | (nc << 1)) : 0u;
            incoming = warp::shflUp(acc, whole, outgoing, 1u, g);
        }
    };

    std::uint32_t eq[TB];
    loadEqSet(0u, eq);
#pragma unroll 4
    for (std::uint32_t t = 0; t < wave.waveTicks; ++t) {
        std::uint32_t next[TB];
        loadEqSet(t + 1u, next);
        bool const commit = groupActive && (t < S + rel);
        applyTick(eq, commit);
#pragma unroll
        for (std::uint32_t s = 0; s < TB; ++s) eq[s] = next[s];
    }

    std::int32_t dsum = 0;
#pragma unroll
    for (std::uint32_t s = 0; s < TB; ++s) {
        std::uint32_t const blk = laneBlock + s;
        std::uint32_t const live = (blk + 1u == B) ? tailMask(d.patLen) : 0xFFFFFFFFu;
        std::int32_t const diff = alpaka::popcount(vp[s] & live) - alpaka::popcount(vn[s] & live);
        dsum += (groupActive && blk < B) ? diff : 0;
    }
    for (std::uint32_t off = g / 2u; off != 0u; off >>= 1)
        dsum += warp::shflDown(acc, whole, dsum, off, g);
    if (groupActive && rel == 0u)
        scores[d.rank] = static_cast<long>(d.textLen) + static_cast<long>(dsum);
}

// Generic exact warpfront using global masks and global text. Used when a wave
// exceeds the shared-memory cap, for very long texts, and for b > FAST_B_MAX.
ALPAKA_FN_ACC ALPAKA_FN_INLINE void runGlobalWave(Acc auto const& acc, WaveTask const& wave, PairDesc const& d,
                                                  bool groupActive, std::uint32_t rel, std::uint32_t g,
                                                  std::uint32_t padClass, Byte const* packed,
                                                  Byte const* byteClass, std::uint32_t const* masks,
                                                  long* scores) {
    std::uint32_t const b = wave.b;
    std::uint32_t const B = groupActive ? d.blocks : 0u;
    std::uint32_t const S = groupActive ? d.textLen : 0u;
    std::uint32_t const h = B ? (B + b - 1u) / b : 0u;
    std::uint32_t const laneBlock = rel * b;

    std::uint32_t vp[MAX_B];
    std::uint32_t vn[MAX_B];
    for (std::uint32_t s = 0; s < MAX_B; ++s) {
        vp[s] = 0xFFFFFFFFu;
        vn[s] = 0u;
    }
    std::uint32_t incoming = 0u;

    for (std::uint32_t t = 0; t < wave.waveTicks; ++t) {
        bool const inText = groupActive && (t >= rel) && ((t - rel) < S);
        std::uint32_t const jj = inText ? (t - rel) : 0u;
        std::uint32_t const cls = inText ? static_cast<std::uint32_t>(packed[d.textOffset + jj]) : padClass;
        bool const commit = groupActive && (static_cast<std::uint64_t>(t) < static_cast<std::uint64_t>(S) + rel);
        std::uint32_t const pc0 = (rel == 0u) ? 1u : (incoming & 1u);
        std::uint32_t const nc0 = (rel == 0u) ? 0u : ((incoming >> 1) & 1u);
        std::uint32_t pc = pc0;
        std::uint32_t nc = nc0;
        std::uint32_t const rowBase = d.maskOffset + cls * B;
        for (std::uint32_t s = 0; s < b; ++s) {
            std::uint32_t const blk = laneBlock + s;
            std::uint32_t const safeBlk = blk < B ? blk : (B ? B - 1u : 0u);
            std::uint32_t const eq = masks[rowBase + safeBlk];
            BlockStep st = blockStep(vp[s], vn[s], eq, pc, nc);
            bool const apply = commit && (blk < B);
            vp[s] = apply ? st.vp : vp[s];
            vn[s] = apply ? st.vn : vn[s];
            pc = apply ? st.pc : pc;
            nc = apply ? st.nc : nc;
        }
        std::uint32_t const outgoing = (commit && rel < h) ? (pc | (nc << 1)) : 0u;
        incoming = warp::shflUp(acc, whole, outgoing, 1u, g);
    }

    std::int32_t dsum = 0;
    for (std::uint32_t s = 0; s < b; ++s) {
        std::uint32_t const blk = laneBlock + s;
        std::uint32_t const live = (blk + 1u == d.blocks) ? tailMask(d.patLen) : 0xFFFFFFFFu;
        std::int32_t const diff = alpaka::popcount(vp[s] & live) - alpaka::popcount(vn[s] & live);
        dsum += (groupActive && blk < d.blocks) ? diff : 0;
    }
    for (std::uint32_t off = g / 2u; off != 0u; off >>= 1)
        dsum += warp::shflDown(acc, whole, dsum, off, g);
    if (groupActive && rel == 0u)
        scores[d.rank] = static_cast<long>(d.textLen) + static_cast<long>(dsum);
}

struct WaveKernel {
    std::uint32_t dynSharedMemBytes = 0;

    ALPAKA_FN_ACC void operator()(Acc auto const& acc, const Byte* meta, Layout layout, std::uint32_t pairCount,
                                  std::uint32_t numWaves, std::uint64_t waveSlotCount, std::uint64_t launchedWarps,
                                  const std::uint32_t* masks, long* scores, std::uint32_t classes,
                                  std::uint32_t padClass) const {
        constexpr std::uint32_t Wc = ALPAKA_TYPEOF(acc)::getWarpSize();
        std::uint32_t const lane = warp::getLaneIdx(acc);
        std::uint32_t* shared = nullptr;
        Byte* sharedBytes = nullptr;
        if (dynSharedMemBytes != 0u) {
            shared = onAcc::getDynSharedMem<std::uint32_t>(acc);
            sharedBytes = reinterpret_cast<Byte*>(shared);
        }
        const WaveTask* waves = reinterpret_cast<const WaveTask*>(meta + layout.waveOff);
        const std::uint32_t* waveIndex = reinterpret_cast<const std::uint32_t*>(meta + layout.waveIdxOff);
        const PairDesc* pairs = reinterpret_cast<const PairDesc*>(meta + layout.pairOff);
        const Byte* resolved = meta + layout.resolvedOff;
        const Byte* packed = meta + layout.packedOff;
        const Byte* byteClass = meta + layout.classOff;

        for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::linearWarpsInGrid, IdxRange{launchedWarps})) {
            std::uint64_t const waveId = static_cast<std::uint64_t>(idx.x());
            if (waveId >= numWaves) continue;
            WaveTask const wave = waves[waveId];
            std::uint32_t const g = wave.g;
            std::uint32_t const b = wave.b;
            std::uint32_t const rel = lane & (g - 1u);
            std::uint32_t const grp = lane / g;
            std::uint64_t const slotPos = wave.pairBase + grp;
            std::uint32_t const slotIndex =
                slotPos < waveSlotCount ? waveIndex[slotPos] : INVALID_PAIR;
            bool const valid = slotIndex != INVALID_PAIR && slotIndex < pairCount;
            std::uint32_t const safeIndex = waveIndex[wave.pairBase];
            PairDesc const d = pairs[valid ? slotIndex : safeIndex];
            bool const resolvedFlag = valid && resolved[slotIndex] != 0;
            bool const groupActive = valid && !resolvedFlag;
            if (g == Wc && !groupActive) continue;

            bool useShared = false;
            if (g == Wc)
                useShared = (wave.flags & SHARED_MASK_FLAG) != 0;
            else
                useShared = (wave.flags & (SHARED_MASK_FLAG | SHARED_TEXT_FLAG))
                    == (SHARED_MASK_FLAG | SHARED_TEXT_FLAG);

            if (useShared) {
                if (valid) {
                    std::uint32_t* dst = shared + grp * wave.maskSlotWords;
                    const std::uint32_t* src = masks + d.maskOffset;
                    std::uint32_t const count = classes * d.blocks;
                    for (std::uint32_t i = rel; i < count; i += g) dst[i] = src[i];
                    if (wave.flags & SHARED_TEXT_FLAG) {
                        Byte* buf = sharedBytes + wave.textBase + grp * wave.textSlotBytes;
                        std::uint32_t const L = wave.textSlotBytes;
                        std::uint32_t const S = d.textLen;
                        Byte const* srcText = packed + d.textOffset;
                        for (std::uint32_t i = rel; i < L; i += g) {
                            std::int32_t const j = static_cast<std::int32_t>(i) - static_cast<std::int32_t>(g);
                            Byte c = static_cast<Byte>(padClass);
                            if (j >= 0 && j < static_cast<std::int32_t>(S))
                                c = srcText[static_cast<std::uint32_t>(j)];
                            buf[i] = c;
                        }
                    }
                }
                onAcc::syncBlockThreads(acc);
            }

            if (g == Wc) {
                if (useShared) {
                    if (wave.flags & SHARED_TEXT_FLAG) {
                        switch (b) {
                        case 1: runSingleShared<1, true>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        case 2: runSingleShared<2, true>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        case 3: runSingleShared<3, true>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        case 4: runSingleShared<4, true>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        default: runGlobalWave(acc, wave, d, groupActive, rel, g, padClass, packed, byteClass, masks, scores); break;
                        }
                    } else {
                        switch (b) {
                        case 1: runSingleShared<1, false>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        case 2: runSingleShared<2, false>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        case 3: runSingleShared<3, false>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        case 4: runSingleShared<4, false>(acc, wave, d, lane, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                        default: runGlobalWave(acc, wave, d, groupActive, rel, g, padClass, packed, byteClass, masks, scores); break;
                        }
                    }
                } else {
                    runGlobalWave(acc, wave, d, groupActive, rel, g, padClass, packed, byteClass, masks, scores);
                }
            } else {
                if (useShared) {
                    std::uint32_t const readGrp = valid ? grp : 0u;
                    switch (b) {
                    case 1: runGroupShared<1>(acc, wave, d, groupActive, rel, g, readGrp, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                    case 2: runGroupShared<2>(acc, wave, d, groupActive, rel, g, readGrp, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                    case 3: runGroupShared<3>(acc, wave, d, groupActive, rel, g, readGrp, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                    case 4: runGroupShared<4>(acc, wave, d, groupActive, rel, g, readGrp, padClass, packed, byteClass, shared, sharedBytes, scores); break;
                    default: runGlobalWave(acc, wave, d, groupActive, rel, g, padClass, packed, byteClass, masks, scores); break;
                    }
                } else {
                    runGlobalWave(acc, wave, d, groupActive, rel, g, padClass, packed, byteClass, masks, scores);
                }
            }
        }
    }
};

// Exact fallback for arbitrary-length patterns or oversized mask tables. Each
// warp builds 32-bit match words in W-bit ballot chunks, supports wave32/wave64
// and subgroup widths below 32, and keeps Myers block state in the workspace.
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
                Byte const ch = txtBytes[j];
                std::uint32_t pc = 1, nc = 0;
                for (std::uint64_t b = 0; b < blocks; ++b) {
                    std::uint32_t eq = 0;
                    std::uint32_t chunk = 0;
                    while (chunk < 32u) {
                        std::uint32_t lanePos = chunk + lane;
                        std::uint64_t pos = b * 32 + lanePos;
                        int match = (lanePos < 32u && pos < pat.length && patBytes[pos] == ch) ? 1 : 0;
                        auto bits = warp::ballot(acc, whole, match);
                        std::uint64_t mask = static_cast<std::uint64_t>(bits);
                        if (W >= 32u) {
                            eq |= static_cast<std::uint32_t>(mask);
                            break;
                        }
                        eq |= static_cast<std::uint32_t>(mask) << chunk;
                        chunk += W;
                    }
                    if (lane == 0) {
                        std::uint32_t vpv = vp[b];
                        std::uint32_t vnv = vn[b];
                        std::uint32_t vc = eq | vnv;
                        std::uint32_t sum = ((eq & vpv) + vpv) + nc;
                        std::uint32_t hp = vnv | ~(vpv | eq | sum);
                        std::uint32_t hn = vpv & (eq | ~sum);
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
                    std::uint32_t const live = (b + 1 == blocks) ? tailMask(static_cast<std::uint32_t>(pat.length)) : 0xFFFFFFFFu;
                    dist += static_cast<std::int64_t>(alpaka::popcount(vp[b] & live))
                        - static_cast<std::int64_t>(alpaka::popcount(vn[b] & live));
                }
                scores[pd.rank] = static_cast<long>(dist);
            }
        }
    }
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

    // Validate the cached plan by exact input bytes. This detects moved buffers,
    // in-place mutation, changed lengths and word order (mirrors the CPU path).
    bool sameInput = scratch.cacheValid && scratch.cachedWordCount == count;
    if (sameInput) {
        std::uint64_t off = 0;
        for (Size i = 0; i < count; ++i) {
            std::string_view w{input[i]};
            std::uint64_t len = w.size();
            if (len != scratch.cachedLengths[i]
                || (len != 0
                    && std::memcmp(scratch.cachedBytes.data() + off, w.data(), static_cast<Size>(len)) != 0)) {
                sameInput = false;
                break;
            }
            off += len;
        }
    }
    if (!sameInput) scratch.cacheValid = false;

    if (sameInput) {
        for (Size i = 0; i < count; ++i) scratch.words[i].bytes = std::string_view{input[i]};
        for (auto const& e : scratch.hostShortcuts) output[e.rank] = e.value;
        if (scratch.pairDescs.empty()) return;
    } else {
        prepareHost(input, count, scratch.words, scratch.uniformCounts, scratch.uniformIdx, scratch.dense, true);
    }
    Size const uniformCount = [&] {
        unsigned c = 0;
        for (int v : scratch.uniformIdx)
            if (v >= 0) ++c;
        return static_cast<Size>(c);
    }();
    auto storeInputCache = [&]() {
        scratch.cachedWordCount = count;
        scratch.cachedLengths.resize(count);
        std::uint64_t totalBytes = 0;
        for (Size i = 0; i < count; ++i) {
            scratch.cachedLengths[i] = scratch.words[i].bytes.size();
            totalBytes += scratch.cachedLengths[i];
        }
        scratch.cachedBytes.resize(static_cast<Size>(totalBytes));
        std::uint64_t off = 0;
        for (Size i = 0; i < count; ++i) {
            std::uint64_t len = scratch.cachedLengths[i];
            if (len != 0)
                std::memcpy(scratch.cachedBytes.data() + off, scratch.words[i].bytes.data(), static_cast<Size>(len));
            off += len;
        }
        scratch.cacheValid = true;
    };

    if (!sameInput) {
    std::uint32_t const classes = scratch.dense.classes;
    std::uint32_t const padClass = static_cast<std::uint32_t>(scratch.dense.id[0]);

    // Packed bytes: dense class bytes, with W padding class bytes around each
    // word for safe dummy reads. Device code then needs no byte-class table load.
    Size const pad = Wsize;
    Size totalPacked = pad;
    for (auto const& wi : scratch.words) totalPacked += wi.bytes.size() + pad;
    scratch.packed.assign(totalPacked, static_cast<Byte>(padClass));
    scratch.wordDescs.resize(count);
    Size cursor = pad;
    for (Size i = 0; i < count; ++i) {
        WordDesc d{};
        d.byteOffset = cursor;
        d.length = scratch.words[i].bytes.size();
        std::uint64_t blocks = d.length / 32 + (d.length % 32 ? 1 : 0);
        d.blocks = blocks <= std::numeric_limits<std::uint32_t>::max() ? static_cast<std::uint32_t>(blocks) : 0u;
        Byte const* const src = reinterpret_cast<Byte const*>(scratch.words[i].bytes.data());
        Byte* const dst = scratch.packed.data() + cursor;
        Byte const* const map = scratch.dense.id.data();
        for (Size k = 0; k < scratch.words[i].bytes.size(); ++k)
            dst[k] = map[src[k]];
        cursor += scratch.words[i].bytes.size() + pad;
        scratch.wordDescs[i] = d;
    }
    std::uint32_t const maxFastBlocks = W * MAX_B;
    std::uint64_t totalMaskWords64 = 0;
    std::uint64_t totalMaskBlocks64 = 0;
    for (Size i = 0; i < count; ++i) {
        WordDesc const& d = scratch.wordDescs[i];
        std::uint64_t blocks = d.length / 32 + (d.length % 32 ? 1 : 0);
        if (blocks > 0 && blocks <= maxFastBlocks) {
            totalMaskWords64 += std::uint64_t{classes} * blocks;
            totalMaskBlocks64 += blocks;
        }
    }
    bool const masksEnabled = totalMaskWords64 * sizeof(std::uint32_t) <= MASK_TABLE_LIMIT_BYTES
        && totalMaskWords64 <= std::numeric_limits<std::uint32_t>::max()
        && totalMaskBlocks64 <= std::numeric_limits<std::uint32_t>::max();
    std::uint32_t totalMaskWords = 0;
    if (masksEnabled) {
        std::uint32_t taskCursor = 0;
        std::uint32_t maskCursor = 0;
        for (Size i = 0; i < count; ++i) {
            WordDesc& d = scratch.wordDescs[i];
            std::uint64_t blocks = d.length / 32 + (d.length % 32 ? 1 : 0);
            if (d.blocks != 0 && blocks > 0 && blocks <= maxFastBlocks) {
                d.blockStride = d.blocks;
                d.maskOffset = maskCursor;
                d.maskTaskBase = taskCursor;
                taskCursor += d.blocks;
                maskCursor += classes * d.blocks;
            } else {
                d.blockStride = 0;
                d.maskOffset = maskCursor;
                d.maskTaskBase = taskCursor;
            }
        }
        totalMaskWords = maskCursor;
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
    scratch.hostShortcuts.clear();
    scratch.pairDescs.reserve(pairCount);
    scratch.plans.reserve(pairCount);
    for (Size i = 0; i < count; ++i) {
        for (Size j = i + 1; j < count; ++j) {
            std::uint64_t rank = triangle<std::uint64_t>(static_cast<std::uint64_t>(count), i, j);
            WordInfo const& wi = scratch.words[i];
            WordInfo const& wj = scratch.words[j];
            long value = 0;
            if (hostO1Shortcut(wi, wj, scratch.uniformCounts,
                               static_cast<unsigned>(uniformCount), scratch.uniformIdx, value)) {
                output[rank] = value;
                scratch.hostShortcuts.push_back({rank, value});
            } else if (hostDuplicate(wi, wj)) {
                output[rank] = 0;
                scratch.hostShortcuts.push_back({rank, 0L});
            } else if (hostSubsequenceShortcut(wi, wj, value)) {
                output[rank] = value;
                scratch.hostShortcuts.push_back({rank, value});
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
    if (numPlanned == 0) {
        storeInputCache();
        return;
    }

    // Orient every fast pair with the longer word as pattern. Short texts may
    // pack several pairs per warp; long texts use one warp per pair.
    scratch.fallbacks.clear();
    std::uint64_t workspaceWords = 0;
    Size numFast = 0;
    for (Size pi = 0; pi < numPlanned; ++pi) {
        PairDesc& pd = scratch.pairDescs[pi];
        GpuPlan plan{};
        WordDesc const& wa = scratch.wordDescs[pd.wa];
        WordDesc const& wb = scratch.wordDescs[pd.wb];
        std::uint32_t patWord = wa.length >= wb.length ? pd.wa : pd.wb;
        std::uint32_t textWord = wa.length >= wb.length ? pd.wb : pd.wa;
        WordDesc const& pat = scratch.wordDescs[patWord];
        WordDesc const& text = scratch.wordDescs[textWord];
        bool useFast = false;
        ConfigChoice cfg{};
        if (masksEnabled && pat.blockStride != 0 && pat.blocks != 0 && pat.length > 0
            && pat.length <= std::numeric_limits<std::uint32_t>::max()
            && text.length <= std::numeric_limits<std::uint32_t>::max()
            && pat.blocks <= maxFastBlocks) {
            bool const allowPacking = text.length <= PACK_TEXT_MAX;
            cfg = chooseConfig(pat.blocks, static_cast<std::uint32_t>(text.length), W, allowPacking);
            if (cfg.ok) useFast = true;
        }
        if (useFast) {
            plan.fast = true;
            plan.patWord = patWord;
            plan.textWord = textWord;
            plan.g = cfg.g;
            plan.b = cfg.b;
            plan.h = cfg.h;
            plan.P = cfg.P;
            plan.cost = cfg.cost;
            scratch.plans[pi] = plan;
            pd.patWord = patWord;
            pd.patOffset = pat.byteOffset;
            pd.textOffset = text.byteOffset;
            pd.textLen = static_cast<std::uint32_t>(text.length);
            pd.patLen = static_cast<std::uint32_t>(pat.length);
            pd.blocks = pat.blocks;
            pd.maskOffset = pat.maskOffset;
            pd.blockStride = pat.blockStride;
            ++numFast;
        } else {
            std::uint64_t la = wa.length;
            std::uint64_t lb = wb.length;
            std::uint64_t ba = la / 32 + (la % 32 ? 1 : 0);
            std::uint64_t bb = lb / 32 + (lb % 32 ? 1 : 0);
            long double costA = static_cast<long double>(ba) * static_cast<long double>(lb);
            long double costB = static_cast<long double>(bb) * static_cast<long double>(la);
            std::uint32_t fallbackPat = costA <= costB ? pd.wa : pd.wb;
            std::uint32_t fallbackText = costA <= costB ? pd.wb : pd.wa;
            std::uint64_t patBlocks = costA <= costB ? ba : bb;
            if (patBlocks == 0) patBlocks = 1;
            if (patBlocks > (std::numeric_limits<std::uint64_t>::max() - workspaceWords) / 2)
                throw std::bad_alloc{};
            workspaceWords += 2 * patBlocks;
            if (workspaceWords > static_cast<std::uint64_t>(std::numeric_limits<Size>::max() / sizeof(std::uint32_t)))
                throw std::bad_alloc{};
            FallbackTask ft{static_cast<std::uint32_t>(pi), fallbackPat, fallbackText, workspaceWords - 2 * patBlocks};
            scratch.fallbacks.push_back(ft);
            scratch.plans[pi] = plan;
        }
    }

    // Bucket fast pairs by (g, b) without a global sort. Single-pair waves are
    // emitted first (largest g); packed waves sort their bucket by text length.
    scratch.waves.clear();
    scratch.waveIndex.clear();
    scratch.tallTasks.clear();
    scratch.tallMaxArena = 0;
    for (auto& bucketG : scratch.buckets)
        for (auto& bucket : bucketG) bucket.clear();
    if (numFast != 0) {
        for (Size pi = 0; pi < numPlanned; ++pi) {
            if (!scratch.plans[pi].fast) continue;
            std::uint32_t const g = scratch.plans[pi].g;
            std::uint32_t const b = scratch.plans[pi].b;
            unsigned const ge = static_cast<unsigned>(std::countr_zero(g));
            if (ge >= WAVE_BUCKET_G) continue;
            scratch.buckets[ge][b].push_back(static_cast<std::uint32_t>(pi));
        }
        auto align16 = [](std::uint64_t x) { return (x + 15ull) & ~15ull; };
        std::uint64_t const sharedCap = [&]() -> std::uint64_t {
            std::uint64_t cap = 32ull * 1024ull;
            if (props.sharedMemPerBlockBytes != 0)
                cap = std::min<std::uint64_t>(48ull * 1024ull,
                                              static_cast<std::uint64_t>(props.sharedMemPerBlockBytes));
            return std::max<std::uint64_t>(cap, 1024ull);
        }();
        for (int gi = static_cast<int>(WAVE_BUCKET_G) - 1; gi >= 0; --gi) {
            std::uint32_t const g = 1u << gi;
            if (g > W || W % g != 0) continue;
            std::uint32_t const P = W / g;
            for (std::uint32_t b = 1; b <= MAX_B; ++b) {
                auto& vec = scratch.buckets[static_cast<unsigned>(gi)][b];
                if (vec.empty()) continue;
                std::sort(vec.begin(), vec.end(), [&](std::uint32_t a, std::uint32_t c) {
                    std::uint32_t const ta = scratch.pairDescs[a].textLen;
                    std::uint32_t const tc = scratch.pairDescs[c].textLen;
                    if (ta != tc) return ta > tc;
                    return a < c;
                });
                for (Size pos = 0; pos < vec.size(); pos += P) {
                    std::uint64_t const pairBase = scratch.waveIndex.size();
                    for (std::uint32_t k = 0; k < P; ++k) {
                        Size const idx = pos + k;
                        scratch.waveIndex.push_back(idx < vec.size() ? vec[idx] : INVALID_PAIR);
                    }
                    std::uint64_t maxBlocks = 0;
                    std::uint64_t maxTextLen = 0;
                    std::uint64_t maxTicks = 0;
                    for (std::uint32_t k = 0; k < P; ++k) {
                        std::uint32_t const slot = scratch.waveIndex[pairBase + k];
                        if (slot == INVALID_PAIR) continue;
                        PairDesc const& pd = scratch.pairDescs[slot];
                        std::uint64_t const B = pd.blocks;
                        std::uint64_t const S = pd.textLen;
                        std::uint64_t const h = (B + b - 1u) / b;
                        maxBlocks = std::max(maxBlocks, B);
                        maxTextLen = std::max(maxTextLen, S);
                        maxTicks = std::max(maxTicks, S + h - 1u);
                    }
                    WaveTask wt{};
                    wt.g = g;
                    wt.b = b;
                    wt.pairBase = pairBase;
                    wt.waveTicks = static_cast<std::uint32_t>(maxTicks);
                    std::uint64_t const maskSlot =
                        std::uint64_t{classes} * maxBlocks + std::uint64_t{g} * b + 4u;
                    std::uint64_t const maskBytes = std::uint64_t{P} * maskSlot * sizeof(std::uint32_t);
                    std::uint64_t const textL = maxTextLen + 2u * std::uint64_t{g};
                    std::uint64_t const textBytes = std::uint64_t{P} * textL;
                    std::uint32_t flags = 0;
                    std::uint64_t arena = 0;
                    bool tallPlaced = false;
                    if (g == W && b == 1u && P == 1u && maxBlocks <= W) {
                        std::uint64_t const tallMaskWords = std::uint64_t{classes} * W;
                        std::uint64_t const tallMaskBytes = tallMaskWords * sizeof(std::uint32_t);
                        std::uint64_t const tallTextBase = align16(tallMaskBytes);
                        if (tallMaskBytes <= sharedCap
                            && tallMaskWords <= std::numeric_limits<std::uint32_t>::max()
                            && maxTextLen <= TEXT_STAGE_LIMIT
                            && textL <= std::numeric_limits<std::uint32_t>::max()
                            && tallTextBase <= std::numeric_limits<std::uint32_t>::max()
                            && tallTextBase <= sharedCap) {
                            std::uint64_t const candidate = align16(tallTextBase + textL);
                            if (candidate <= sharedCap) {
                                flags = SHARED_MASK_FLAG | SHARED_TEXT_FLAG | TALL_LAYOUT_FLAG;
                                wt.maskSlotWords = static_cast<std::uint32_t>(tallMaskWords);
                                wt.arenaMaskBytes = static_cast<std::uint32_t>(tallMaskBytes);
                                wt.textBase = static_cast<std::uint32_t>(tallTextBase);
                                wt.textSlotBytes = static_cast<std::uint32_t>(textL);
                                arena = candidate;
                                tallPlaced = true;
                            }
                        }
                    }
                    if (!tallPlaced
                        && b <= FAST_B_MAX && maskSlot <= std::numeric_limits<std::uint32_t>::max()) {
                        if (maskBytes <= sharedCap) {
                            flags |= SHARED_MASK_FLAG;
                            std::uint64_t const textBase = align16(maskBytes);
                            if (maxTextLen <= TEXT_STAGE_LIMIT && textL <= std::numeric_limits<std::uint32_t>::max()) {
                                std::uint64_t const candidate = align16(textBase + textBytes);
                                if (textBase <= sharedCap && candidate <= sharedCap) {
                                    flags |= SHARED_TEXT_FLAG;
                                    wt.textSlotBytes = static_cast<std::uint32_t>(textL);
                                    arena = candidate;
                                } else {
                                    arena = align16(maskBytes);
                                }
                            } else {
                                arena = align16(maskBytes);
                            }
                            wt.maskSlotWords = static_cast<std::uint32_t>(maskSlot);
                            wt.arenaMaskBytes = static_cast<std::uint32_t>(maskBytes);
                            wt.textBase = static_cast<std::uint32_t>(textBase);
                        }
                    }
                    if (arena > sharedCap) arena = 0;
                    if (arena == 0) flags = 0;
                    wt.flags = flags;
                    wt.arenaBytes = static_cast<std::uint32_t>(arena);
                    scratch.waves.push_back(wt);
                }
                vec.clear();
            }
        }
    }

    // Split tall-layout waves into a compact per-warp task list so the tall
    // kernel is self-contained, and compact the regular wave index.
    {
        std::vector<WaveTask> regularWaves;
        std::vector<std::uint32_t> regularIndex;
        regularWaves.reserve(scratch.waves.size());
        regularIndex.reserve(scratch.waveIndex.size());
        for (WaveTask const& wave : scratch.waves) {
            if ((wave.flags & TALL_LAYOUT_FLAG) != 0u) {
                std::uint64_t const pos = wave.pairBase;
                if (pos < scratch.waveIndex.size()) {
                    std::uint32_t const slot = scratch.waveIndex[pos];
                    if (slot != INVALID_PAIR && slot < numPlanned) {
                        scratch.tallTasks.push_back({slot, wave.textBase});
                        scratch.tallMaxArena = std::max(scratch.tallMaxArena, wave.arenaBytes);
                    }
                }
                continue;
            }
            WaveTask regular = wave;
            regular.pairBase = regularIndex.size();
            std::uint32_t const P = W / regular.g;
            for (std::uint32_t k = 0; k < P; ++k) {
                std::uint64_t const pos = wave.pairBase + k;
                regularIndex.push_back(pos < scratch.waveIndex.size() ? scratch.waveIndex[pos] : INVALID_PAIR);
            }
            regularWaves.push_back(regular);
        }
        scratch.waves.swap(regularWaves);
        scratch.waveIndex.swap(regularIndex);
    }

    // Some tall waves build their masks locally. Skip global mask precompute
    // for pattern words that no other regular wave reads.
    if (masksEnabled) {
        scratch.needMask.assign(count, Byte{0});
        for (WaveTask const& wave : scratch.waves) {
            std::uint32_t const P = W / wave.g;
            for (std::uint32_t k = 0; k < P; ++k) {
                std::uint64_t const pos = wave.pairBase + k;
                if (pos >= scratch.waveIndex.size()) continue;
                std::uint32_t const slot = scratch.waveIndex[pos];
                if (slot == INVALID_PAIR || slot >= numPlanned) continue;
                std::uint32_t const pw = scratch.pairDescs[slot].patWord;
                if (pw < count) scratch.needMask[pw] = Byte{1};
            }
        }
        std::uint32_t maskCursor = 0;
        for (Size i = 0; i < count; ++i) {
            WordDesc& d = scratch.wordDescs[i];
            d.maskOffset = maskCursor;
            if (d.blockStride != 0 && scratch.needMask[i] != 0) {
                maskCursor += classes * d.blocks;
            } else {
                d.blockStride = 0;
            }
        }
        totalMaskWords = maskCursor;
        for (Size pi = 0; pi < numPlanned; ++pi) {
            if (!scratch.plans[pi].fast) continue;
            WordDesc const& pat = scratch.wordDescs[scratch.plans[pi].patWord];
            scratch.pairDescs[pi].maskOffset = pat.maskOffset;
            scratch.pairDescs[pi].blockStride = pat.blockStride;
        }
    }

    scratch.totalMaskWords = totalMaskWords;
    scratch.workspaceWords = workspaceWords;
    scratch.masksEnabled = masksEnabled;
    } // !sameInput: rebuild plan

    std::uint32_t const gpuClasses = scratch.dense.classes;
    std::uint32_t const gpuPadClass = static_cast<std::uint32_t>(scratch.dense.id[0]);

    if (!sameInput) {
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
        lo.tallOff = take(scratch.tallTasks.size() * sizeof(TallTask));
        lo.fallbackOff = take(scratch.fallbacks.size() * sizeof(FallbackTask));
        scratch.layout = lo;
        scratch.metaBytes = std::max<Size>(1, static_cast<Size>(lay));
    }
    Layout const lo = scratch.layout;
    Size const metaBytes = scratch.metaBytes;

    auto& staging = persistent(metaBytes, [](Size n) { return onHost::allocMapped<Byte>(device, n); });
    auto& metaDev = persistent(metaBytes, [](Size n) { return onHost::alloc<Byte>(device, n); });
    Byte* hostMeta = staging.data();
    if (!sameInput) {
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
        put(lo.tallOff, scratch.tallTasks.data(), scratch.tallTasks.size() * sizeof(TallTask));
        put(lo.fallbackOff, scratch.fallbacks.data(), scratch.fallbacks.size() * sizeof(FallbackTask));
    }

    auto& masksBuf = persistent(std::max<Size>(1, static_cast<Size>(scratch.totalMaskWords)),
                                [](Size n) { return onHost::alloc<std::uint32_t>(device, n); });
    auto& scoresBuf = persistent(pairCount, [](Size n) { return onHost::allocMapped<long>(device, n); });
    auto& workspaceBuf = persistent(std::max<Size>(1, static_cast<Size>(scratch.workspaceWords)),
                                    [](Size n) { return onHost::alloc<std::uint32_t>(device, n); });

    if (!sameInput) onHost::memcpy(queue, metaDev, staging, metaBytes);
    if (!sameInput && scratch.masksEnabled && scratch.totalMaskWords != 0) {
        auto spec = makeThreadSpec(device, scratch.totalMaskWords, executor);
        queue.enqueue(spec, KernelBundle{MaskBuildKernel{}, static_cast<const Byte*>(metaDev.data()), lo,
                                         static_cast<std::uint32_t>(count), gpuClasses, scratch.totalMaskWords,
                                         masksBuf.data()});
    }
    std::uint32_t waveMaxArena = 0;
    for (auto const& wave : scratch.waves)
        if (wave.arenaBytes > waveMaxArena) waveMaxArena = wave.arenaBytes;
    auto launchTall = [&](auto const& q) {
        auto spec = onHost::FrameSpec{Vec{scratch.tallTasks.size()}, Vec{Wsize}, executor};
        q.enqueue(spec, KernelBundle{TallKernel{scratch.tallMaxArena}, static_cast<const Byte*>(metaDev.data()), lo,
                                     static_cast<std::uint32_t>(scratch.pairDescs.size()),
                                     static_cast<std::uint32_t>(scratch.tallTasks.size()),
                                     gpuClasses, gpuPadClass, scoresBuf.data()});
    };
    auto launchWaves = [&](auto const& q) {
        auto spec = onHost::FrameSpec{Vec{scratch.waves.size()}, Vec{Wsize}, executor};
        q.enqueue(spec, KernelBundle{WaveKernel{waveMaxArena}, static_cast<const Byte*>(metaDev.data()), lo,
                                     static_cast<std::uint32_t>(scratch.pairDescs.size()),
                                     static_cast<std::uint32_t>(scratch.waves.size()),
                                     static_cast<std::uint64_t>(scratch.waveIndex.size()),
                                     static_cast<std::uint64_t>(scratch.waves.size()),
                                     static_cast<const std::uint32_t*>(masksBuf.data()), scoresBuf.data(),
                                     gpuClasses, gpuPadClass});
    };
    auto launchFallbacks = [&]() {
        if (scratch.fallbacks.empty()) return;
        Size launched = 0;
        auto spec = makeWarpSpec(device, scratch.fallbacks.size(), executor, Wsize, launched);
        queue.enqueue(spec, KernelBundle{FallbackKernel{}, static_cast<const Byte*>(metaDev.data()), lo,
                                         static_cast<std::uint32_t>(scratch.pairDescs.size()),
                                         static_cast<std::uint32_t>(scratch.fallbacks.size()), launched,
                                         workspaceBuf.data(), scoresBuf.data()});
    };
    bool const bothFast = !scratch.tallTasks.empty() && !scratch.waves.empty();
    if (bothFast) {
        // Prep/mask work above used the blocking queue and is host-visible here.
        // Run tall and regular waves on independent nonblocking streams.
        static auto tallQueue = device.makeQueue(queueKind::nonBlocking);
        static auto waveQueue = device.makeQueue(queueKind::nonBlocking);
        launchTall(tallQueue);
        launchWaves(waveQueue);
        launchFallbacks();
        onHost::wait(tallQueue);
        onHost::wait(waveQueue);
    } else {
        if (!scratch.tallTasks.empty()) launchTall(queue);
        if (!scratch.waves.empty()) launchWaves(queue);
        launchFallbacks();
    }
    onHost::wait(queue);
    for (auto const& d : scratch.pairDescs) output[d.rank] = scoresBuf.data()[d.rank];
    if (!sameInput) storeInputCache();
}

} // namespace gpu


// ---------------------------------------------------------------------------
// CPU placement: adaptive 8/16/32/64-bit pattern-major SIMD packs, padded-height
// batches, dense class mask tables, persistent host buffers.
// ---------------------------------------------------------------------------

namespace cpu {

constexpr std::uint64_t SUBSEQ_PROBE_BUDGET = 32768;
constexpr std::uint32_t FLAT_MAX_PACKS = 8;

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
ALPAKA_FN_INLINE Block flatLiveMask(std::uint64_t len) {
    constexpr unsigned bits = sizeof(Block) * 8u;
    if (len >= bits) return std::numeric_limits<Block>::max();
    return static_cast<Block>((static_cast<Block>(1) << static_cast<unsigned>(len)) - static_cast<Block>(1));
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
    V free = eq | vn;
    V sum = (eq & vp) + vp;
    V anp = (vp | eq | sum) & complementSimd(vn);
    V aneg = vp & (eq | complementSimd(sum));
    V aboveNp = anp + anp;
    V aboveNeg = aneg + aneg;
    vp = (aboveNeg & free) | (aboveNp & complementSimd(free));
    vn = free & complementSimd(aboveNp);
}

template<class V>
ALPAKA_FN_INLINE void stepBlock(V& vp, V& vn, V const& eq, V& pc, V& nc) {
    using T = alpaka::GetValueType_t<V>;
    V vc = eq | vn;
    V sum = ((eq & vp) + vp) + nc;
    V hp = vn | complementSimd(vp | eq | sum);
    V hn = vp & (eq | complementSimd(sum));
    V npc = hp >> static_cast<T>(std::numeric_limits<T>::digits - 1);
    V nnc = hn >> static_cast<T>(std::numeric_limits<T>::digits - 1);
    hp = hp + hp + pc;
    hn = hn + hn + nc;
    vp = hn | complementSimd(vc | hp);
    vn = hp & vc;
    pc = npc;
    nc = nnc;
}

template<class T>
struct AlignedVec {
    T* ptr = nullptr;
    Size count = 0;

    AlignedVec() = default;
    AlignedVec(AlignedVec const&) = delete;
    AlignedVec& operator=(AlignedVec const&) = delete;
    AlignedVec(AlignedVec&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }
    AlignedVec& operator=(AlignedVec&& other) noexcept {
        if (this != &other) {
            std::free(ptr);
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }
    ~AlignedVec() { std::free(ptr); }

    Size size() const noexcept { return count; }
    T* data() noexcept { return ptr; }
    T const* data() const noexcept { return ptr; }
    T* begin() noexcept { return ptr; }
    T* end() noexcept { return ptr + count; }
    T const* begin() const noexcept { return ptr; }
    T const* end() const noexcept { return ptr + count; }
    T& operator[](Size i) noexcept { return ptr[i]; }
    T const& operator[](Size i) const noexcept { return ptr[i]; }

    void resize(Size newSize) {
        if (newSize <= count) return;
        Size bytes = newSize * sizeof(T);
        Size aligned = (bytes + 63u) & ~Size{63u};
        void* fresh = std::aligned_alloc(64, aligned == 0 ? 64 : aligned);
        if (!fresh) throw std::bad_alloc{};
        if (ptr && count) std::memcpy(fresh, ptr, count * sizeof(T));
        std::free(ptr);
        ptr = static_cast<T*>(fresh);
        count = newSize;
    }
};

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
        Byte cls = static_cast<Byte>(text.data[j]);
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
        Block live = flatLiveMask<Block>(slots[i].len);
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
    V not_positive;
    V negative;
};

template<class V>
ALPAKA_FN_INLINE BoundedCarry<V> advanceBlock(V& vp, V& vn, V const& eq, BoundedCarry<V> const& carry) {
    using T = alpaka::GetValueType_t<V>;
    V vc = eq | vn;
    V sum = ((eq & vp) + vp) + carry.negative;
    V anp = (vp | eq | sum) & complementSimd(vn);
    V aneg = vp & (eq | complementSimd(sum));
    V aboveNp = (anp << static_cast<T>(1)) | carry.not_positive;
    V aboveNeg = (aneg << static_cast<T>(1)) | carry.negative;
    vp = (aboveNeg & vc) | (aboveNp & complementSimd(vc));
    vn = vc & complementSimd(aboveNp);
    constexpr T shift = static_cast<T>(std::numeric_limits<T>::digits - 1);
    return {anp >> shift, aneg >> shift};
}

template<class V>
constexpr Size boundedSectionSteps = V::width() == 1 ? 3 : V::width() == 2 ? 5 : V::width() >= 8 ? 1 : 2;

template<class V, Size Active, Size Steps>
ALPAKA_FN_INLINE void boundedColumns(std::array<BoundedColumn<V>, Active>& state,
                                     std::array<BoundedCarry<V>, Steps>& carry,
                                     std::array<const std::uint64_t*, Steps> const& rows, std::uint64_t pitch) {
    each_index<Active>([&](Size h) ALPAKA_LAMBDA_INLINE {
        for (Size i = 0; i < Steps; ++i) {
            V eq = loadSimd<V>(rows[i] + h * static_cast<Size>(pitch));
            carry[i] = advanceBlock(state[h].vp, state[h].vn, eq, carry[i]);
        }
    });
}

template<class V, Size Active>
void boundedSection(BoundedColumn<V>* output, const std::uint64_t* base, std::uint64_t height, std::uint64_t pitch,
                    std::uint64_t first, CpuText const& text, std::uint64_t begin, std::uint64_t count) {
    constexpr Size Steps = boundedSectionSteps<V>;
    using Block = std::uint64_t;
    std::array<BoundedColumn<V>, Active> state;
    std::copy_n(output, Active, state.begin());
    V const zero = V::fill(Block{0});
    std::uint64_t pos = 0;
    for (; pos + Steps <= count; pos += Steps) {
        std::array<BoundedCarry<V>, Steps> carry;
        for (Size i = 0; i < Steps; ++i) carry[i] = {zero, zero};
        std::array<const Block*, Steps> rows;
        for (Size i = 0; i < Steps; ++i) {
            Byte cls = static_cast<Byte>(text.data[begin + pos + i]);
            rows[i] = base + cls * height * pitch + first * pitch;
        }
        boundedColumns<V, Active, Steps>(state, carry, rows, pitch);
    }
    for (; pos < count; ++pos) {
        BoundedCarry<V> carry{zero, zero};
        std::uint64_t cls = static_cast<Byte>(text.data[begin + pos]);
        const Block* row = base + cls * height * pitch + first * pitch;
        each_index<Active>([&](Size h) ALPAKA_LAMBDA_INLINE {
            V eq = loadSimd<V>(row + h * static_cast<Size>(pitch));
            carry = advanceBlock(state[h].vp, state[h].vn, eq, carry);
        });
    }
    std::copy_n(state.begin(), Active, output);
}

template<class V, Size... I>
auto boundedSectionTableImpl(std::index_sequence<I...>) {
    using Fn = void (*)(BoundedColumn<V>*, const std::uint64_t*, std::uint64_t, std::uint64_t, std::uint64_t,
                        CpuText const&, std::uint64_t, std::uint64_t);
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
        BoundedColumn<V> stateFull[MAX_BOUNDED_HEIGHT];
        V const allOnes = V::fill(std::numeric_limits<Block>::max());
        V const zero = V::fill(Block{0});
        for (std::uint64_t h = 0; h < actualHeight; ++h) stateFull[h] = {allOnes, zero};

        using Savings = std::array<Size, L>;
        std::array<std::array<Block, L>, MAX_BOUNDED_HEIGHT> liveMasks{};
        std::array<std::array<int, L>, MAX_BOUNDED_HEIGHT> liveCounts{};
        for (std::uint64_t h = 0; h < actualHeight; ++h) {
            for (unsigned lane = 0; lane < L; ++lane) {
                Block live = lane < b.numPatterns ? liveMaskFor<Block>(slots[lane].len, h, 64) : Block{0};
                liveMasks[static_cast<Size>(h)][lane] = live;
                liveCounts[static_cast<Size>(h)][lane] = popcountBlock(live);
            }
        }
        auto includeSavings = [&](Savings& savings, std::uint64_t h) {
            for (unsigned lane = 0; lane < L; ++lane) {
                Block liveB = liveMasks[static_cast<Size>(h)][lane];
                if (liveB == 0) continue;
                Block pv = static_cast<Block>(stateFull[h].vp[lane] & liveB);
                Block nv = static_cast<Block>(stateFull[h].vn[lane] & liveB);
                int sum = popcountBlock(pv) - popcountBlock(nv);
                savings[lane] += static_cast<Size>(liveCounts[static_cast<Size>(h)][lane] - sum);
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
        constexpr std::uint64_t interval = L >= 8 ? 48 : 48;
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
                sections[active - 1](stateFull + first, base, tableHeight, pitch, first, text, j, count);
            }
            j += count;
        }
        for (; j < n; ++j) {
            BoundedCarry<V> carry{zero, zero};
            std::uint64_t cls = static_cast<Byte>(text.data[j]);
            const Block* row = base + cls * tableHeight * pitch;
            for (std::uint64_t h = 0; h < actualHeight; ++h) {
                V eq = loadSimd<V>(row + static_cast<Size>(h) * static_cast<Size>(pitch));
                carry = advanceBlock(stateFull[h].vp, stateFull[h].vn, eq, carry);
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
            Byte cls = static_cast<Byte>(text.data[j]);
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

template<class Block, unsigned R = 1>
void dispatchFlatImpl(CpuWork const* work, CpuBatch const& b, Block const* masks) {
    if constexpr (R < FLAT_MAX_PACKS) {
        if (b.packs == R) {
            flatScan<Block, R>(work, b, masks);
            return;
        }
        dispatchFlatImpl<Block, R + 1>(work, b, masks);
    } else {
        flatScan<Block, R>(work, b, masks);
    }
}

template<class Block>
void dispatchFlat(CpuWork const* work, CpuBatch const& b, Block const* masks) {
    dispatchFlatImpl<Block>(work, b, masks);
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

struct CpuShortcutEntry {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    std::uint64_t rank = 0;
    Byte kind = 0; // 1 = empty, 2 = uniform, 3 = alphabet-disjoint, 4 = subsequence/duplicate
};

struct CpuScratch {
    std::vector<WordInfo> words;
    std::vector<std::uint32_t> uniformCounts;
    std::array<int, 256> uniformIdx{};
    std::vector<PairWork> planned, nextPlanned;
    std::vector<OrientedWork> oriented, sorted;
    std::vector<std::uint32_t> textCounts, textOffsets, textCursor;
    std::array<std::vector<CpuPattern>, 4> buckets;
    std::array<std::vector<CpuPattern>, 4> assigned;
    std::vector<CpuPattern> flat64, tall64;
    std::vector<CpuText> texts;
    std::vector<Byte> encodedText;
    std::vector<std::uint64_t> textByteOffsets;
    std::vector<CpuSlot> slots;
    std::vector<CpuBatch> batches;
    AlignedVec<std::uint8_t> masks8;
    AlignedVec<std::uint16_t> masks16;
    AlignedVec<std::uint32_t> masks32;
    AlignedVec<std::uint64_t> masks64;
    std::array<std::uint64_t, 4> maskUsed{};
    std::vector<std::uint32_t> sameRank, sameSize, lenOrder;
    std::vector<char> cachedBytes;
    std::vector<std::uint64_t> cachedLengths;
    std::vector<CpuShortcutEntry> cachedShortcuts;
    std::size_t cachedWordCount = 0;
    unsigned cachedUniformCount = 0;
    bool cacheValid = false;
    bool reuseMasks = false;
    DenseMap dense;
};

template<class Block>
void zeroAndMark(AlignedVec<Block>& buffer, std::uint64_t& used, std::uint32_t classes, std::uint64_t height,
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
    AlignedVec<Block>& buffer = [&]() -> AlignedVec<Block>& {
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
        constexpr std::uint64_t alignElems = 64u / sizeof(Block);
        if (scratch.maskUsed[kind] % alignElems != 0)
            scratch.maskUsed[kind] += alignElems - (scratch.maskUsed[kind] % alignElems);
        std::uint64_t off = scratch.maskUsed[kind];
        std::uint64_t entries = std::uint64_t{classes} * pitch;
        if (scratch.reuseMasks && buffer.size() >= static_cast<Size>(off + entries)) {
            scratch.maskUsed[kind] += entries;
        } else {
            zeroAndMark<Block>(buffer, scratch.maskUsed[kind], classes, 1, pitch, pats, begin, end, scratch.words,
                               scratch.dense, bits);
        }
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

    Size const pairCount = pairs(count);
    if (pairCount == 0) return;

    // Validate against the cached unchanged-input preparation without scanning metadata twice.
    bool sameInput = scratch.cacheValid && scratch.cachedWordCount == count;
    if (sameInput) {
        std::uint64_t off = 0;
        for (Size i = 0; i < count; ++i) {
            std::string_view w{input[i]};
            std::uint64_t len = w.size();
            if (len != scratch.cachedLengths[i]
                || (len != 0 && std::memcmp(scratch.cachedBytes.data() + off, w.data(), static_cast<Size>(len)) != 0)) {
                sameInput = false;
                break;
            }
            off += len;
        }
    }

    auto uniformCountOf = [&] {
        unsigned c = 0;
        for (int v : scratch.uniformIdx)
            if (v >= 0) ++c;
        return static_cast<Size>(c);
    };

    if (sameInput) {
        for (Size i = 0; i < count; ++i) scratch.words[i].bytes = std::string_view{input[i]};
        for (auto const& e : scratch.cachedShortcuts) {
            std::uint64_t la = scratch.cachedLengths[e.a];
            std::uint64_t lb = scratch.cachedLengths[e.b];
            if (e.kind == 2) {
                WordInfo const& a = scratch.words[e.a];
                WordInfo const& b = scratch.words[e.b];
                WordInfo const& run = a.uniform ? a : b;
                WordInfo const& other = a.uniform ? b : a;
                std::uint64_t k = run.index == e.a ? la : lb;
                std::uint64_t l = other.index == e.a ? la : lb;
                int const ui = scratch.uniformIdx[run.uniformChar];
                std::uint64_t hits = 0;
                if (ui >= 0 && scratch.cachedUniformCount != 0) {
                    hits = std::min(k, static_cast<std::uint64_t>(
                        scratch.uniformCounts[other.index * Size{scratch.cachedUniformCount}
                                              + static_cast<Size>(ui)]));
                }
                output[e.rank] = static_cast<long>(std::max(k, l) - hits);
            } else if (e.kind == 4) {
                output[e.rank] = static_cast<long>(la > lb ? la - lb : lb - la);
            } else {
                output[e.rank] = static_cast<long>(std::max(la, lb));
            }
        }
        if (scratch.batches.empty()) return;
        CpuWork work{};
        work.texts = scratch.texts.data();
        work.slots = scratch.slots.data();
        work.batches = scratch.batches.data();
        work.batchCount = scratch.batches.size();
        work.masks8 = scratch.masks8.data();
        work.masks16 = scratch.masks16.data();
        work.masks32 = scratch.masks32.data();
        work.masks64 = scratch.masks64.data();
        work.output = output;
        auto const spec = onHost::FrameSpec{Vec{scratch.batches.size()}, Vec{Size{1}}, executor};
        queue.enqueue(spec, KernelBundle{CpuScan{}, &work});
        onHost::wait(queue);
        return;
    }

    scratch.cacheValid = false;
    for (auto& v : scratch.buckets) v.clear();
    scratch.flat64.clear();
    scratch.tall64.clear();
    scratch.texts.clear();
    scratch.slots.clear();
    scratch.batches.clear();
    scratch.maskUsed.fill(0);

    prepareHost(input, count, scratch.words, scratch.uniformCounts, scratch.uniformIdx, scratch.dense);
    Size const uniformCount = uniformCountOf();
    scratch.reuseMasks = false;
    scratch.cachedShortcuts.clear();
    {
        std::uint64_t totalBytes = 0;
        scratch.textByteOffsets.resize(count + 1);
        for (Size i = 0; i < count; ++i) {
            scratch.textByteOffsets[i] = totalBytes;
            totalBytes += scratch.words[i].bytes.size();
        }
        scratch.textByteOffsets[count] = totalBytes;
        scratch.encodedText.resize(static_cast<Size>(totalBytes));
        for (Size i = 0; i < count; ++i) {
            auto bytes = scratch.words[i].bytes;
            std::uint64_t off = scratch.textByteOffsets[i];
            for (Size k = 0; k < bytes.size(); ++k)
                scratch.encodedText[static_cast<Size>(off + k)] = scratch.dense.id[static_cast<Byte>(bytes[k])];
        }
        scratch.texts.resize(count);
        for (Size i = 0; i < count; ++i) {
            std::uint64_t off = scratch.textByteOffsets[i];
            scratch.texts[i] = {reinterpret_cast<const char*>(scratch.encodedText.data() + off),
                                scratch.words[i].bytes.size()};
        }
    }

    // Equal-length ranks for balanced orientation.
    scratch.lenOrder.resize(count);
    for (Size i = 0; i < count; ++i) scratch.lenOrder[i] = static_cast<std::uint32_t>(i);
    std::sort(scratch.lenOrder.begin(), scratch.lenOrder.end(), [&](std::uint32_t a, std::uint32_t b) {
        Size la = scratch.words[a].bytes.size();
        Size lb = scratch.words[b].bytes.size();
        if (la != lb) return la < lb;
        return a < b;
    });
    scratch.sameRank.resize(count);
    scratch.sameSize.resize(count);
    for (Size begin = 0; begin < count;) {
        Size end = begin + 1;
        Size len = scratch.words[scratch.lenOrder[begin]].bytes.size();
        while (end < count && scratch.words[scratch.lenOrder[end]].bytes.size() == len) ++end;
        std::uint32_t groupSize = static_cast<std::uint32_t>(end - begin);
        for (Size k = begin; k < end; ++k) {
            std::uint32_t w = scratch.lenOrder[k];
            scratch.sameRank[w] = static_cast<std::uint32_t>(k - begin);
            scratch.sameSize[w] = groupSize;
        }
        begin = end;
    }

    // Exact O(1) shortcuts.
    scratch.planned.clear();
    for (Size i = 0; i < count; ++i) {
        for (Size j = i + 1; j < count; ++j) {
            std::uint64_t rank = triangle<std::uint64_t>(static_cast<std::uint64_t>(count), i, j);
            long value = 0;
            unsigned shortcutKind = 0;
            if (hostO1Shortcut(scratch.words[i], scratch.words[j], scratch.uniformCounts,
                               static_cast<unsigned>(uniformCount), scratch.uniformIdx, value, &shortcutKind)) {
                output[rank] = value;
                scratch.cachedShortcuts.push_back(
                    {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), rank, Byte(shortcutKind)});
            } else {
                Size la = scratch.words[i].bytes.size();
                Size lb = scratch.words[j].bytes.size();
                Size sh = std::min(la, lb);
                Size lo = std::max(la, lb);
                double score = static_cast<double>(sh) * static_cast<double>((lo + 63) / 64);
                scratch.planned.push_back(
                    {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), rank, score});
            }
        }
    }

    // Bounded subsequence/duplicate certificate pass, sorted by estimated DP saving.
    std::sort(scratch.planned.begin(), scratch.planned.end(),
              [](PairWork const& x, PairWork const& y) { return x.score > y.score; });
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
                    scratch.cachedShortcuts.push_back({p.a, p.b, p.rank, Byte{4}});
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
                std::uint64_t avail = static_cast<std::uint64_t>(end - cur);
                std::uint64_t limit = std::min<std::uint64_t>(avail, budget);
                const char* found = static_cast<const char*>(
                    std::memchr(cur, static_cast<unsigned char>(s[i]), static_cast<Size>(limit)));
                if (found == nullptr) {
                    if (limit == avail)
                        budget -= limit;
                    else
                        budget = 0;
                    certified = false;
                    break;
                }
                budget -= static_cast<std::uint64_t>(found - cur) + 1;
                cur = found + 1;
            }
            if (certified) {
                output[p.rank] = static_cast<long>(lo.bytes.size() - shLen);
                scratch.cachedShortcuts.push_back({p.a, p.b, p.rank, Byte{4}});
                continue;
            }
        }
        scratch.nextPlanned.push_back(p);
    }
    scratch.planned.swap(scratch.nextPlanned);

    // Orientation heuristic and grouping by text word.
    scratch.oriented.clear();
    for (PairWork const& p : scratch.planned) {
        Size la = scratch.words[p.a].bytes.size();
        Size lb = scratch.words[p.b].bytes.size();
        std::uint32_t textWord, patWord;
        if (la == lb) {
            std::uint32_t ra = scratch.sameRank[p.a];
            std::uint32_t rb = scratch.sameRank[p.b];
            std::uint32_t groupSize = scratch.sameSize[p.a];
            std::uint32_t diff = rb - ra; // p.a < p.b, ranks follow index order within equal lengths
            std::uint32_t half = (groupSize - 1u) / 2u;
            if (diff <= half) {
                textWord = p.a;
                patWord = p.b;
            } else {
                textWord = p.b;
                patWord = p.a;
            }
        } else {
            std::uint32_t shorterWord, longerWord;
            Size sLen;
            if (la < lb) {
                shorterWord = p.a;
                longerWord = p.b;
                sLen = la;
            } else {
                shorterWord = p.b;
                longerWord = p.a;
                sLen = lb;
            }
            if (sLen <= 64) {
                textWord = longerWord;
                patWord = shorterWord;
            } else {
                textWord = shorterWord;
                patWord = longerWord;
            }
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
        for (auto& v : scratch.assigned) v.clear();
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
        {
            static constexpr unsigned laneCounts[4] = {lanesOf<std::uint8_t>, lanesOf<std::uint16_t>,
                                                       lanesOf<std::uint32_t>, lanesOf<std::uint64_t>};
            Size counts[4] = {scratch.buckets[0].size(), scratch.buckets[1].size(), scratch.buckets[2].size(),
                              scratch.flat64.size()};
            unsigned bestTarget[3] = {0, 1, 2};
            double bestCost = std::numeric_limits<double>::max();
            for (unsigned t0 = 0; t0 < 4; ++t0) {
                for (unsigned t1 = 1; t1 < 4; ++t1) {
                    for (unsigned t2 = 2; t2 < 4; ++t2) {
                        Size assignedCount[4] = {0, 0, 0, 0};
                        assignedCount[t0] += counts[0];
                        assignedCount[t1] += counts[1];
                        assignedCount[t2] += counts[2];
                        assignedCount[3] += counts[3];
                        double cost = 0.0;
                        for (unsigned w = 0; w < 4; ++w) {
                            if (assignedCount[w] == 0) continue;
                            Size const L = laneCounts[w];
                            Size packs = (assignedCount[w] + L - 1) / L;
                            Size batches = (packs + FLAT_MAX_PACKS - 1) / FLAT_MAX_PACKS;
                            cost += static_cast<double>(packs) + 0.25 * static_cast<double>(batches);
                        }
                        if (cost < bestCost) {
                            bestCost = cost;
                            bestTarget[0] = t0;
                            bestTarget[1] = t1;
                            bestTarget[2] = t2;
                        }
                    }
                }
            }
            for (unsigned k = 0; k < 3; ++k)
                for (auto const& p : scratch.buckets[k]) scratch.assigned[bestTarget[k]].push_back(p);
            for (auto const& p : scratch.flat64) scratch.assigned[3].push_back(p);
        }
        appendFlatBatches<std::uint8_t>(scratch, 0, scratch.assigned[0], static_cast<std::uint32_t>(t), classes);
        appendFlatBatches<std::uint16_t>(scratch, 1, scratch.assigned[1], static_cast<std::uint32_t>(t), classes);
        appendFlatBatches<std::uint32_t>(scratch, 2, scratch.assigned[2], static_cast<std::uint32_t>(t), classes);
        appendFlatBatches<std::uint64_t>(scratch, 3, scratch.assigned[3], static_cast<std::uint32_t>(t), classes);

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
                constexpr std::uint64_t alignElems = 64u / sizeof(std::uint64_t);
                if (scratch.maskUsed[3] % alignElems != 0)
                    scratch.maskUsed[3] += alignElems - (scratch.maskUsed[3] % alignElems);
                std::uint64_t off = scratch.maskUsed[3];
                std::uint64_t entries = std::uint64_t{classes} * height * L;
                if (scratch.reuseMasks && scratch.masks64.size() >= static_cast<Size>(off + entries)) {
                    scratch.maskUsed[3] += entries;
                } else {
                    zeroAndMark<std::uint64_t>(scratch.masks64, scratch.maskUsed[3], classes, height, L,
                                               scratch.tall64, tb, te, scratch.words, scratch.dense, 64);
                }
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

    {
        scratch.cachedWordCount = count;
        scratch.cachedLengths.resize(count);
        std::uint64_t totalBytes = 0;
        for (Size i = 0; i < count; ++i) {
            scratch.cachedLengths[i] = scratch.words[i].bytes.size();
            totalBytes += scratch.cachedLengths[i];
        }
        scratch.cachedBytes.resize(static_cast<Size>(totalBytes));
        std::uint64_t off = 0;
        for (Size i = 0; i < count; ++i) {
            std::uint64_t len = scratch.cachedLengths[i];
            if (len != 0)
                std::memcpy(scratch.cachedBytes.data() + off, scratch.words[i].bytes.data(), static_cast<Size>(len));
            off += len;
        }
        scratch.cachedUniformCount = static_cast<unsigned>(uniformCount);
        scratch.cacheValid = true;
    }
    if (scratch.batches.empty()) return;
    CpuWork work{};
    work.texts = scratch.texts.data();
    work.slots = scratch.slots.data();
    work.batches = scratch.batches.data();
    work.batchCount = scratch.batches.size();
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
