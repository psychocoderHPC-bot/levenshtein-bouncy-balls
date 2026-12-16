# Build and compare experiments

Run these commands from the repository root after [fetching the sources](../docs/reproduce.md#fetch-the-sources).
The default target stays [the standalone program](../levenshtein.cpp). Use the same names
for a single checker (`LEV_EXPERIMENT`) or a list of competitors (`LEV_COMPARE`).

| Name | Implementation | Where it runs |
| --- | --- | --- |
| [`final`](../levenshtein.cpp) | Standalone entry, CPU packs or GPU warps | CPU, GPU |
| [`patterns`](forms/patterns_across_lanes.cpp) | Original patterns across lanes | CPU |
| [`blocks`](forms/blocks_across_lanes.cpp) | Original blocks across lanes | CPU, GPU |
| [`multicore`](multicore.cpp) | Route B: independent pair tiles | CPU |
| [`route-a1`](route_a1.cpp) | CPU scan adapted to teams | CPU |
| [`route-a2`](route_a2.cpp) | GPU wavefront adapted to CPU SIMD | CPU, GPU |
| [`route-c`](route_c.cpp) | [Numeric Wagner–Fischer tiles](../docs/forms.md#route-c-numeric-tiles) | CPU, CUDA |
| [`runtime-myers`](runtime/levenshtein.cpp) | Myers by [@psychocoderHPC] | CPU, GPU |
| [`runtime-tiled`](runtime/levenshtein_tiled.cpp) | Tiled Wagner–Fischer by [@psychocoderHPC] | CPU, GPU |
| [`runtime-myers-packed`](runtime/levenshtein_myers_packed.cpp) | MyersPacked SIMD CPU and GPU wavefront | CPU, GPU |
| [`runtime-myers-packed-split`](runtime/levenshtein_myers_packed_split.cpp) | MyersPackedSplit split-combine, batched patterns, guard-bit SAT CPU and GPU wavefront | CPU, GPU |
| [`bddicken-rules`](bddicken-rules/two_rows.cpp) | Two-row Wagner–Fischer | Serial CPU |

**For the closest comparison with bddicken/languages**, use
[`experiments/bddicken-rules/race.sh`](bddicken-rules/race.sh). It uses the
[original runner and timing rules](../docs/bddicken-rules.md). Putting the same code in
`LEV_COMPARE` instead measures it under this repository’s list-call rules.

## One implementation or a comparison

```bash
words=third_party/languages/levenshtein/levenshtein-words.txt
export CC=clang-22 CXX=clang++-22
cmake -S . -B build/a2 -DCMAKE_BUILD_TYPE=Release -DLEV_BACKEND=serial -DLEV_EXPERIMENT=route-a2
cmake --build build/a2
build/a2/check "$words"

cmake -S . -B build/team -DCMAKE_BUILD_TYPE=Release -DLEV_BACKEND=omp \
    -DLEV_COMPARE='final;multicore;route-a1;route-a2;route-c;runtime-myers;runtime-tiled'
cmake --build build/team -j
OMP_NUM_THREADS=4 OMP_DYNAMIC=false taskset -c 0-3 build/team/bin/compare "$words"

# Adapt 121 to your CUDA device. Use the same flags for a single checker.
CC=gcc-15 CXX=g++-15 cmake -S . -B build/device -DCMAKE_BUILD_TYPE=Release -DLEV_BACKEND=cuda \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER=g++-15 \
    -DCMAKE_CUDA_ARCHITECTURES=121 -DLEV_COMPARE='final;blocks;route-a2;route-c;runtime-myers;runtime-tiled'
cmake --build build/device -j
build/device/bin/compare "$words"
```

Use a separate build directory per configuration. `LEV_BACKEND` selects `serial` or `omp`
on the host, or `cuda`, `hip` or `oneapi` on a device with the corresponding toolchain.
Without it, the standalone build accepts the low-level alpaka switches as before.

Without a word list, the [comparison driver](../bench/compare.cpp) checks the boundaries
of every entry. With a list it also checks each timed call against the C reference and
writes three medians per input as TSV. The first entry runs twice as a noise control.
Add single-file entries to [the catalog](entries.cmake); the driver needs no per-entry edits.

## Runtime selection

`-DLEV_EXPERIMENT=runtime` builds the [dispatcher](runtime/dispatcher.cpp) by [@psychocoderHPC] and all
applicable plugins beside `check`. Use `-DLEV_ALGORITHMS='Myers;WagnerFischerTiled;MyersPacked;MyersPackedSplit'`
to narrow the set. For a mixed CPU/CUDA build, use a fresh `build/runtime` directory, replace `-DLEV_BACKEND=cuda` with
`-Dalpaka_DEP_CUDA=ON -Dalpaka_DEP_OMP=OFF` and replace `-DLEV_COMPARE=...` with
`-DLEV_EXPERIMENT=runtime`. Then use:

```bash
build/runtime/check --list-algorithms
build/runtime/check --algorithm WagnerFischerTiled --list
build/runtime/check --algorithm WagnerFischerTiled --backend cuda:nvidiaGpu:gpuCuda "$words"
```

`LEV_ALGORITHM` and `LEV_ALPAKA_BACKEND` are the environment alternatives. The comparison
driver selects each runtime entry before starting the timer.

[@psychocoderHPC]: https://github.com/psychocoderHPC
