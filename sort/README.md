# dsp_sort: sorting, selection and searching

Sorting, top-k, selection and search primitives for Arm CPUs (NEON,
Cortex-A55 and Cortex-A78 class), with a portable C path that builds and
gives identical results everywhere. Part of cpu-dsp; C11, plain C API
(`include/dsp/sort.h`), CMake target `cpudsp::sort` (`libdsp_sort`).

Written for a 5G/LTE receiver: polar SCL list selection, PRACH and
correlation peak search, scheduler ranking, medians and percentiles for
noise estimation, top-k beams; and for general use.

| Area | Functions | Algorithm |
|---|---|---|
| sort | i8, u8, i16, u16, i32, u32, f32, i64, u64, f64; asc/desc; float total order | in-register NEON networks (<= 64 keys), in-place NEON quicksort, LSD radix (size thresholds per core type), counting sort (8-bit) |
| pairs, argsort | 32/64-bit keys with 32/64-bit values; stable | (key, position) packed into int64 + 64-bit sort; LSD radix with payload |
| top-k | i16, i32, u32, f32 with indices; streaming top-k over blocks | 32-key block filter (one min/max reduction), candidate masks, sorted insertion |
| select | nth_element, partial sort, median, quantile | quickselect with the vector partition |
| SCL | L-best of 2L (L <= 32) with keep mask and order | column-sort + column-merge network, bitonic split, one max reduction |
| search | argmax/argmin (first), max/min, peaks with min distance (cyclic option), lower/upper bound, batched, static B-tree, counts, crossings, histograms | block reductions, vector compares, interleaved branchless searches, 16-key B-tree nodes |
| merge | merge of sorted runs, unique | two-ended NEON bitonic merge |

Integration: [docs/api.md](docs/api.md). Design and measurement method:
[docs/design.md](docs/design.md). Results: [docs/results.md](docs/results.md).
Example: [examples/modem_select.c](examples/modem_select.c).

## Build and test

```
cmake -S sort -B build-sort && cmake --build build-sort && ctest --test-dir build-sort
cmake -S sort -B build-a64 -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/aarch64-linux-gnu.cmake   # from the repo root
qemu-aarch64 -L /usr/aarch64-linux-gnu build-a64/test_sort quick        # all variants
qemu-aarch64 -L /usr/aarch64-linux-gnu build-a64/test_sort quick a55    # one variant
```

`-DDSP_SORT_SCALAR=ON` builds only the portable kernels. Inside cpu-dsp
the root build includes `sort/` (`-DCPUDSP_NO_SORT=ON` to skip it).

`test_sort` checks every kernel variant available on the target against
reference implementations: all permutations up to 8 keys, all 0-1 inputs
up to 20 keys (14 in quick mode), random, small-range, sorted, reversed,
organ-pipe, constant and few-distinct inputs, special floats (NaNs of
both signs, +-0, +-inf), sizes 0..140 and up to 300000, stability of
pairs and argsorts, top-k/stream/L-best tie order, nth/partial/median/
quantile, merges (including overlapping and nested ranges), searches,
the B-tree, peaks against a brute-force reference (cyclic and not),
crossings and histograms.

## Performance

Cycle estimates from instruction traces (qemu) fed to llvm-mca:
`-mcpu=cortex-a55`, and `-mcpu=neoverse-n1` for an A78-class core (LLVM
21's `cortex-a78` uses the Cortex-A57 model; those numbers are in the raw
data too), plus a branch-misprediction estimate; data in L1 (caches are
not modelled). Each library column is the variant the library selects on
that core. Full tables and the method: [docs/results.md](docs/results.md).

Highlights (cycles per call incl. misprediction estimate; A55 = llvm-mca
cortex-a55 model, N1 = neoverse-n1 model for an A78-class core):

| Operation | n | dsp A55 | best baseline A55 | dsp N1 | best baseline N1 |
|---|---|---|---|---|---|
| sort int32 | 64 | 562 | 592 (vqsort) | 228 | 259 (vqsort) |
| sort int32 | 4096 | 223k | 213k (vqsort) | 62k | 84k (vqsort) |
| sort int32 | 1M | 88.4M | 89.0M (vqsort) | 19.7M | 32.6M (vqsort) |
| top-16 with indices | 64K | 104k | 584k (vqsort partial, no indices) | 31k | 207k |
| nth_element | 4096 | 44k | 48k (vqselect) | 17k | 19k |
| argmax int32 | 64K | 65k | 722k (std::max_element) | 9.9k | 394k |
| stable argsort int32 | 4096 | 475k | 1.16M (std::stable_sort) | 99k | 460k |
| SCL L-best, L = 32 | 64 | 654 | 10510 (cpu-fec select_keep) | | |

std::sort is 3-5x slower than the vector sorts on both cores (its
branch mispredictions dominate). VQSort is 5-15% ahead on the A55 between
256 and 4096 keys; the out-of-order core's radix path is ahead from 1K
keys. cpu-fec's hand-specialised 16-metric keep8 remains faster for
L = 8 (150 vs 226 cycles); for L = 16 and 32 the library is 11-16x faster.
