# Integrating dsp_sort

dsp_sort is a C11 library with a plain C API (`dsp/sort.h`). On AArch64
the NEON kernels are picked at run time per core type; elsewhere (x86, or
`-DDSP_SORT_SCALAR=ON`) a portable scalar implementation runs. Every
implementation returns identical results, so code can be developed on x86
and deployed on Arm unchanged.

## Library, CMake package, pkg-config

The library is `libdsp_sort.a` (or `.so` with `-DBUILD_SHARED_LIBS=ON`).
The static archive exports only `dsp_sort_*` and `dsp_search_*`: internal
symbols are built with hidden visibility and made local after the build
(`DSP_SORT_LOCALIZE`, needs `objcopy`).

```cmake
find_package(cpudsp_sort REQUIRED)
target_link_libraries(my_phy PRIVATE cpudsp::sort)
```

```
cc app.c $(pkg-config --cflags --libs dsp_sort)
```

As part of cpu-dsp the root CMakeLists.txt adds `sort/`
(`-DCPUDSP_NO_SORT=ON` leaves it out); standalone:
`cmake -S sort -B build-sort`. `examples/modem_select.c` uses the
installed package (`examples/CMakeLists.txt`).

| Option | Default | Effect |
|---|---|---|
| `DSP_SORT_SCALAR` | OFF | build only the portable scalar kernels (reference, testing) |
| `DSP_SORT_LOCALIZE` | ON | static library: make internal symbols local |
| `BUILD_SHARED_LIBS` | OFF | shared library with hidden visibility |

AArch64 builds use `-mcpu=cortex-a55` (Armv8.2-A); the out-of-order variant
is the same ISA with `-mtune=cortex-a78`, so a thread may migrate between
core types at any time.

## Conventions

- `flags`: `DSP_SORT_ASC` (0) or `DSP_SORT_DESC`.
- Floats sort by a total order: `-NaN < -inf < ... < -0 < +0 < ... < +inf <
  +NaN`, NaNs by sign and then payload. Equal keys are then bitwise equal,
  so key-only sorts need no stability. The searches (`argmax`,
  `lower_bound`, `count_*`, `peaks`) compare floats as IEEE numbers
  instead: NaNs never win and `-0 == +0` (documented per function).
- Pair sorts and argsorts are stable, also with `DSP_SORT_DESC`.
- Selection ties go to the lower index: top-k ranks by (key, index),
  argmax returns the first maximum, the L-best keeps the lower index.
- `tmp`: scratch or NULL. `dsp_sort_tmp_bytes(n, key_bytes, val_bytes)`
  bytes (16-byte aligned) always suffice. With NULL a function allocates
  when it needs to and falls back to an in-place algorithm if that fails;
  pass a buffer to keep `malloc` out of a real-time path.
- Index outputs are `uint32_t`; the streaming top-k counts in `uint64_t`.
- All functions are thread-safe and reentrant (the run-time CPU table is
  built once, atomically).

## Functions

| Group | Functions |
|---|---|
| sort keys | `dsp_sort_{i8,u8,i16,u16,i32,u32,f32,i64,u64,f64}(a, n, flags, tmp)` |
| sort pairs (stable) | `dsp_sort_pairs_{i32,u32,f32,i64,u64,f64}_{u32,u64}(key, val, n, flags, tmp)` |
| argsort (stable) | `dsp_sort_argsort_{i16,i32,u32,f32,i64,f64}(key, idx, n, flags, tmp)` |
| top-k | `dsp_sort_topk_{i16,i32,u32,f32}(x, n, k, flags, val, idx)` |
| streaming top-k | `dsp_sort_stream_{bytes,init,reset,push_i16,push_i32,push_f32,get_i32,get_f32}` |
| nth / partial | `dsp_sort_nth_{i32,f32,i64}`, `dsp_sort_partial_{i32,f32}` |
| median / quantile | `dsp_sort_median_{i16,i32,f32}`, `dsp_sort_quantile_f32` |
| SCL | `dsp_sort_lbest_i32(metric, n, L, keep, order)` |
| merge / unique | `dsp_sort_merge_{i32,u32,f32,i64}`, `dsp_sort_unique_{i16,i32,u32,f32,i64}` |
| extremes | `dsp_search_{argmax,argmin}_{i16,i32,f32}`, `dsp_search_{max,min}_{i16,i32,f32}` |
| peaks | `dsp_search_peaks_{i32,f32}(x, n, thr, min_dist, flags, idx, max_peaks)` |
| binary search | `dsp_search_{lower,upper}_bound_{i16,i32,u32,f32,i64}`, `dsp_search_lower_bound_batch_{i32,f32}` |
| B-tree index | `dsp_search_btree_{bytes,build,lower_bound,lower_bound_batch}` |
| counts | `dsp_search_count_{gt,lt}_{i16,i32,f32}`, `dsp_search_crossings_{i32,f32}`, `dsp_search_hist_{u8,i16}` |
| variant | `dsp_sort_set_variant`, `dsp_sort_variant` |

## Modem recipes

- **Polar SCL list step**: `dsp_sort_lbest_i32(cand, 2 * L, L, keep, NULL)`
  with the 2L child metrics; ties go to the lower candidate index, as in
  cpu-fec's decoder. Metrics in [0, 2^25) take the fastest path; others
  are handled exactly, a little slower.
- **PRACH / correlation peaks**: `dsp_search_peaks_f32(power, n, thr,
  min_dist, DSP_SEARCH_CIRCULAR, idx, max)` on a cyclic correlation; the
  threshold typically comes from `dsp_sort_median_f32` or
  `dsp_sort_quantile_f32` of the same buffer.
- **Long correlations**: a `dsp_sort_stream` fed block by block keeps the
  k best with 64-bit global indices; after the first k the scan skips
  blocks with one vector compare per 32 samples.
- **Scheduler ranking**: `dsp_sort_argsort_i32(metric, order, n,
  DSP_SORT_DESC, tmp)` gives a stable best-first order.
- **Top-k beams**: `dsp_sort_topk_f32(power, n, k, DSP_SORT_DESC, val, idx)`.

## Kernel selection

On AArch64 the library holds two NEON variants of every kernel: one
scheduled for in-order cores (Cortex-A55 class: A53, A55, A510, A520) and
one for out-of-order cores (A76/A78/X1/Neoverse). The MIDR of every CPU is
read once from sysfs. If all CPUs are of one class, that variant is used
with no per-call cost. On a big.LITTLE system each call looks up the
current CPU with `sched_getcpu()` (read from glibc's rseq area, a few
instructions) in a per-CPU table. A thread migrated during a call finishes
it with the variant it started with; both variants are correct on every
core, so migration only costs speed. `DSP_SORT_VARIANT=a55|a78|scalar` or
`dsp_sort_set_variant()` forces a variant (tests use this). Unknown CPUs
get the in-order variant, which is safe everywhere.
