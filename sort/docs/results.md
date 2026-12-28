# dsp_sort results

Cycles per call, estimated from qemu instruction traces with llvm-mca plus
a gshare misprediction estimate (A55: 8, A78/N1: 11 cycles per miss);
data in L1, caches not modelled. Random keys unless stated. Library columns
use the variant selected on that core (A55 variant on the A55, A78
variant on the A78-class core). Method: [design.md](design.md).

- **Cortex-A55**: llvm-mca `-mcpu=cortex-a55`, and, where measured,
  `a55sched.HwMachine` (issue rules measured on A55 silicon,
  `tools/hw_a55.py`).
- **A78-class**: llvm-mca `-mcpu=neoverse-n1`; LLVM 21's `cortex-a78`
  uses the Cortex-A57 model (raw numbers in the JSON output of
  `tools/run_bench.py`).
- Baselines: glibc 2.43 `qsort`, libstdc++ 15 `std::sort`,
  `std::stable_sort`, `std::nth_element`, `std::partial_sort`,
  `std::max_element`, `std::lower_bound`, and Google Highway VQSort
  (`VQSortStatic`, `VQSelectStatic`, `VQPartialSortStatic`; static NEON
  target, commit fd647c2), all built with GCC 15.2 `-O3 -mcpu=cortex-a55`
  (`bench/bench_cxx.cpp`). VQPartialSort returns no indices; our top-k
  and the std::partial_sort baseline do.

## Sorting

The sorting tables come from the first matrix run, before the A55
HwMachine estimate existed (llvm-mca A55 only) and before the radix sort
flipped the sign digit itself. That change affects the A78 variant from
1024 keys: int32 n = 1024: 23k -> 18.1k, n = 4096: 80k -> 61.7k
(N1 model, re-measured). HwMachine spot checks: 64 int32 keys, A55
variant 555 cycles (llvm-mca 558), vqsort 593 (598).


sort int32, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | vqsort | std::sort | qsort |
|---|---|---|---|---|
| 16 | 192 | 173 | 1124 | 2872 |
| 64 | 562 | 592 | 6474 | 15k |
| 256 | 9005 | 7958 | 33k | 75k |
| 1024 | 46k | 41k | 158k | 361k |
| 4096 | 223k | 213k | 753k | 1.67M |
| 65536 | 4.50M | 4.44M | 15.16M | 34.76M |
| 1048576 | 88.36M | 88.99M | 301.93M | - |

sort int32, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | vqsort | std::sort | qsort |
|---|---|---|---|---|
| 16 | 43 | 51 | 532 | 873 |
| 64 | 228 | 259 | 3523 | 4856 |
| 256 | 4073 | 3287 | 18k | 25k |
| 1024 | 23k | 17k | 84k | 121k |
| 4096 | 80k | 84k | 392k | 561k |
| 65536 | 1.24M | 1.66M | 7.52M | 11.93M |
| 1048576 | 19.75M | 32.56M | 147.40M | - |

sort float32, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | vqsort | std::sort |
|---|---|---|---|
| 64 | 1013 | 1012 | 6731 |
| 4096 | 248k | 242k | 767k |
| 65536 | 4.87M | 5.17M | 15.14M |

sort float32, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | vqsort | std::sort |
|---|---|---|---|
| 64 | 642 | 338 | 3751 |
| 4096 | 90k | 86k | 406k |
| 65536 | 1.44M | 1.74M | 7.49M |

sort int64, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | vqsort | std::sort |
|---|---|---|---|
| 64 | 4719 | 4329 | 6612 |
| 4096 | 573k | 521k | 741k |
| 65536 | 11.48M | 10.69M | 15.32M |

sort int64, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | vqsort | std::sort |
|---|---|---|---|
| 64 | 1682 | 1623 | 3466 |
| 4096 | 163k | 189k | 387k |
| 65536 | 2.50M | 3.74M | 7.76M |

sort int16, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp |
|---|---|
| 64 | 851 |
| 1024 | 64k |
| 65536 | 3.66M |

sort int16, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp |
|---|---|
| 64 | 289 |
| 1024 | 12k |
| 65536 | 652k |

merge, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | scalar |
|---|---|---|
| 2048 | 49k | - |

merge, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | scalar |
|---|---|---|
| 2048 | 12k | - |

## Selection and search (llvm-mca and HwMachine)

Top-16 by value, largest first, with indices; nth_element at n/2;
argmax; lower_bound over n sorted keys, per query (1000 random queries).


argsort int32 (stable), Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | std::stable_sort |
|---|---|---|
| 256 | 32k | 55k |
| 4096 | 475k | 1.16M |
| 65536 | 7.48M | 22.97M |

argsort int32 (stable), Cortex-A55, issue rules measured on silicon (HwMachine): cycles per call incl. mispredict estimate

| n | dsp | std::stable_sort |
|---|---|---|
| 256 | 36k | 54k |
| 4096 | 514k | 1.16M |
| 65536 | 8.13M | 23.08M |

argsort int32 (stable), A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | std::stable_sort |
|---|---|---|
| 256 | 11k | 24k |
| 4096 | 99k | 460k |
| 65536 | 1.49M | 8.57M |

top-16 int32 with indices, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | std::partial_sort | vqsort partial |
|---|---|---|---|
| 256 | 7792 | 16k | 3525 |
| 4096 | 22k | 125k | 37k |
| 65536 | 104k | 1.78M | 514k |
| 1048576 | 1.31M | 28.28M | 9.94M |

top-16 int32 with indices, Cortex-A55, issue rules measured on silicon (HwMachine): cycles per call incl. mispredict estimate

| n | dsp | std::partial_sort | vqsort partial |
|---|---|---|---|
| 256 | 8135 | 19k | 4024 |
| 4096 | 23k | 136k | 46k |
| 65536 | 121k | 1.86M | 673k |
| 1048576 | 1.57M | 29.31M | 13.05M |

top-16 int32 with indices, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | std::partial_sort | vqsort partial |
|---|---|---|---|
| 256 | 2504 | 6049 | 1437 |
| 4096 | 7288 | 35k | 14k |
| 65536 | 31k | 434k | 185k |
| 1048576 | 371k | 6.85M | 3.52M |

nth_element (median) int32, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | std::nth_element | vqselect |
|---|---|---|---|
| 256 | 4166 | 11k | 3526 |
| 4096 | 44k | 143k | 46k |
| 65536 | 588k | 1.92M | 579k |

nth_element (median) int32, Cortex-A55, issue rules measured on silicon (HwMachine): cycles per call incl. mispredict estimate

| n | dsp | std::nth_element | vqselect |
|---|---|---|---|
| 256 | 4318 | 10k | 4108 |
| 4096 | 45k | 131k | 59k |
| 65536 | 597k | 1.76M | 757k |

nth_element (median) int32, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | std::nth_element | vqselect |
|---|---|---|---|
| 256 | 1896 | 6204 | 1447 |
| 4096 | 17k | 76k | 18k |
| 65536 | 208k | 1.04M | 208k |

argmax int32, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp | std::max_element |
|---|---|---|
| 4096 | 4661 | 46k |
| 65536 | 65k | 722k |

argmax int32, Cortex-A55, issue rules measured on silicon (HwMachine): cycles per call incl. mispredict estimate

| n | dsp | std::max_element |
|---|---|---|
| 4096 | 5361 | 54k |
| 65536 | 77k | 852k |

argmax int32, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp | std::max_element |
|---|---|---|
| 4096 | 1071 | 25k |
| 65536 | 10k | 394k |

lower_bound int32, 1000 queries, Cortex-A55, llvm-mca model: cycles per call incl. mispredict estimate

| n | dsp single | dsp batch | dsp B-tree | std::lower_bound |
|---|---|---|---|---|
| 4096 | 239 | 73 | 87 | 259 |
| 1048576 | 391 | 114 | 127 | - |

lower_bound int32, 1000 queries, Cortex-A55, issue rules measured on silicon (HwMachine): cycles per call incl. mispredict estimate

| n | dsp single | dsp batch | dsp B-tree | std::lower_bound |
|---|---|---|---|---|
| 4096 | 251 | 74 | 112 | 260 |
| 1048576 | 411 | 116 | 164 | - |

lower_bound int32, 1000 queries, A78-class (Neoverse N1 model): cycles per call incl. mispredict estimate

| n | dsp single | dsp batch | dsp B-tree | std::lower_bound |
|---|---|---|---|---|
| 4096 | 92 | 16 | 19 | 119 |
| 1048576 | 140 | 26 | 32 | - |

## SCL L-best of 2L

keep mask only, metrics in [0, 2^25), cycles per call (A55, llvm-mca;
HwMachine for n = 16). cpu-fec's `select_keep` (src/polar_dec.c) uses its
hand-specialised 16-metric network (keep8) for L = 4 and 8, pairwise ranks
for L = 2 and insertion into the L best otherwise.

| n = 2L | dsp_sort_lbest_i32 | cpu-fec select_keep |
|---|---|---|
| 4 | 166 | 131 |
| 8 | 211 | 202 |
| 16 | 226 (HwMachine 215) | 196; keep8 alone 150 (HwMachine 133) |
| 32 | 355 | 4050 |
| 64 | 654 | 10510 |
