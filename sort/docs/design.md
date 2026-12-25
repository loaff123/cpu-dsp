# dsp_sort design

## Structure

```
include/dsp/sort.h      public API (dsp_sort_*, dsp_search_*)
src/kern.c              kernels, compiled once per variant (KVAR = 0 scalar,
                        1 A55 / in-order, 2 A78 / out-of-order)
  k_sort32.h            int32 networks, partition, quicksort, nth_element
  k_sort64.h            int64 networks (scalar), partition (NEON), quicksort
  k_select.h            merge, SCL L-best, top-k filters
  k_search.h            argmax/argmin, counts, binary search, B-tree, peaks
src/dispatch.c          run-time variant selection
src/radix.c             LSD radix sorts (shared scalar code)
src/sort_api.c          key transforms, size-based algorithm choice, pairs
src/select_api.c        top-k, nth, medians, streaming top-k
src/search_api.c        searches, peaks, B-tree build
```

All kernels sort signed integers ascending. Other key types and orders
are mapped onto them with order-preserving xor transforms that are their
own inverse:

| key | transform to signed order |
|---|---|
| uint32/uint64 | flip the sign bit |
| float/double | `x ^ ((x >> 31) >>> 1)`: negative floats get their magnitude bits inverted; gives the total order -NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN |
| descending | bitwise NOT (preserves ties, so stable sorts stay stable) |

The radix sorts work on unsigned keys (one more sign flip).

## Sorting int32 (u32, f32 via transforms)

**n <= 64: in-register sorting network.** R = 2, 4, 8 or 16 registers of
4 lanes (8..64 keys; inputs are padded with INT32_MAX):

1. column sort: the optimal R-input network (1, 5, 19, 60 comparators;
   checked with the 0-1 principle) on whole registers sorts the 4 lanes
   as columns;
2. column merge: lanes 0+1 and 2+3 are merged without a transpose. The
   bitonic flip pairs register j with `rev64(register R-1-j)`; TRN1/TRN2
   put the low halves in lanes 0/2 and the high halves in lanes 1/3, and
   the half-cleaners are again whole-register min/max. Result: two
   sorted runs of 2R keys in column-major form;
3. 4x4 transposes give row layout;
4. one bitonic merge: reversal by one TBL, register-level levels down to
   distance 4, then distances 2 and 1 within register pairs (TRN), and
   ST2 does the final interleave on the way to memory.

64 keys: 120 + 104 + 32 + 136 = 392 NEON ops. The generated core is 405
instructions and runs at 411 cycles on the Cortex-A55 model (one 128-bit
op per cycle: the network is throughput-bound, not latency-bound), 246 on
the N1 model. Non-exact sizes go through an INT32_MAX-padded stack
buffer (vector copies plus one overlapping tail store), which keeps the
loads/stores on the memory pipes and avoids per-register branches.

**64 < n: in-place vector quicksort** (the default on the A55 up to 4M
keys, on out-of-order cores below 1K keys). Pivot: median of 16 (64 for
n >= 4096) evenly spaced samples, sorted by the network. Partition: x <
p goes left; if nothing goes left, the keys equal to p are split off with
x <= p (so runs of equal keys finish in one pass). Each 16-key step
classifies 4 vectors with CMGT, gathers the four 4-bit lane masks with
AND + ADD + one ADDV, compacts each vector with one TBL from a 16-entry
permutation table and stores it twice (left part at the left write
pointer, right part ending at the right write pointer); pointer steps
come from byte tables. For n >= 128 the loop is software-pipelined: the
next block is loaded and classified while the current one is stored. 64
keys from the two ends are parked in a stack buffer so every full-vector
store lands in already-read space even though the side for the next
block is chosen before the current block's stores; an exhaustive
adversarial check over all splits (tools in the commit history) shows 64
parked keys suffice and 32 do not. Depth limit 2 log2 n + 4, then
heapsort. Recursion on the smaller side. Leaves of up to 64 keys go to
the network (measured against 32: 4096 keys, A55 222k vs 279k cycles, N1
92k vs 111k).

**Large n: LSD radix sort** with 8-bit digits (256 buckets: 16 KB of
open cache lines, which an A55's 32 KB L1D holds), one read pass for all
digit histograms, and passes skipped when a digit is constant (narrow
key ranges, packed indices). Needs n words of scratch.

Thresholds come from the measurements (`kern.c`):

| variant | quicksort | radix |
|---|---|---|
| A55 (in-order) | 65 .. 4M | >= 4M (A55 model: radix ~92 cycles/key at any n; quicksort 54 at 4K, 69 at 64K, 84 at 1M) |
| A78 (out-of-order) | 65 .. 1023 | >= 1024 (N1 model: radix 18.4k vs quicksort 20.1k cycles at 1024, 0.94M vs 1.74M at 64K) |
| scalar | 65 .. 1023 | >= 1024 |

**int16 / int8.** int16: widened into the int32 kernels up to 256 keys,
2-pass radix above. int8: widened up to 64 keys, counting sort above.

## Sorting int64 (u64, f64)

NEON has no 64-bit min/max: a compare-exchange costs CMGT + 2 BSL on two
lanes, while the integer side does CMP + 2 CSEL at two (A55) or four
(A78) per cycle. So the 64-bit networks (4, 8, 16 keys; 17..32 as two 16s
and a merge) are branchless scalar code. The partition is NEON (2 lanes,
4-entry TBL table, 8 keys per step). Radix (8 passes, constant digits
skipped): from 2^18 keys on the A55 variant, from 1024 on the A78 variant.

## Pairs and argsort (stable)

32-bit keys: below the radix size, (key, position) are packed into one
int64 and sorted with the 64-bit kernels; positions make all keys
distinct, so the unstable in-place sort yields the stable order, and the
values are gathered afterwards. From 1024 keys, an LSD radix moves keys
and values together (stable by construction). 64-bit keys: radix (or
insertion for <= 32 keys). Argsort = pair sort of a key copy with
idx = 0..n-1.

## Selection

- **top-k** (k <= 64): the k best are kept sorted as int64 (rank key,
  index), rank key = key (ascending) or NOT key (descending), so ties
  rank by index. A block filter rejects 32 keys with one min/max
  reduction against the current k-th best; a block that may contain
  candidates returns its candidate bit mask (weighted compare masks and
  one ADDV), and only those keys are ranked and inserted. Larger k: a
  2k candidate buffer reduced with nth_element.
- **streaming top-k**: the same filter over pushed blocks, candidates in
  a buffer of 2k (at least 256) with 64-bit global indices, reduced with
  nth_element; survivors are compacted in input order so that the
  position-based tie break stays the index-based one.
- **nth_element**: quickselect with the quicksort partition and the
  network for the last <= 64 keys; budget 2 log2 n + 4 rounds, then a
  full sort. **partial sort**: nth then sort of the first k.
- **median / quantile**: nth_element on a copy; the next order statistic
  is the minimum of the upper part.
- **SCL L-best of 2L** (`dsp_sort_lbest_i32`): keys `metric << 6 | index`
  (metrics in [0, 2^25), checked with one OR reduction; otherwise the
  minimum is subtracted first, and ranges beyond 25 bits take an exact
  64-bit path). For n = 2L the network stops after the column merge: P
  (lanes 0,1) and Q (lanes 2,3) are sorted runs of L keys, and the L
  smallest are min(P[i], Q[L-1-i]) (bitonic split), so the threshold is
  one max reduction over R/2 min/REV pairs. keep[] comes from CMLE and
  narrowing stores. Order output (indices by metric) runs the full
  network.

## Searching

- **argmax/argmin**: blocks of 64 keys (128 for int16) reduced with 4
  independent accumulators; a block is remembered only if strictly
  better, then rescanned for the first position. Floats use FMAXNM/FMINNM
  (NaN ignored) and IEEE compares.
- **peaks**: a 16-key block is skipped with one max reduction when
  nothing exceeds the threshold; otherwise local maxima (x[i] > thr,
  x[i] > x[i-1], x[i] >= x[i+1]) come from three overlapping loads per
  vector. Minimum distance: candidates are ranked by (height desc, index)
  with the 64-bit sort and taken greedily, each suppressing its open
  neighbours closer than min_dist (circular distance with
  DSP_SEARCH_CIRCULAR); max_peaks keeps the highest.
- **lower/upper bound**: n <= 64 counts with vector compares (no dependent
  loads); otherwise branchless binary search with prefetch beyond 4096
  keys. The batch version runs 8 searches interleaved.
- **B-tree**: a static B+ tree with 16 keys (one 64-byte line) per node
  and 17 children; key c of a node is the largest element under child c,
  so the child is the number of keys < query (4 CMLT, 3 ADD, ADDV). The
  leaves are the sorted array itself, so the result is the array index.
- counts, crossings, histograms: straightforward vector or 4-table scalar
  code.

## A55 versus A78 variants

Both variants are built from the same source with the same ISA
(`-mcpu=cortex-a55`, i.e. Armv8.2-A); the A78 one adds `-mtune=cortex-a78`.
Differences:

| | A55 variant | A78 variant | why |
|---|---|---|---|
| partition side choice | branch-free select | branch | in-order core: a mispredict (8 cycles) costs more than the select chain; OoO: the branch lets the core run ahead of the pointer chain. 4096 int32 keys, cycles incl. mispredicts: on the N1 model the A78 variant needs 95.6k against 108.8k for the A55 variant; on the A55 model the A55 variant needs 230k against 248k |
| radix threshold | 4M (int32) | 1024 | see table above |
| LDP Q | never (`--param=aarch64-ldp-policy=never`) | allowed | LDP Q costs 6 load cycles on the A55, 1 on the A78 |
| scheduling | GCC's A55 model | GCC's A78 model | |

Lane reversal (one TBL) and ZIP are the same in both: LLVM 21's
`-mcpu=cortex-a78` uses the Cortex-A57 scheduling model, which charges TBL
and ZIP 1.5 cycles; the Neoverse N1 model and Arm's Cortex-A78 software
optimization guide give 0.5 (two pipes), the same as REV64/EXT/TRN.

Selection: `src/dispatch.c` reads every CPU's MIDR from sysfs once
(in-order parts: A53, A35, A55, A510, A520). Homogeneous systems use one
variant with one relaxed load per call. On big.LITTLE, each call indexes a
per-CPU table with `sched_getcpu()` (glibc serves it from the rseq area).
A migration during a call is harmless: both variants are correct on both
cores.

## Measurement method

`tools/mca_trace.py` runs a static AArch64 build of `bench/bench_sort.c`
(or `bench/bench_cxx.cpp` for the baselines) under
`qemu-aarch64 -one-insn-per-tb -d exec,nochain`, keeps the instruction
stream between `trace_begin()` and `trace_end()` (the region contains only
the calls; inputs are prepared before), and feeds sampled chunks of 6000
consecutive instructions to `llvm-mca -mcpu=cortex-a55`, `cortex-a78`
and `neoverse-n1` as straight-line code (all chunks for short runs; for
long runs every s-th chunk, extrapolated). `tools/trace_filter.c`
simulates a gshare predictor (16-bit history, 64K 2-bit counters) over
the conditional branches; mispredictions are added at 8 (A55) and 11
(A78/N1) cycles. The A55 is estimated twice: by llvm-mca's cortex-a55
model and by `a55sched.HwMachine` (`tools/hw_a55.py`), the issue rules
measured on Cortex-A55 silicon (see the repository's docs/design.md: no
in-order write-back, LDR Q holds the load pipe two cycles with no ASIMD
issue, STR Q never pairs with an ASIMD op), with llvm-mca's latencies
where a55sched has none and accesses assumed aligned. Caches are not modelled (data in L1), which flatters
large inputs and especially the radix sorts' scatter. The A78 numbers in
the tables use the Neoverse N1 model (see above); the raw cortex-a78
(A57 model) numbers are in the JSON results.
