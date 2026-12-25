#!/bin/sh
# Runs the comparison matrix behind docs/results.md (several hours on one
# core: qemu exec tracing is slow). Usage:
#   tools/bench_matrix.sh <bench_sort> <bench_cxx> out.jsonl [section...]
# bench_cxx: the C/C++ baselines (bench/bench_cxx.cpp, built separately).
B=$1; C=$2; O=$3; shift 3
T=$(dirname "$0")/run_bench.py
reps() { case $1 in 16) echo 64;; 64) echo 20;; 256) echo 8;; 1024) echo 2;; *) echo 1;; esac; }
run() { nice python3 "$T" "$O" "$@"; }
want() { [ -z "$SECTIONS" ] && return 0; case " $SECTIONS " in *" $1 "*) return 0;; esac; return 1; }
SECTIONS="$*"
if want sort32; then
  for n in 16 64 256 1024 4096 65536 1048576; do r=$(reps $n)
    run "sort int32/dsp:$B:a55:sort_i32:$n:$r" "sort int32/dsp:$B:a78:sort_i32:$n:$r" \
        "sort int32/vqsort:$C:-:vqsort_i32:$n:$r" "sort int32/std__sort:$C:-:std_sort_i32:$n:$r"
    [ $n -le 65536 ] && run "sort int32/qsort:$C:-:qsort_i32:$n:$r"
  done
fi
if want sortf; then
  for n in 64 4096 65536; do r=$(reps $n)
    run "sort float32/dsp:$B:a55:sort_f32:$n:$r" "sort float32/dsp:$B:a78:sort_f32:$n:$r" \
        "sort float32/vqsort:$C:-:vqsort_f32:$n:$r" "sort float32/std__sort:$C:-:std_sort_f32:$n:$r"
  done
fi
if want sort64; then
  for n in 64 4096 65536; do r=$(reps $n)
    run "sort int64/dsp:$B:a55:sort_i64:$n:$r" "sort int64/dsp:$B:a78:sort_i64:$n:$r" \
        "sort int64/vqsort:$C:-:vqsort_i64:$n:$r" "sort int64/std__sort:$C:-:std_sort_i64:$n:$r"
  done
fi
if want small; then
  for n in 64 1024 65536; do r=$(reps $n)
    run "sort int16/dsp:$B:a55:sort_i16:$n:$r" "sort int16/dsp:$B:a78:sort_i16:$n:$r"
  done
fi
if want pairs; then
  for n in 256 4096 65536; do r=$(reps $n)
    run "argsort int32 (stable)/dsp:$B:a55:argsort_i32:$n:$r" "argsort int32 (stable)/dsp:$B:a78:argsort_i32:$n:$r" \
        "argsort int32 (stable)/std__stable_sort:$C:-:std_stable_pairs:$n:$r"
  done
fi
if want topk; then
  for n in 256 4096 65536 1048576; do r=$(reps $n)
    run "top-16 int32 with indices/dsp:$B:a55:topk_i32:$n:$r" "top-16 int32 with indices/dsp:$B:a78:topk_i32:$n:$r" \
        "top-16 int32 with indices/std__partial_sort:$C:-:std_topk_i32:$n:$r" \
        "top-16 int32 with indices/vqsort partial:$C:-:vqpartial_i32:$n:$r"
  done
fi
if want nth; then
  for n in 256 4096 65536; do r=$(reps $n)
    run "nth_element (median) int32/dsp:$B:a55:nth_i32:$n:$r" "nth_element (median) int32/dsp:$B:a78:nth_i32:$n:$r" \
        "nth_element (median) int32/std__nth_element:$C:-:std_nth_i32:$n:$r" \
        "nth_element (median) int32/vqselect:$C:-:vqselect_i32:$n:$r"
  done
fi
if want search; then
  for n in 4096 65536; do
    run "argmax int32/dsp:$B:a55:argmax_i32:$n:1" "argmax int32/dsp:$B:a78:argmax_i32:$n:1" \
        "argmax int32/std__max_element:$C:-:std_maxelem_i32:$n:1"
  done
  for n in 4096 1048576; do
    run "lower_bound int32, 1000 queries/dsp single:$B:a55:bound:$n:1000" "lower_bound int32, 1000 queries/dsp single:$B:a78:bound:$n:1000" \
        "lower_bound int32, 1000 queries/dsp batch:$B:a55:bound_batch:$n:1000" "lower_bound int32, 1000 queries/dsp batch:$B:a78:bound_batch:$n:1000" \
        "lower_bound int32, 1000 queries/dsp B-tree:$B:a55:btree_batch:$n:1000" "lower_bound int32, 1000 queries/dsp B-tree:$B:a78:btree_batch:$n:1000" \
        "lower_bound int32, 1000 queries/std__lower_bound:$C:-:bound_std:$n:1000"
  done
fi
if want scl; then
  for L in 2 4 8 16 32; do n=$((2 * L))
    run "SCL L-best of 2L/dsp:$B:a55:lbest:$n:32:rand:L=$L" "SCL L-best of 2L/dsp:$B:a78:lbest:$n:32:rand:L=$L"
  done
  run "SCL L-best of 2L/cpu-fec keep8:$B:a55:polar_keep8:16:32:rand:L=8" "SCL L-best of 2L/cpu-fec keep8:$B:a78:polar_keep8:16:32:rand:L=8"
fi
