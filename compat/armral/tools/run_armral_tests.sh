#!/bin/sh
# run_armral_tests.sh <armral-src> <libarmral_compat.a> <libarmral_utils.a> <out-dir> [CXX] [RUN]
# Build every test of ArmRAL's own suite (add_armral_test in its
# CMakeLists.txt) against cpu-dsp's armral.h and libarmral_compat instead
# of ArmRAL, run it, and print one PASS/FAIL/BUILD-FAIL line per test.
# libarmral_utils.a is ArmRAL's test-utility library (random numbers,
# reference maths); it contains no armral_* functions.
set -u
src=$1; lib=$2; utils=$3; out=$4; cxx=${5:-g++}; run=${6:-}
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
python3 - "$src/CMakeLists.txt" <<'PY' |
import re, sys
for n, f in re.findall(r'add_armral_test\(\s*([a-z0-9_]+)\s+([^\s)]+)\s*\)', open(sys.argv[1]).read()):
    print(n, f)
PY
while read -r name file; do
  exe="$out/$name"
  # resumable: skip tests that already have a result
  if [ -f "$out/$name.result" ]; then cat "$out/$name.result"; continue; fi
  if ! $cxx -O2 -mcpu=cortex-a55 -std=c++20 -I"$here/include" -I"$src/utils" -I"$src/src" \
      -I"$src/src/UpperPHY/Turbo" -o "$exe" "$src/$file" "$lib" "$utils" -lm -lpthread -static \
      > "$out/$name.build.log" 2>&1; then
    echo "BUILD-FAIL $name" | tee "$out/$name.result"
    continue
  fi
  if timeout 1800 $run "$exe" > "$out/$name.log" 2>&1; then
    echo "PASS $name" | tee "$out/$name.result"
  else
    echo "FAIL $name" | tee "$out/$name.result"
  fi
  rm -f "$exe"
done
