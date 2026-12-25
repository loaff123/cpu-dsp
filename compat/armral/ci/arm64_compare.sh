#!/bin/sh
# ci/arm64_compare.sh: on a native AArch64 machine (e.g. GitHub's
# ubuntu-24.04-arm runner), build ArmRAL 26.10 and cpu-dsp, then compare
# them function by function (correctness and wall-clock speed).
#   compat/armral/ci/arm64_compare.sh [seconds-per-case]
# Suggested workflow step:
#   - name: ArmRAL-compatible API vs ArmRAL
#     run: compat/armral/ci/arm64_compare.sh 0.2
set -eu
secs=${1:-0.2}
top=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$top"
[ -d armral ] || git clone -q --depth 1 --branch armral-26.10 https://gitlab.arm.com/networking/ral.git armral
cmake -S armral -B armral/build -DCMAKE_BUILD_TYPE=Release -DARMRAL_ARCH=NEON -DBUILD_SIMULATION=OFF > /dev/null
cmake --build armral/build -j"$(nproc)" --target armral > /dev/null
cmake -B build-compat -DCMAKE_BUILD_TYPE=Release -DARMRAL_COMPAT_REF_LIB="$top/armral/build/libarmral.a" > /dev/null
cmake --build build-compat -j"$(nproc)" --target compat_ref compat_bench armral_compat_golden > /dev/null
build-compat/compat/armral/armral_compat_golden
build-compat/compat/armral/compat_ref
build-compat/compat/armral/compat_ref fer=100 none
taskset -c 1 build-compat/compat/armral/compat_bench time "$secs"
