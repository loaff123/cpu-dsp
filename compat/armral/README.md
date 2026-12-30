# libarmral_compat: an ArmRAL-compatible API on cpu-dsp

A drop-in replacement for the Arm RAN Acceleration Library (ArmRAL) 26.10.
A program written against ArmRAL's `armral.h` recompiles against
`compat/armral/include/armral.h` and links against `libarmral_compat`
without source changes. Underneath are cpu-dsp's libraries: cpu-fec
(LDPC, polar, turbo, CRC), `fft/`, `filter/` (FIR, O-RAN fronthaul
compression), and code of this directory for everything without a cpu-dsp
counterpart (matrix products and inverses, SVD, MIMO solve, convolutional
code, modulation, sequences, block scaling, FFT fallback engine, DCT). On
AArch64 some functions call kernels copied from ArmRAL 26.10
(`third_party/armral`, list in `docs/performance.md`).

- All 183 functions are implemented (`docs/inventory.md`).
- Deterministic functions (encoders, rate matching, CRC, sequences,
  scrambling, modulation, demodulation, compression, int16 maths) are
  bit-exact with ArmRAL; floating-point functions are numerically
  equivalent or more accurate; decoders reach equal or lower frame error
  rates. Every difference is listed in `docs/compatibility.md`.
- Portable: the scalar C path builds and passes the golden-vector test on
  x86 and in scalar AArch64 builds; NEON (and cpu-fec's Cortex-A55
  assembly) on Arm.
- Speed on Cortex-A55 / A78 class cores: `docs/performance.md`;
  verification results: `docs/results.md`.

## Build

As part of cpu-dsp (default):

```
cmake -B build && cmake --build build      # builds compat/armral too
```

`-DCPUDSP_ARMRAL_COMPAT=OFF` leaves it out. Standalone:
`cmake -S compat/armral -B build`.

Target `cpudsp::armral_compat` (library `libarmral_compat.a`, or `.so`
with `-DBUILD_SHARED_LIBS=ON`). Only `armral_*` symbols are exported: in the
static archive everything else is made local, the shared library uses a
version script, so it links next to cpu-fec or anything else without
clashes. Installed, it provides a CMake package:

```cmake
find_package(armral_compat REQUIRED)
target_link_libraries(my_phy PRIVATE cpudsp::armral_compat)
```

The header installs to `<prefix>/include/armral_compat/armral.h`. With
`-DARMRAL_COMPAT_INSTALL_AS_LIBARMRAL=ON` the library installs as
`libarmral` and the header as `<prefix>/include/armral.h`, so build systems
that look for ArmRAL pick up cpu-dsp unchanged.

## Using it

Nothing changes in the application:

```c
#include "armral.h"
armral_ldpc_encode_block(in, LDPC_BASE_GRAPH_1, 384, 0, out);
armral_ldpc_decode_block(n, llrs, LDPC_BASE_GRAPH_1, 384, 0, data, 10, &its,
                         ARMRAL_LDPC_CRC_24B);
```

`ARMRAL_COMPAT` is defined to 1 by the header. Functions are reentrant;
decoder contexts are per thread (see docs/compatibility.md).

## Verification

| Test | What | Where |
|---|---|---|
| `armral_compat_golden` (ctest, any target) | 21 groups of bit-exact functions hashed on fixed inputs, against hashes produced by real ArmRAL | `test/golden` |
| `compat_ref` (AArch64, needs an ArmRAL build) | every function side by side with ArmRAL: bit-exact, numeric against double references, status codes, FER sweeps (`fer=N`) | `test/ref` |
| ArmRAL's own test suite | ArmRAL's `test/` built against this header and library | `tools/run_armral_tests.sh` |

To build the side-by-side tests, point the build at an ArmRAL static
library (AArch64; cross builds need a C++ compiler and run under qemu):

```
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake \
      -DARMRAL_COMPAT_REF_LIB=/path/to/libarmral.a
cmake --build build-a64 --target compat_ref compat_bench golden_gen
qemu-aarch64 build-a64/compat/armral/compat_ref            # all families
qemu-aarch64 build-a64/compat/armral/compat_ref fer=200 none
```

`tools/make_ref_lib.sh` copies ArmRAL into one object with its `armral_*`
symbols renamed `ref_armral_*`, so both libraries live in one program.

## Performance

`bench/compat_bench time` measures both libraries per call on a native Arm
core; `tools/mca_trace.py` gives llvm-mca cycle estimates for Cortex-A55,
Cortex-A78 and Neoverse N1 from qemu instruction traces. Results and method:
`docs/performance.md`. `ci/arm64_compare.sh` runs the comparison on a
GitHub Arm runner.

## Files

- `include/armral.h`: the compatible header (independently written).
- `src/`: implementation (`compat_int.h` internal).
- `test/ref`, `test/golden`: compatibility tests; `bench/`: benchmark.
- `tools/`: reference-library renamer, prototype generator, llvm-mca
  tracer, ArmRAL test-suite runner, inventory generator.
- `docs/`: inventory, compatibility, performance.
- `THIRD_PARTY_NOTICES`: ArmRAL's license for the interface facts the
  header reproduces.
