# dsp_modem: mapping and soft demapping for 5G NR, LTE and DVB-S2/S2X

Part of cpu-dsp. Bits to constellation symbols and received symbols to
LLRs, for

- **5G NR** (TS 38.211 5.1): pi/2-BPSK, BPSK, QPSK, 16QAM, 64QAM, 256QAM, 1024QAM
- **LTE** (TS 36.211 7.1): BPSK, QPSK, 16/64/256/1024QAM (the same constellations)
- **DVB-S2/S2X** (EN 302 307-1/-2 5.4): QPSK, 8PSK, 16APSK and 32APSK with
  their code-rate dependent ring ratios, 8APSK-L (2+4+2), 4+12 and 8+8
  16APSK, 4+12+16rb and 4+8+4+16 32APSK, the three 64APSK, 128APSK and
  256APSK (ring/angle and explicit-point forms), pi/2-BPSK for VL-SNR:
  all 49 S2X constellations, generated from the standards' text

Features:

- mapping from bits (one per byte, or packed MSB first) to `cf32` or
  `cs16` (Q2.13) symbols at the standard normalisation;
- **exact max-log** soft demapping from `cf32` or `cs16` symbols with a
  per-block noise variance or per-symbol SINR to `int8` or `int16` LLRs at
  cpu-fec's scale (4 x natural LLR, positive = bit 0, +-127), on an
  absolute scale so HARQ soft combining works;
- an optional approximate (slope-1, ArmRAL-style) QAM demapper,
  `dsp_demod_llr_*_approx`, for the fastest path;
- descrambling fused into demapping (scrambling sequence as packed input);
- hard decisions and EVM;
- NEON kernels for Cortex-A55/A78 and generated A55-scheduled assembly for
  the QAM demappers, bit-identical to the portable C path.

```c
#include "dsp/modem.h"
const dsp_mod_t *m = dsp_mod_nr(DSP_MOD_256QAM);
dsp_mod_map_packed_cs16(m, bits, nsym, y);
dsp_demod_llr_cs16_i8(m, y, nsym, n0, NULL, llr);    /* -> nr5g_ldpc_rate_recover */
const dsp_mod_t *d = dsp_mod_dvb(0, "32APSK 3/4");  /* -> dvb_bit_deinterleave_llr */
```

See [docs/api.md](docs/api.md) for the API and conventions,
[docs/design.md](docs/design.md) for the algorithms, accuracy, error
rates and the performance model, and `examples/modem_ldpc.c` for a chain
with the cpu-fec LDPC code and HARQ.

## Build and test

```
cmake -B build && cmake --build build -j1 && ctest --test-dir build -R modem   # from the cpu-dsp root
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake         # tests run under qemu
cmake -S modem -B build-modem                                                    # standalone
```

`test_modem` checks the constellations against the standards, mapping
round trips, LLRs against a double-precision max-log reference, and that
the NEON kernels equal the C model bit for bit (x86, AArch64 NEON and
AArch64 with `-DDSP_MODEM_NO_SIMD`). `bler_modem` runs end-to-end error
rates with the cpu-fec decoders; `bench_modem` measures throughput on a
real core; `tools/trace_mca.py` and `tools/perf_table.py` give llvm-mca
cycle estimates for Cortex-A55, A78 and Neoverse N1.

## Performance (cycles per symbol, 1024 symbols per call)

Traced over a full call. HW A55: the issue rules measured on silicon
(cpu-dsp #9, `a55sched.HwMachine`); then llvm-mca A55 / A78 / Neoverse N1
(LLVM 21 models). ArmRAL 26.10 traced the same way:

| operation | scheme | this library: HW A55 | llvm-mca A55 / A78 / N1 | ArmRAL: HW A55 | llvm-mca A55 / A78 / N1 |
|---|---|---|---|---|---|
| demap exact | qpsk | 1.65 | 2.01 / 1.15 / 0.85 | 2.94 | 2.69 / 0.78 / 0.41 |
| demap approx | qpsk | 1.66 | 2.02 / 1.15 / 0.86 | 2.94 | 2.69 / 0.78 / 0.41 |
| demap exact | 16qam | 4.08 | 5.07 / 2.20 / 2.12 | 4.07 | 4.07 / 1.66 / 1.03 |
| demap approx | 16qam | 2.83 | 3.68 / 1.71 / 1.50 | 4.07 | 4.07 / 1.66 / 1.03 |
| demap exact | 64qam | 7.64 | 8.96 / 4.60 / 4.01 | 4.83 | 5.44 / 2.55 / 1.65 |
| demap approx | 64qam | 4.28 | 5.11 / 2.49 / 2.24 | 4.83 | 5.44 / 2.55 / 1.65 |
| demap exact | 256qam | 11.00 | 12.08 / 6.61 / 5.89 | 7.21 | 7.45 / 3.20 / 2.40 |
| demap approx | 256qam | 5.69 | 5.97 / 3.09 / 3.09 | 7.21 | 7.45 / 3.20 / 2.40 |
| map | qpsk | 1.39 | 1.41 / 0.88 / 0.56 | 1.63 | 1.63 / 0.84 / 0.52 |
| map | 16qam | 3.28 | 3.35 / 2.46 / 1.36 | 5.55 | 5.56 / 2.02 / 0.76 |
| map | 64qam | 4.29 | 4.27 / 2.94 / 1.28 | 6.83 | 6.58 / 2.28 / 1.27 |
| map | 256qam | 4.03 | 4.02 / 2.89 / 1.25 | 5.06 | 5.06 / 2.03 / 1.39 |

The exact max-log demapper (the default) needs more instructions than the
threshold approximation ArmRAL uses; `dsp_demod_llr_*_approx` uses that
approximation too and is faster than ArmRAL on the A55. Neither changes
the BLER with cpu-fec's LDPC decoder (design.md).

All kernels, cf32 paths and the per-symbol SINR variants: docs/design.md.

Exact max-log costs more instructions than the threshold approximation
ArmRAL uses for 16-256QAM (1.1-1.8x on A55, ~2x on A78); this library is
faster for QPSK demapping and for mapping on the A55. Its LLRs are within
1 LSB of max-log where ArmRAL's are off by up to 55 LSB; with cpu-fec's
min-sum LDPC decoder that makes no measurable BLER difference (design.md).
