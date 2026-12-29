# libdsp_ofdm: OFDM resource grid, precoding and sequences

Part of [cpu-dsp](../README.md). The kernels around the FFT in a 5G NR
(TS 38.211) or LTE (TS 36.211) physical layer, specialised for Arm
Cortex-A55 (in-order, one 128-bit NEON op per cycle) and Cortex-A78
(out-of-order), with a portable scalar C path that builds and passes the
same tests everywhere.

| Module | What | Status |
|---|---|---|
| Gold sequence | c(n) at any c_init and offset (polynomial jump), words / packed / bits / masks / +-1, fused bit and LLR (de)scrambling, QPSK reference signals | **verified** (bit-exact vs spec reference, Sionna, ArmRAL) |
| Sequences | Zadoff-Chu (+ closed-form DFT, PRACH root tables), low-PAPR type 1 (6..24 tables, 30, ZC >= 36), LTE base sequences, NR/LTE PSS/SSS, DM-RS/PDCCH DM-RS/PBCH DM-RS/CSI-RS/CRS c_init and values | **verified** |
| Resource grid | PDSCH/PUSCH RE mapping and RX extraction around DM-RS (type 1/2, CDM groups, single/double symbol), PT-RS, reserved REs; DM-RS and PT-RS value streams | **verified** (per-RE reference, Sionna DM-RS grids) |
| Layers, precoding | layer mapping/demapping (symbols, LLRs), precoding 1-4 layers onto 1-16 ports per PRG, PUSCH codebook | **verified** (double-precision reference) |
| OFDM symbols | CP lengths (all numerologies, extended, LTE), CP insertion, 38.211 5.4 phase compensation, grid <-> FFT-bin map (k0, LTE DC) fused with a complex factor | **verified** |

API: [docs/api.md](docs/api.md) (also which cpu-dsp libraries use what).
Design notes: [docs/design.md](docs/design.md). ArmRAL comparison:
[docs/armral_comparison.md](docs/armral_comparison.md).

## Performance (models)

No A55 or A78 hardware has run these kernels yet. The numbers come from
the qemu instruction trace of one call (`ofdm/tools/mca_trace.py`; call
overhead and setup included, caches and branch prediction not modelled)
fed to:

- **A55 hw**: fec/tools/a55sched.py's `HwMachine`, the Cortex-A55 issue rules
  measured on silicon (i.MX 95, issue #9: no in-order write-back stall,
  LDR Q holds the load pipe two cycles with no ASIMD issue, STR Q does not
  pair with ASIMD, STP Q = two STR Q, LDR D / LDR X / INS pair behind
  ASIMD ops for free), with llvm-mca's latencies. This is the A55 number
  to trust; the A55 kernels are scheduled against it.
- **A55 mca**: llvm-mca 21 `-mcpu=cortex-a55`, shown for comparison. It
  has the write-back stall and misses the load/store costs, so it is off
  in both directions.
- **A78 / N1**: llvm-mca `-mcpu=cortex-a78` (an A57-class model with one
  q-form FMLA per cycle; the real A78 has two FMA pipes) and
  `-mcpu=neoverse-n1` as a cross-check.

The A55 columns run the A55 kernels (generated assembly for the Gold loops
and the 2- and 4-port precoding groups); the A78/N1 columns run the
kernels the library picks on out-of-order cores.

Cycles per unit, 273 PRB (3276 subcarriers) where it applies:

| Kernel | Unit | A55 hw | A55 mca | A78 | N1 | ArmRAL 26.10: A55 hw / A55 mca / A78 / N1 |
|---|---|---|---|---|---|---|
| Gold sequence, words | bit | 0.125 | 0.159 | 0.055 | 0.054 | |
| Gold sequence, packed bytes | bit | 0.132 | 0.163 | 0.061 | 0.064 | 0.354 / 0.387 / 0.223 / 0.169 |
| bits (0/1 per byte) | bit | 0.367 | 0.411 | 0.245 | 0.176 | |
| bit scrambling (fused), bit-per-byte | bit | 0.435 | 0.671 | 0.290 | 0.210 | |
| bit scrambling (fused), packed | bit | 0.156 | 0.178 | 0.061 | 0.057 | |
| LLR descrambling (fused) | LLR | 0.435 | 0.624 | 0.282 | 0.210 | |
| QPSK reference signal cf32 / cs16 | bit | 1.31 / 0.78 | 1.16 / 0.65 | 0.74 / 0.43 | 0.56 / 0.34 | |
| Gold init, offset 0 / offset 100003 | call | | 179 / 1754 | 88 / 1016 | | |
| precode cf32 2x2 | RE | 7.9 | 8.9 | 5.0 | 4.0 | 49.0 / 46.0 / 15.0 / - |
| precode cf32 2 layers -> 4 ports | RE | 12.2 | 14.7 | 10.6 | | |
| precode cf32 4x4 | RE | 22.2 | 23.2 | 18.1 | 12.0 | 131.0 / 124.0 / 44.0 / - |
| precode cf32 4 layers -> 8 ports | RE | 44.3 | 46.3 | 36.1 | 24.0 | |
| precode cf32 1 layer -> 4 ports (codebook) | RE | 14.7 | 14.2 | 8.1 | 5.0 | |
| precode cs16 1x2 / 2x2 | RE | 2.6 / 4.1 | 4.4 / 6.6 | - / 2.8 | - / 2.6 | |
| precode cs16 4x4 | RE | 10.2 | 15.5 | 5.6 | 8.0 | 115.0 / 113.5 / 36.1 / - |
| precode cs16 4 layers -> 8 ports | RE | 20.4 | 30.8 | | | |
| layer mapping cf32, 4 / 2 layers | symbol | 2.19 / 2.88 | 2.38 / 2.63 | 1.38 / 1.50 | 0.75 / 0.75 | |
| RE mapping, DM-RS type 1 / type 2 | layer-RE | 2.18 / 3.60 | 2.21 / 3.48 | 1.22 / 1.58 | 0.73 / 0.94 | |
| RE extraction cf32, type 1 / type 2 | RE | 2.35 / 3.45 | 2.31 / 3.25 | 1.29 / 1.51 | 0.76 / 0.91 | |
| RE extraction cs16, type 1 | RE | 1.19 | 1.17 | 0.65 | | |
| grid -> FFT bins with phase (cf32, 4096 bins) | bin | 3.48 | 3.75 | 1.69 | 0.93 | |
| FFT bins -> grid with phase | bin | 2.97 | 2.86 | 1.52 | 0.82 | complex multiply: 6.5 / 7.3 / 2.5 / - per sample |
| CP insertion (cf32, 4096 + 288) | sample | 2.14 | 2.14 | 1.25 | 0.75 | |

The A55 Gold loops (`tools/gen_gold_a55.py`) and the 2- and 4-port
precoding groups (`tools/gen_precode_a55.py`) are generated with cpu-fec's
A55 scheduler against `HwMachine`. Before/after the move from llvm-mca's
rules to the measured ones (HwMachine cycles; see
[docs/design.md](docs/design.md#measured-a55-rules)): LLR descrambling
0.568 -> 0.435 per LLR, bit scrambling 0.558 -> 0.435 per bit, precoding
cf32 4x4 28.7 -> 22.2 and cs16 4x4 14.4 -> 10.2 cycles per RE.

End-to-end TX per slot, 273 PRB, 4 layers on 4 ports, 14 symbols, DM-RS
type 1 at symbols 2 and 11, cf32, without the IFFT (thousands of cycles):

| Step | A55 hw | A55 mca | A78 | N1 |
|---|---|---|---|---|
| layer mapping (157k symbols) | 345 | 374 | 217 | 118 |
| RE mapping, 4 layers | 400 | 406 | 225 | 135 |
| precoding 4x4 (14 x 3276 REs) | 1018 | 1064 | 830 | 552 |
| grid -> FFT bins + phase, 4 ports x 14 | 798 | 859 | 388 | 214 |
| CP insertion, 4 ports x 14 | 525 | 524 | 308 | 185 |
| **total, separate passes** | **3090** | **3230** | **1970** | **1200** |
| fused: the precoder writes the FFT bins (phase folded into W), IFFT writes at buf + CP, 288-sample CP copy | **~1800** | **~1900** | **~1310** | **~830** |

The fused form needs no new kernels: `dsp_ofdm_precode_cf32` takes any
output pointers, so per symbol it can write straight into the two halves
of each port's FFT input buffer (with W multiplied by that symbol's phase
factor, `dsp_ofdm_phase_comp`), and `dsp_ofdm_cp_insert_inplace_cf32`
copies only the CP. On a 1.8 GHz A55 the fused slot is about 1.0 ms of one
core per 0.5 ms slot (30 kHz SCS), i.e. 2 A55 cores or one A78 core for
4x4 at 100 MHz, before the IFFT (model estimates, not measured).

## Verification

- Every sequence bit-exact against references written from the spec text
  (bit-serial LFSRs, literal formulas in double precision), plus 25 Sionna
  Gold vectors and ArmRAL's `armral_seq_generator` (200 seeds).
- Spec tables (low-PAPR phases, PRACH roots, PT-RS k_ref, LTE phases) are
  generated from the 3GPP .docx (`tools/gen_seq_tables.py`) and agree with
  an independent transcription; the PUSCH codebook comes from Sionna's
  transcription (`tools/gen_codebook.py`).
- Grid mapping: 400 random configurations RE by RE against a reference
  written from 38.211 7.3.1.5/7.4.1.1.2/7.4.1.2.2, mapping/extraction round
  trips, and 25 PUSCH DM-RS grids from Sionna (all ports, OCC signs).
- Precoding against double precision (random shapes, PRGs, all 71
  codebook matrices); cs16 bit-exact between NEON and scalar.
- Builds and tests: x86 (scalar), AArch64 NEON and AArch64 scalar under
  `qemu-aarch64`.

```
cmake -S ofdm -B build-ofdm && cmake --build build-ofdm && ctest --test-dir build-ofdm
cmake -S ofdm -B build-ofdm-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
```
