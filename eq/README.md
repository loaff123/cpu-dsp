# dsp_eq: channel estimation and MIMO equalization

Part of cpu-dsp. Receiver equalization for OFDM (5G NR, LTE): ZF, MMSE
and MMSE-IRC for 1, 2, 4, 8 receive antennas and 1 to 4 layers, with the
channel per RE or shared over groups of REs, plus the channel estimation
that feeds it (LS at DM-RS/CRS pilots with CDM despreading, linear and
Wiener frequency interpolation, time interpolation, noise variance and
covariance estimation). Output: unbiased symbols and the absolute per-RE
post-equalization noise variance a soft demapper needs (`docs/api.md`).

The hot kernels are generated assembly (`tools/gen_eq_a55.py`): one set
scheduled with the Cortex-A55 issue rules measured on silicon, one with
LDR Q loads for out-of-order cores, picked per call by core type; both
are bit-identical to the C/NEON kernels, which also build as portable
scalar C everywhere.

```
cmake -S eq -B build-eq && cmake --build build-eq && ctest --test-dir build-eq
cmake -S eq -B build-eq-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake   # qemu tests
```

Inside cpu-dsp the root CMakeLists adds it (`add_subdirectory(eq)`); the
target is `cpudsp::eq` (`libdsp_eq`), the header `dsp/eq.h`, the package
`cpudsp_eq`, the pkg-config file `dsp_eq.pc`; `examples/` builds against
the installed library. Only `dsp_eq_*` symbols are exported.

## Speed

Cycles per RE of one `dsp_eq_mimo` call on 1280 REs, traced end to end
under qemu (`tools/mca_table.py`). **A55 measured rules**: the Cortex-A55
issue rules measured on an i.MX 95 (cpu-dsp #9, `fec/tools/a55sched.py`
HwMachine; FP latencies, LD1R, LD2/ST2 not yet measured, #11, taken from
llvm-mca). **A55 llvm-mca**, **A78** (LLVM models `-mcpu=cortex-a78` with
its Cortex-A57 model) and **N1** (Neoverse N1, an A78-class cross-check).
Two generated kernel sets, chosen per call by core type: `eq_a55` on
in-order cores (first columns), `eq_lq` (LDR Q loads) on out-of-order
cores (last two columns). "layers x rx" as in ArmRAL's
`armral_solve_<layers>x<rx>`; `/4`, `/12`: one channel matrix per 4 or 12
REs.

| layers x rx | mode | A55 measured | A55 llvm-mca | A78 (`eq_lq`) | N1 (`eq_lq`) |
|---|---|---:|---:|---:|---:|
| 1x1 | MRC | 6.0 | 9.1 | 5.3 | 2.8 |
| 1x2 | MRC | 9.2 | 13.7 | 8.1 | 4.1 |
| 1x4 | MRC | 15.1 | 22.3 | 14.2 | 6.6 |
| 1x8 | MRC | 27.4 | 42.8 | 26.7 | 12.1 |
| 2x2 | ZF / MMSE | 26.6 / 33.7 | 33.6 / 41.6 | 24.7 / 28.7 | 12.1 / 14.1 |
| 2x2 | MMSE /4, /12 | 22.3, 15.8 | 27.8, 20.7 | 20.1, 14.3 | 10.7, 7.6 |
| 2x4 | ZF / MMSE | 38.6 / 45.7 | 50.3 / 57.9 | 35.7 / 44.9 | 17.7 / 20.9 |
| 2x4 | MMSE /4, /12 | 34.6, 36.8 | 42.6, 40.5 | 29.6, 23.0 | 18.7, 13.0 |
| 2x8 | MMSE | 74.5 | 88.9 | 73.0 | 33.6 |
| 3x4 | MMSE | 108.8 | 137.9 | 80.8 | 44.0 |
| 4x4 | ZF / MMSE | 151.0 / 162.0 | 182.7 / 191.5 | 141.7 / 154.8 | 86.1 / 88.9 |
| 4x4 | MMSE /4, /12 | 92.3, 66.7 | 109.4, 70.8 | 80.6, 52.4 | 58.0, 32.4 |
| 4x8 | MMSE | 463.5 | 417.9 | 258.8 | 158.3 |
| 2x2 | MMSE-IRC | 54.8 | 60.1 | 48.2 | 22.5 |
| 4x4 | MMSE-IRC | 496.5 | 452.0 | 227.0 | 153.6 |

On the measured rules the `eq_a55` set is 7 to 40% faster than the
LDR Q set (2x4 MMSE 53.6 -> 45.7, 4x4 MMSE 226 -> 162); on the
out-of-order models the LDR Q set is faster (2x2 MMSE on A78 37.2 vs
28.7), hence the per-call selection. Configurations without generated
kernels (4x8, IRC, 12 REs per group with 4 receive antennas, 4x4 ZF W)
run the C kernels, which on the measured rules pay for their LDR Q loads.

Per slot (273 PRB x 12 data symbols, 39312 REs), A55 measured rules:
1x1 0.24 Mcycles, 1x2 0.36, 2x2 MMSE 1.32, 2x4 1.80, 4x4 MMSE 6.37 per RE
or 2.62 with one channel matrix per PRB. Channel estimation per symbol,
antenna and port (A55 llvm-mca): LS 6.8 cycles per pilot, linear
interpolation 4.6 per subcarrier, noise estimate 10.7 per pilot.

### fable-eq2 update (grouped path, 4x4)

Measured A55 rules (llvm-mca A55 in brackets), cycles per RE, before -> after:

| | before | after | ArmRAL 26.10 (inverse + solve, no Gram) |
|---|---:|---:|---:|
| 4x4 MMSE per RE | 162.0 (191.5) | **156.2** (190.8) | 156.4 (136.4) |
| 4x4 ZF per RE | 151.0 | **144.8** | 156.4 |
| 3x4 MMSE per RE | 108.8 | **100.0** | |
| 2x2 MMSE, 4 REs per matrix | 22.3 (27.8) | 19.7 (23.1) | **18.8** (21.1) |
| 2x4 MMSE, 4 REs per matrix | 34.6 | **32.6** | ~35 |
| 4x4 MMSE, 4 REs per matrix | 92.3 (109.4) | 80.6 (86.6) | **66.8** (61.9) |
| 2x2 / 4x4 MMSE, 12 REs per matrix | 15.8 / 66.7 | **14.8 / 59.4** | (not offered) |
| 3x4 MMSE, 4 / 12 REs per matrix | 75.6 / 48.8 | **54.8 / 39.3** | |

What changed: fused Gram + W kernels for 1-2 layers, an interleaved apply
(Y wr by element + rev64(Y) (-wi, wi), no UZP/ZIP), and for 3-4 layers a
shared-factor path (the group's LDL^H factors, one solve per RE vector,
instead of forming W); phase kernels re-annealed. The LDR Q set (A78/N1)
uses the A55 grouped kernels only where they beat the C path on both
models (`src/eq_lq_grouped.h`: 4x4 with 4 REs per matrix), and the C
path no longer writes the signed pairs it does not use. A78 / N1, cycles
per RE, before -> after: 2x2 4 REs 20.1 / 10.7 -> 20.2 / 10.8, 12 REs
14.3 / 7.6 -> 11.7 / 6.6; 4x4 4 REs 80.6 / 58.0 -> 73.5 / 51.4, 12 REs
52.4 / 32.4 -> 42.0 / 28.2. ArmRAL keeps its lead with one channel matrix
per 4 REs (2x2 by 5%, 4x4 by 20% on the measured rules, more on llvm-mca
and the out-of-order models): its inverse + solve leave out the Gram
matrix and G, which dsp_eq computes. Rejected: a 2x2-block (Schur) solve
for 4x4 (two reciprocal chains, but loses precision for MMSE on the 30 dB
correlated test), a split LDL^H / solve phase, W formation for 3-4 layers
with 4 REs per matrix (four solves per group).

### Against ArmRAL 26.10

ArmRAL has the pieces, not the whole: a batched Hermitian inverse and
`armral_solve_*` (x = G y, float G, cs16 y and x, num_sc_per_g 1/4/6).
The Gram matrix, G = A^-1 H^H and the noise variance are left to the
caller and are not counted, so the ArmRAL column is a lower bound. Same
method, 3264 REs, `bench/armral_vs_eq.c`; dsp_eq complete (above):

| | A55 measured: ArmRAL / dsp_eq | A55 llvm-mca | A78 | N1 |
|---|---:|---:|---:|---:|
| 1x2 (solve, G given / MRC from H) | 13.8 / **9.2** | 13.9 / 13.7 | 6.5 / 8.1 | 3.9 / 4.1 |
| 1x4 | 21.8 / **15.1** | 18.2 / 22.3 | 11.0 / 14.2 | 6.4 / 6.6 |
| 2x2 per RE (inverse + solve) | 38.1 / **33.7** | 41.0 / 41.6 | 29.1 / **28.7** | **12.6** / 14.1 |
| 2x4 per RE | 50.1 / **45.7** | 47.1 / 57.9 | **35.1** / 44.9 | **16.3** / 20.9 |
| 4x4 per RE | **156.4** / 162.0 (ZF 151.0) | **136.4** / 191.5 | **120.9** / 154.8 | **65.3** / 88.9 |
| 2x2, 4 REs per matrix | **18.8** / 22.3 | **21.1** / 27.8 | **14.1** / 20.1 | **7.5** / 10.7 |
| 4x4, 4 REs per matrix | **66.8** / 92.3 | **61.9** / 109.4 | **50.8** / 80.6 | **29.3** / 58.0 |

On the measured A55 rules dsp_eq's complete receiver is faster than
ArmRAL's inverse + solve alone for 1 and 2 layers per RE and for 4x4 ZF;
4x4 MMSE is within 4%. With one channel matrix per 4 REs, and on the
out-of-order models, ArmRAL's partial pipeline is faster (its Gram matrix
and G formation would add roughly 100 A55 cycles per 4x4 RE per RE, or a
quarter of that per group; not measured). With 12 REs per matrix (not
offered by ArmRAL) dsp_eq needs 15.8 (2x2) and 66.7 (4x4) cycles per RE.
Accuracy (`armral_vs_eq check`): on correlated 4x4 channels at 30 dB
ArmRAL's 4x4 inverse reaches -60 / -30 dB (mean / worst RE, relative to
the noise) against dsp_eq's -76 / -56 dB; ArmRAL's cs16 solve caps the
output at about 70 dB SNR.

## Accuracy

`eq_test` compares every configuration with a double-precision reference
(ZF/MMSE/IRC, channel per RE and per 4/6/12 REs, iid, TS 36.101 medium
and high correlation, deep fades, -5/10/30 dB SNR, a strong interferer
for IRC). The metric is the implementation error relative to the noise
the equalizer itself reports, `|x - x_ref|^2 / nvar_ref`: worst-case mean
over the channel classes (NEON build), and the worst single RE.

| layers x rx | ZF mean / max | MMSE mean / max | MMSE-IRC mean / max |
|---|---:|---:|---:|
| 1x1 | -82 / -69 dB | -82 / -68 | -97 / -76 |
| 1x4 | -77 / -65 | -76 / -63 | -64 / -47 |
| 2x2 | -74 / -48 | -61 / -39 | -53 / -27 |
| 2x4 | -74 / -49 | -66 / -46 | -56 / -33 |
| 4x4 | -80 / -58 | -58 / -39 | -48 / -28 |
| 4x8 | -94 / -82 | -51 / -31 | -41 / -17 |

So the float implementation costs less than 0.01 dB of SNR on average.
The reported `nvar` is within 1% (relative) of the reference except for
4x8 (2.5%). ZF on strongly correlated channels (`cond(H)` ~ 1e3) is out
of float range because `H^H H` squares the condition number (reported,
not checked: use MMSE). LDL^H pivots use two Newton steps after FRECPE:
with one, the 2x2 MMSE error rose from -61 to -50 dB and IRC deep fades
exceeded the noise (`docs/design.md`).

End to end (`eq_chain`): a slot through DM-RS type 1 with CDM ports
(TDL-like 6-tap channel, 100 ns RMS delay spread at 30 kHz), LS,
interpolation, noise estimate, MMSE, and a max-log demapper. The library
and a double-precision equalizer fed the same channel estimates give
identical bit errors and EVM in every case:

| case | BER float = double | perfect CSI | EVM | E\|x-s\|^2/nvar |
|---|---:|---:|---:|---:|
| 1x1 16QAM 22 dB | 1.53e-2 | 1.17e-2 | -13.5 dB | 1.37 |
| 1x2 16QAM 16 dB | 2.63e-2 | 1.79e-2 | -11.4 dB | 1.33 |
| 2x2 16QAM 22 dB | 1.11e-2 | 8.1e-3 | -14.2 dB | 1.50 |
| 2x4 16QAM 14 dB | 1.17e-2 | 7.4e-3 | -14.8 dB | 1.38 |
| 4x4 QPSK 14 dB | 9.5e-3 | 5.5e-3 | -8.9 dB | 1.76 |
| 4x4 16QAM 24 dB, Wiener | 7.2e-3 | 4.6e-3 | -15.9 dB | 1.52 |

The perfect-CSI 4x4 result matches an independent numpy simulation
(0.55% vs 0.67% BER). The gap to perfect CSI is channel estimation (LS
with FD-OCC despreading; at 330 ns delay spread, `eq_chain run ... 0.01`,
the leakage between CDM ports limits the estimates at high SNR). nvar
excludes the estimation error, hence the calibration ratio above 1.

## Layout

| path | |
|---|---|
| `include/dsp/eq.h` | public API |
| `src/eq_mimo.c` | equalizer kernels (lane-parallel, templated per configuration), dispatch |
| `src/eq_a55.S`, `src/eq_a55.h` | generated Cortex-A55 kernels (do not edit) |
| `src/chest.c` | channel estimation helpers |
| `tools/gen_eq_a55.py`, `tools/eqsched.py` | kernel generator and A55 scheduler |
| `tools/mca_trace.py`, `tools/mca_table.py` | llvm-mca measurements |
| `test/test_eq.c`, `test/chain_eq.c` | accuracy, bit-exactness, receiver chain |
| `bench/bench_eq.c`, `bench/armral_vs_eq.c` | speed, ArmRAL comparison |
| `docs/api.md`, `docs/design.md` | integration guide, design notes |

Not done: DVB-S2 single-carrier equalizer, 8 layers, cs16/fixed-point
arithmetic (`docs/design.md` explains why the latter does not pay).
