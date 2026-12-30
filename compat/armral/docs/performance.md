# Performance: cpu-dsp's ArmRAL API vs ArmRAL 26.10

## Method

`bench/compat_bench.c` calls every case through the ArmRAL API, once with
cpu-dsp (`armral_*`) and once with real ArmRAL 26.10 (NEON build, renamed
`ref_armral_*`), on identical inputs. `tools/mca_trace.py` runs it under
qemu-aarch64 with an instruction trace, cuts each library's dynamic
instruction stream at `marker()` calls, and gives that stream to llvm-mca
as one straight-line block:

- Cortex-A55: trace with `-cpu cortex-a55` (run-time dispatch picks the
  A55 kernels), `llvm-mca -mcpu=cortex-a55`;
- Cortex-A78 and Neoverse N1: trace with `-cpu neoverse-n1` (big-core
  kernels), `-mcpu=cortex-a78` and `-mcpu=neoverse-n1`. LLVM 21's
  cortex-a78 uses the Cortex-A57 scheduling model, so the Neoverse N1
  model (a close relative of the A78) is reported as a cross-check;
- Cortex-A55 "HwMachine": the same A55 instruction stream through
  `fec/tools/a55sched.py`'s HwMachine, the issue rules measured on real A55
  silicon (GitHub issue #9: no in-order write-back, LDR Q / STR Q next to
  ASIMD), with instruction kinds and latencies from a coarse classifier in
  `tools/mca_trace.py` and all accesses assumed aligned.

Caches and branch prediction are not modelled; cycles are for the work
of one call after a warm-up call (tables and plans already built).
Speedup = ArmRAL cycles / cpu-dsp cycles (> 1: cpu-dsp faster). Wall-clock
numbers on a real core come from `compat_bench time` (e.g. on GitHub's
Arm runner via `ci/arm64_compare.sh`); qemu timings are meaningless.

The A55 numbers are the primary target (in-order, one 128-bit NEON
pipe); cpu-fec's LDPC and turbo kernels include A55-scheduled assembly.

## Results per case (llvm-mca cycles per call)

| Family | Case | A55 cycles cpu-dsp / ArmRAL (llvm-mca) | A55 (mca) | A55 (HwMachine) | A78 (mca) | N1 (mca) |
|---|---|---:|---:|---:|---:|---:|
| CRC | crc_compute CRC24A 8448 bits | 733 / 928 | 1.27x | 1.10x | 0.92x | 1.00x |
| LDPC | ldpc_encode_block BG1 Z=384 | 14976 / 136487 | 9.11x | 7.83x | 7.43x | 7.77x |
| LDPC | ldpc_rate_matching E=25344 QPSK | 67605 / 872026 | 12.90x | 15.38x | 30.62x | 34.08x |
| LDPC | ldpc_rate_recovery E=25344 QPSK | 16295 / 469975 | 28.84x | 28.40x | 22.37x | 19.82x |
| LDPC | ldpc_decode_block BG2 Z=128, 2 iterations | 180609 / 416024 | 2.30x | 2.44x | 2.90x | 2.48x |
| Polar | polar_encode_block N=512 | 125 / 105 | 0.84x | 0.92x | 0.94x | 1.00x |
| Polar | polar_decode_block N=512 K=164 L=8 | 156097 / 155304 | 0.99x | 0.99x | 1.00x | 1.00x |
| Polar | polar_rate_matching N=512 E=432 i_bil | 28204 / 33380 | 1.18x | 1.10x | 0.98x | 1.26x |
| Polar | polar_rate_recovery N=512 E=432 i_bil | 9262 / 9260 | 1.00x | 0.94x | 1.00x | 1.00x |
| Turbo | turbo_encode_block K=6144 | 77750 / 195895 | 2.52x | 3.18x | 6.74x | 3.07x |
| Turbo | turbo_decode_block K=1024, 2 iterations | 144716 / 264692 | 1.83x | 2.09x | 4.42x | 2.48x |
| Turbo | turbo_rate_matching K=6144 E=18444 | 320996 / 1145633 | 3.57x | 4.31x | 5.28x | 3.84x |
| Turbo | turbo_rate_recovery K=6144 E=18444 | 1252428 / 1194117 | 0.95x | 1.77x | 2.86x | 1.66x |
| TBCC | tail_biting_conv_encode K=120 | 211 / 168 | 0.80x | 0.86x | 0.84x | 0.82x |
| TBCC | tail_biting_conv_decode K=120, 2 passes | 16053 / 245099 | 15.27x | 12.09x | 13.48x | 18.79x |
| Vector | cmplx_vecmul_i16 n=1024 | 5021 / 5019 | 1.00x | 1.00x | 1.00x | 1.00x |
| Vector | cmplx_vecdot_i16 n=1024 | 4547 / 7729 | 1.70x | 1.56x | 1.43x | 2.10x |
| Vector | cmplx_vecdot_i16_32bit n=1024 | 3396 / 3396 | 1.00x | 1.00x | 1.00x | 1.00x |
| Vector | cmplx_vecmul_f32 n=1024 | 7453 / 7451 | 1.00x | 1.00x | 1.00x | 1.00x |
| Vector | cmplx_vecdot_f32 n=1024 | 5215 / 5162 | 0.99x | 0.99x | 1.01x | 0.99x |
| Matrix | cmplx_mat_mult_4x4_f32 | 217 / 219 | 1.01x | 1.03x | 0.82x | 0.82x |
| Matrix | cmplx_matmul_f32 8x8x8 | 1439 / 1824 | 1.27x | 1.50x | 0.97x | 1.01x |
| Matrix | cmplx_matmul_f32 16x16x16 | 9476 / 12756 | 1.35x | 1.65x | 1.00x | 1.00x |
| Matrix | cmplx_matmul_i16 8x8x8 | 3369 / 3572 | 1.06x | 1.07x | 1.50x | 1.59x |
| Matrix | cmplx_matmul_i16_32bit 8x8x8 | 1043 / 1403 | 1.35x | 1.14x | 1.04x | 1.05x |
| Matrix | cmplx_matmul_aah_f32 4x64 | 1341 / 1372 | 1.02x | 1.00x | 1.00x | 1.20x |
| Matrix | cmplx_matmul_ahb_f32 4x16x64 | 8505 / 13926 | 1.64x | 1.64x | 1.07x | 1.37x |
| Matrix | cmplx_mat_vec_mult_batch_f32 12x4 4x4 | 2617 / 3392 | 1.30x | 1.48x | 1.23x | 1.16x |
| Matrix | cmplx_mat_vec_mult_batch_i16 12x4 4x4 | 5588 / 5564 | 1.00x | 1.00x | 1.00x | 1.00x |
| Inverse | hermitian_mat_inverse_f32 4x4 | 249 / 243 | 0.98x | 1.00x | 0.98x | 1.00x |
| Inverse | hermitian_mat_inverse_f32 8x8 | 1431 / 2097 | 1.47x | 1.44x | 1.14x | 1.00x |
| Inverse | hermitian_mat_inverse_f32 16x16 | 12391 / 15966 | 1.29x | 1.44x | 1.04x | 0.98x |
| Inverse | mat_inverse_f32 4x4 | 307 / 260 | 0.85x | 1.05x | 1.09x | 0.83x |
| Inverse | hermitian_mat_inverse_batch_f32 48x 4x4 | 5385 / 4460 | 0.83x | 1.08x | 1.00x | 1.00x |
| Inverse | pseudo_inverse_direct_f32 4x32 | 2649 / 2715 | 1.02x | 1.01x | 1.00x | 1.08x |
| Solve | solve_4x4_f32 96 subcarriers | 4051 / 3868 | 0.95x | 1.00x | 1.01x | 1.00x |
| SVD | svd_cf32 16x8 with vectors | 77630 / 93885 | 1.21x | 1.37x | 0.94x | 1.13x |
| Sequence | seq_generator 10000 bits | 1853 / 3880 | 2.09x | 1.76x | 3.26x | 2.47x |
| Sequence | scramble_code_block 10000 bits | 532 / 523 | 0.98x | 1.00x | 1.00x | 0.99x |
| Modem | modulation 256QAM 1200 symbols | 6122 / 6046 | 0.99x | 0.99x | 0.99x | 1.09x |
| Modem | demodulation 16QAM 1200 symbols | 4866 / 4856 | 1.00x | 1.07x | 1.08x | 1.06x |
| Correlation | corr_coeff_i16 n=1024 | 5835 / 5805 | 0.99x | 1.00x | 1.00x | 1.00x |
| FIR | fir_filter_cf32 1024 x 32 taps | 43550 / 106059 | 2.44x | 1.39x | 1.57x | 2.76x |
| FIR | fir_filter_cf32_decimate_2 1024 x 32 | 67675 / 50109 | 0.74x | 1.04x | 1.05x | 1.41x |
| FIR | fir_filter_cs16 1024 x 16 taps | 28287 / 28743 | 1.02x | 1.00x | 1.00x | 1.00x |
| Fronthaul | block_float_compr_9bit 273 PRB | 11199 / 14513 | 1.30x | 0.95x | 1.17x | 1.05x |
| Fronthaul | block_float_decompr_9bit 273 PRB | 5706 / 9849 | 1.73x | 1.34x | 0.89x | 1.54x |
| Fronthaul | block_float_compr_14bit 273 PRB | 11115 / 13332 | 1.20x | 0.96x | 1.31x | 1.12x |
| Fronthaul | mu_law_compr_8bit 273 PRB | 15779 / 21350 | 1.35x | 1.11x | 1.07x | 1.02x |
| Fronthaul | mu_law_decompr_8bit 273 PRB | 15669 / 18585 | 1.19x | 1.06x | 1.26x | 1.16x |
| Fronthaul | block_scaling_compr_8bit 273 PRB | 20222 / 19947 | 0.99x | 1.00x | 1.00x | 0.93x |
| FFT | fft_execute_cf32 n=1024 | 20517 / 36875 | 1.80x | 1.91x | 0.90x | 0.97x |
| FFT | fft_execute_cf32 n=1200 | 26704 / 48306 | 1.81x | 1.96x | 0.89x | 0.94x |
| FFT | fft_execute_cs16 n=2048 | 42520 / 94222 | 2.22x | 2.05x | 1.13x | 1.08x |
| FFT | fft_execute_cf32 n=4096 | 93662 / 167170 | 1.78x | 1.97x | 0.89x | 0.96x |

## Per family (geometric mean of the speedups)

| Family | cases | A55 (mca) | A55 (HwMachine) | A78 (mca) | N1 (mca) |
|---|---:|---:|---:|---:|---:|
| CRC | 1 | 1.27x | 1.10x | 0.92x | 1.00x |
| LDPC | 4 | 9.40x | 9.56x | 11.03x | 10.68x |
| Polar | 4 | 1.00x | 0.98x | 0.98x | 1.06x |
| Turbo | 4 | 1.99x | 2.67x | 4.60x | 2.64x |
| TBCC | 2 | 3.49x | 3.23x | 3.37x | 3.92x |
| Vector | 5 | 1.11x | 1.09x | 1.08x | 1.16x |
| Matrix | 9 | 1.20x | 1.25x | 1.05x | 1.11x |
| Inverse | 6 | 1.05x | 1.16x | 1.04x | 0.98x |
| Solve | 1 | 0.95x | 1.00x | 1.01x | 1.00x |
| SVD | 1 | 1.21x | 1.37x | 0.94x | 1.13x |
| Sequence | 2 | 1.43x | 1.33x | 1.80x | 1.56x |
| Modem | 2 | 0.99x | 1.03x | 1.03x | 1.08x |
| Correlation | 1 | 0.99x | 1.00x | 1.00x | 1.00x |
| FIR | 3 | 1.22x | 1.13x | 1.18x | 1.57x |
| Fronthaul | 6 | 1.27x | 1.06x | 1.11x | 1.12x |
| FFT | 4 | 1.89x | 1.98x | 0.95x | 0.99x |
| **all** | 55 | **1.50x** | **1.52x** | **1.47x** | **1.47x** |

From `mca_import.txt` (this release: the AArch64 build with the ArmRAL-derived
kernels listed below, against ArmRAL 26.10).

## Error rates of the decoders

Frames through the full ArmRAL API chain (encode, rate match, QPSK AWGN,
rate recovery, decode) with identical noise and LLRs for both libraries
(`compat_ref fer=N`); LLR = 4 * 2y / sigma^2. Es/N0 per QPSK component.

| Code | Es/N0 (dB) | FER cpu-dsp | FER ArmRAL |
|---|---:|---:|---:|
| LDPC BG1 Z=384 R=1/3 | -0.80 | 0.0100 | 0.2300 |
| LDPC BG1 Z=384 R=1/3 | -0.50 | 0.0000 | 0.0000 |
| LDPC BG1 Z=384 R=1/3 | -0.20 | 0.0000 | 0.0000 |
| LDPC BG1 Z=384 R=8/9 | 7.00 | 0.0000 | 0.0000 |
| LDPC BG1 Z=384 R=8/9 | 7.40 | 0.0000 | 0.0000 |
| LDPC BG1 Z=384 R=8/9 | 7.80 | 0.0000 | 0.0000 |
| LDPC BG2 Z=384 R=1/5 | -3.60 | 0.9200 | 1.0000 |
| LDPC BG2 Z=384 R=1/5 | -3.40 | 0.4300 | 1.0000 |
| LDPC BG2 Z=384 R=1/5 | -3.20 | 0.0200 | 0.6900 |
| LDPC BG2 Z=104 R=2/3 (filler) | 3.50 | 0.0000 | 0.0900 |
| LDPC BG2 Z=104 R=2/3 (filler) | 4.00 | 0.0000 | 0.0000 |
| LDPC BG2 Z=104 R=2/3 (filler) | 4.50 | 0.0000 | 0.0000 |
| polar K=56 (incl. CRC24) E=108 L=8 | -1.00 | 0.7300 | 0.7500 |
| polar K=56 (incl. CRC24) E=108 L=8 | 0.00 | 0.5100 | 0.5400 |
| polar K=56 (incl. CRC24) E=108 L=8 | 1.00 | 0.1700 | 0.1900 |
| polar K=164 E=432 L=8 | -1.50 | 0.6500 | 0.6500 |
| polar K=164 E=432 L=8 | -0.75 | 0.2500 | 0.2500 |
| polar K=164 E=432 L=8 | 0.00 | 0.0700 | 0.0700 |
| polar K=64 E=864 L=4 (repetition) | -6.00 | 0.0000 | 0.0000 |
| polar K=64 E=864 L=4 (repetition) | -5.00 | 0.0000 | 0.0000 |
| polar K=64 E=864 L=4 (repetition) | -4.00 | 0.0000 | 0.0000 |
| polar K=100 E=300 L=1 (SC) | 0.00 | 0.2200 | 0.2100 |
| polar K=100 E=300 L=1 (SC) | 1.00 | 0.0200 | 0.0200 |
| polar K=100 E=300 L=1 (SC) | 2.00 | 0.0100 | 0.0100 |
| turbo K=6144 R=1/3 | -1.40 | 0.4200 | 0.9600 |
| turbo K=6144 R=1/3 | -1.20 | 0.0100 | 0.4600 |
| turbo K=6144 R=1/3 | -1.00 | 0.0000 | 0.0300 |
| turbo K=1024 R=2/3 | 3.50 | 0.2400 | 0.4500 |
| turbo K=1024 R=2/3 | 4.00 | 0.0000 | 0.0000 |
| turbo K=1024 R=2/3 | 4.50 | 0.0000 | 0.0000 |
| turbo K=40 R=0.3 | -1.00 | 0.3000 | 0.2300 |
| turbo K=40 R=0.3 | 0.00 | 0.0200 | 0.0200 |
| turbo K=40 R=0.3 | 1.00 | 0.0000 | 0.0100 |
| TBCC K=40 (LTE DCI) | -2.00 | 0.3100 | 0.3200 |
| TBCC K=40 (LTE DCI) | -1.00 | 0.1200 | 0.0900 |
| TBCC K=40 (LTE DCI) | 0.00 | 0.0300 | 0.0200 |
| TBCC K=120 | -2.00 | 0.7500 | 0.7300 |
| TBCC K=120 | -1.00 | 0.3800 | 0.3600 |
| TBCC K=120 | 0.00 | 0.1000 | 0.1000 |
| TBCC K=512 | -1.00 | 0.7700 | 0.7900 |
| TBCC K=512 | -0.50 | 0.5700 | 0.5200 |
| TBCC K=512 | 0.00 | 0.2800 | 0.2800 |

100 frames per point; LDPC 10 iterations with CRC24B, turbo 8, polar CA-list (CRC24 picks among the L candidates), TBCC 4 passes. "Equivalent or better" holds at every point within two standard deviations of ArmRAL's error count; LDPC (cpu-fec's layered offset min-sum at full int8 range) is 0.2-0.3 dB ahead, turbo 0.2-0.4 dB ahead on long blocks, polar and TBCC equal.

## Kernels derived from ArmRAL (third_party/armral)

On AArch64 these functions call ArmRAL 26.10 code copied into
`third_party/armral` (built as internal objects, names `cpudsp_armral_*`),
for the core class and sizes given; everywhere else they run cpu-dsp's
code. Core class per call: cpu-fec's `fec_core_big()` (A55 set on in-order
cores, big set on A78 / Neoverse-N1 class cores).

| Function | Core class | Sizes |
|---|---|---|
| `armral_polar_encode_block` | all | n = 32..1024 |
| `armral_polar_decode_block` | all | all |
| `armral_polar_rate_recovery` | all | all |
| `armral_tail_biting_convolutional_encode_block` | all, with PMULL | k >= 16 |
| `armral_cmplx_vecmul_i16`, `_vecmul_f32`, `_vecdot_i16_32bit` | all | all |
| `armral_cmplx_vecdot_f32` | A55 | all |
| `armral_cmplx_matmul_f32` | big | m, n, k >= 16 |
| `armral_cmplx_matmul_i16` | A55 | all |
| `armral_cmplx_matmul_aah_f32` | all | m <= 4 |
| `armral_cmplx_mat_vec_mult_batch_i16` | all | all |
| `armral_cmplx_hermitian_mat_inverse_f32` | all | 4x4 |
| `armral_cmplx_hermitian_mat_inverse_batch_f32` | big | 4x4, num_mats % 4 == 0 |
| `armral_cmplx_pseudo_inverse_direct_f32` (and `_noalloc`) | all | min(m, n) <= 4 |
| `armral_solve_4x4_f32` | all | 4 subcarriers per G |
| `armral_modulation` | A55 | 256QAM |
| `armral_demodulation` | all | 16QAM |
| `armral_fir_filter_cs16` | A55 | all |
| `armral_block_scaling_compr_8bit` | all | all |

The polar decoder's output on AArch64 is therefore ArmRAL's (on other
targets cpu-fec's; both reach the FER above).

## Second pass (fable-compat2): inverses, mat-vec, solve, int16 GEMM, cs16 FIR

What changed:
- 4x4 and 8x8 single inverses are an in-place Gauss-Jordan held in NEON
  registers (rows as re/im planes, FMLA by lane, one scalar divide per
  pivot, no pivoting, as ArmRAL); 16x16 is Schur with 8x8 leaves. The
  Hermitian inverse is no longer symmetrised afterwards (Hermitian to
  rounding, like ArmRAL's).
- 4x4 batches on AArch64 use `src/matinv_a55.S`, generated by
  `tools/gen_matinv_a55.py`: four matrices per call (one per lane), the
  Schur closed form scheduled with `fec/tools/a55sched.py` under the measured A55
  rules; the Hermitian kernel skips X = Y^H and C21 = C12^H.
- Batched f32 mat-vec: four rows per pass, each A element one 64-bit load used
  by lane.
- Solve (one G per four subcarriers): G pairs used by lane, all layers'
  FMA chains at once.
- int16 32-bit GEMM: two rows by eight columns, eight saturating chains, A by
  lane. cs16 FIR: eight taps per block from three LD2 windows and EXT, taps
  by lane. Both are bit-exact with ArmRAL, as before.

Polar decoding was not looked at in this pass.
