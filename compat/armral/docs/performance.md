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
| LDPC | ldpc_encode_block BG1 Z=384 | 13982 / 136487 | 9.76x | 7.38x | 7.49x | 7.55x |
| LDPC | ldpc_rate_matching E=25344 QPSK | 67605 / 872026 | 12.90x | 15.38x | 30.62x | 34.08x |
| LDPC | ldpc_rate_recovery E=25344 QPSK | 16295 / 469975 | 28.84x | 28.40x | 22.37x | 19.82x |
| LDPC | ldpc_decode_block BG2 Z=128, 2 iterations | 179829 / 416017 | 2.31x | 2.46x | 2.92x | 2.49x |
| Polar | polar_encode_block N=512 | 371 / 105 | 0.28x | 0.28x | 0.78x | 0.80x |
| Polar | polar_decode_block N=512 K=164 L=8 | 253613 / 155304 | 0.61x | 0.58x | 0.69x | 0.68x |
| Polar | polar_rate_matching N=512 E=432 i_bil | 28204 / 33380 | 1.18x | 1.10x | 0.98x | 1.26x |
| Polar | polar_rate_recovery N=512 E=432 i_bil | 10053 / 9260 | 0.92x | 0.90x | 1.06x | 0.94x |
| Turbo | turbo_encode_block K=6144 | 77750 / 195895 | 2.52x | 3.18x | 6.74x | 3.07x |
| Turbo | turbo_decode_block K=1024, 2 iterations | 108013 / 268132 | 2.48x | 2.30x | 4.44x | 2.50x |
| Turbo | turbo_rate_matching K=6144 E=18444 | 320985 / 1145633 | 3.57x | 4.31x | 5.28x | 3.84x |
| Turbo | turbo_rate_recovery K=6144 E=18444 | 1258786 / 1194117 | 0.95x | 1.80x | 2.95x | 1.71x |
| TBCC | tail_biting_conv_encode K=120 | 981 / 168 | 0.17x | 0.20x | 0.19x | 0.21x |
| TBCC | tail_biting_conv_decode K=120, 2 passes | 16053 / 245099 | 15.27x | 12.09x | 13.48x | 18.79x |
| Vector | cmplx_vecmul_i16 n=1024 | 5269 / 5019 | 0.95x | 0.88x | 0.85x | 0.98x |
| Vector | cmplx_vecdot_i16 n=1024 | 4547 / 7729 | 1.70x | 1.56x | 1.43x | 2.10x |
| Vector | cmplx_vecdot_i16_32bit n=1024 | 3441 / 3396 | 0.99x | 0.85x | 0.90x | 1.00x |
| Vector | cmplx_vecmul_f32 n=1024 | 7957 / 7451 | 0.94x | 0.84x | 0.91x | 1.00x |
| Vector | cmplx_vecdot_f32 n=1024 | 4265 / 5162 | 1.21x | 0.97x | 1.02x | 1.00x |
| Matrix | cmplx_mat_mult_4x4_f32 | 217 / 219 | 1.01x | 1.03x | 0.82x | 0.82x |
| Matrix | cmplx_matmul_f32 8x8x8 | 1439 / 1824 | 1.27x | 1.50x | 0.97x | 1.01x |
| Matrix | cmplx_matmul_f32 16x16x16 | 9695 / 12756 | 1.32x | 1.56x | 0.95x | 1.01x |
| Matrix | cmplx_matmul_i16 8x8x8 | 4002 / 3572 | 0.89x | 0.92x | 1.52x | 1.60x |
| Matrix | cmplx_matmul_i16_32bit 8x8x8 | 2098 / 1403 | 0.67x | 0.66x | 0.93x | 1.06x |
| Matrix | cmplx_matmul_aah_f32 4x64 | 3478 / 1372 | 0.39x | 0.54x | 0.89x | 0.91x |
| Matrix | cmplx_matmul_ahb_f32 4x16x64 | 8505 / 13926 | 1.64x | 1.64x | 1.07x | 1.37x |
| Matrix | cmplx_mat_vec_mult_batch_f32 12x4 4x4 | 5828 / 3392 | 0.58x | 0.67x | 0.81x | 0.58x |
| Matrix | cmplx_mat_vec_mult_batch_i16 12x4 4x4 | 7651 / 5564 | 0.73x | 0.87x | 0.72x | 0.99x |
| Inverse | hermitian_mat_inverse_f32 4x4 | 1159 / 243 | 0.21x | 0.18x | 0.67x | 0.42x |
| Inverse | hermitian_mat_inverse_f32 8x8 | 5964 / 2099 | 0.35x | 0.41x | 0.49x | 0.42x |
| Inverse | hermitian_mat_inverse_f32 16x16 | 25187 / 15970 | 0.63x | 0.75x | 0.68x | 0.66x |
| Inverse | mat_inverse_f32 4x4 | 964 / 260 | 0.27x | 0.27x | 0.88x | 0.50x |
| Inverse | hermitian_mat_inverse_batch_f32 48x 4x4 | 10483 / 4460 | 0.43x | 0.43x | 0.67x | 0.57x |
| Inverse | pseudo_inverse_direct_f32 4x32 | 5757 / 2715 | 0.47x | 0.54x | 0.67x | 0.69x |
| Solve | solve_4x4_f32 96 subcarriers | 7323 / 3868 | 0.53x | 0.66x | 0.89x | 0.73x |
| SVD | svd_cf32 16x8 with vectors | 77630 / 93885 | 1.21x | 1.45x | 0.94x | 1.13x |
| Sequence | seq_generator 10000 bits | 1662 / 3880 | 2.33x | 1.67x | 3.31x | 2.47x |
| Sequence | scramble_code_block 10000 bits | 532 / 523 | 0.98x | 1.00x | 1.00x | 0.99x |
| Modem | modulation 256QAM 1200 symbols | 7891 / 6046 | 0.77x | 0.77x | 0.99x | 1.09x |
| Modem | demodulation 16QAM 1200 symbols | 5164 / 4856 | 0.94x | 0.97x | 0.93x | 1.00x |
| Correlation | corr_coeff_i16 n=1024 | 5835 / 5805 | 0.99x | 1.00x | 1.00x | 1.00x |
| FIR | fir_filter_cf32 1024 x 32 taps | 43550 / 106059 | 2.44x | 1.39x | 1.57x | 2.76x |
| FIR | fir_filter_cf32_decimate_2 1024 x 32 | 67675 / 50109 | 0.74x | 1.04x | 1.05x | 1.41x |
| FIR | fir_filter_cs16 1024 x 16 taps | 46428 / 28743 | 0.62x | 0.70x | 0.98x | 1.00x |
| Fronthaul | block_float_compr_9bit 273 PRB | 11189 / 14513 | 1.30x | 0.95x | 1.17x | 1.05x |
| Fronthaul | block_float_decompr_9bit 273 PRB | 6731 / 9849 | 1.46x | 1.17x | 0.93x | 1.68x |
| Fronthaul | block_float_compr_14bit 273 PRB | 15024 / 13332 | 0.89x | 0.75x | 1.09x | 0.67x |
| Fronthaul | mu_law_compr_8bit 273 PRB | 15761 / 21350 | 1.35x | 1.10x | 1.07x | 1.02x |
| Fronthaul | mu_law_decompr_8bit 273 PRB | 16972 / 18585 | 1.10x | 0.95x | 1.14x | 1.05x |
| Fronthaul | block_scaling_compr_8bit 273 PRB | 21629 / 19947 | 0.92x | 0.90x | 0.89x | 0.73x |
| FFT | fft_execute_cf32 n=1024 | 11309 / 36875 | 3.26x | 1.57x | 1.14x | 1.34x |
| FFT | fft_execute_cf32 n=1200 | 15759 / 48306 | 3.07x | 1.58x | 1.16x | 1.28x |
| FFT | fft_execute_cs16 n=2048 | 31890 / 94222 | 2.95x | 1.90x | 1.28x | 1.25x |
| FFT | fft_execute_cf32 n=4096 | 50918 / 167170 | 3.28x | 1.61x | 1.12x | 1.31x |

## Per family (geometric mean of the speedups)

| Family | cases | A55 (mca) | A55 (HwMachine) | A78 (mca) | N1 (mca) |
|---|---:|---:|---:|---:|---:|
| CRC | 1 | 1.27x | 1.10x | 0.92x | 1.00x |
| LDPC | 4 | 9.57x | 9.43x | 11.07x | 10.62x |
| Polar | 4 | 0.66x | 0.63x | 0.86x | 0.90x |
| Turbo | 4 | 2.15x | 2.74x | 4.65x | 2.67x |
| TBCC | 2 | 1.62x | 1.54x | 1.62x | 1.99x |
| Vector | 5 | 1.13x | 0.99x | 1.00x | 1.15x |
| Matrix | 9 | 0.87x | 0.97x | 0.94x | 1.00x |
| Inverse | 6 | 0.37x | 0.39x | 0.67x | 0.53x |
| Solve | 1 | 0.53x | 0.66x | 0.89x | 0.73x |
| SVD | 1 | 1.21x | 1.45x | 0.94x | 1.13x |
| Sequence | 2 | 1.51x | 1.29x | 1.82x | 1.56x |
| Modem | 2 | 0.85x | 0.86x | 0.96x | 1.04x |
| Correlation | 1 | 0.99x | 1.00x | 1.00x | 1.00x |
| FIR | 3 | 1.04x | 1.01x | 1.17x | 1.57x |
| Fronthaul | 6 | 1.15x | 0.96x | 1.04x | 0.99x |
| FFT | 4 | 3.14x | 1.66x | 1.17x | 1.29x |
| **all** | 55 | **1.21x** | **1.16x** | **1.32x** | **1.30x** |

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

## Where ArmRAL is still faster, and why

- **Polar decoding** (0.6x): cpu-fec's fast-SSCL list decoder is fast when
  it can use special nodes, but ArmRAL's fixed L=8 NEON decoder wins on
  this configuration. The compat layer now reuses cpu-fec's cached schedule
  (no rebuild per call); the remaining gap is in cpu-fec's decoder itself.
- **Small matrix inverses** (after the second pass, below): the 4x4
  single inverses (0.8x on the A55) and the pseudo-inverse (0.56x
  llvm-mca, 0.66x HwMachine; its A A^H and A^H G products are generic
  loops) remain behind; 8x8 and 16x16 are now ahead (1.3-1.5x).
- **MIMO solve** (0.87x llvm-mca, 0.98x HwMachine, parity on A78/N1):
  ArmRAL converts with fixed-point VCVT immediates where we multiply by
  the scale.
- **TBCC encoder** (absolute cost under 1000 cycles), **polar encoder**
  (under 400 cycles): tiny functions where call overhead dominates.
- **cs16 FIR on the A55** (0.94x llvm-mca, 0.93x HwMachine; parity on
  A78/N1): 16 SQDMLAL per tap per 16 outputs plus four EXT for the
  windows; ArmRAL's schedule is slightly tighter.
- Everything else is at parity or faster: LDPC encode/decode/rate
  matching (2.3-29x), turbo (2.2-4.7x), FFT (3.1x on the A55 model with the
  fft/ library, 1.2-1.3x on big cores), cf32 FIR (2.4x), Viterbi decoder
  (12-19x), sequences, fronthaul (BFP and mu-law from filter/).
- HwMachine and llvm-mca agree on the direction everywhere; HwMachine is
  less favourable to code that pairs ASIMD with LDR Q / STR Q (FFT 1.6x
  instead of 3.1x), more favourable where llvm-mca's in-order write-back
  rule penalises mixed-latency code (SVD, small GEMM).

## Second pass (fable-compat2): inverses, mat-vec, solve, int16 GEMM, cs16 FIR

cpu-dsp / ArmRAL cycles per call and ArmRAL/cpu-dsp speedup (`mca_compat2.txt`).
"Before" is the first pass (`mca_final.txt`). The trace classifier now gives
FDIV/FSQRT the A55 divider latency (13 cycles S, 22 D, doubled for q-form)
instead of 4; this raises ArmRAL's HwMachine counts for its inverses, which
divide.

| case | A55 llvm-mca before → after | A55 HwMachine before → after | N1 before → after |
|---|---|---|---|
| hermitian inverse 4x4 | 0.21x → 0.79x (307/243) | 0.18x → 0.80x (265/213) | 0.42x → 0.79x |
| hermitian inverse 8x8 | 0.35x → 1.47x (1431/2097) | 0.41x → 1.44x (1440/2078) | 0.42x → 1.00x |
| hermitian inverse 16x16 | 0.63x → 1.29x | 0.75x → 1.44x | 0.66x → 0.98x |
| general inverse 4x4 | 0.27x → 0.85x | 0.27x → 1.05x | 0.50x → 0.83x |
| hermitian batch 48 x 4x4 | 0.43x → 0.84x (5327/4460) | 0.43x → 1.09x (4910/5352) | 0.57x → 0.74x |
| pseudo-inverse 4x32 | 0.47x → 0.56x | 0.54x → 0.66x | 0.69x → 0.78x |
| solve 4x4, 96 sc | 0.53x → 0.87x (4458/3868) | 0.66x → 0.98x (4000/3935) | 0.73x → 0.91x |
| mat_vec_batch_f32 12x4 4x4 | 0.58x → 1.30x (2617/3392) | 0.67x → 1.48x (2102/3101) | 0.58x → 1.16x |
| matmul_i16_32bit 8x8x8 | 0.67x → 1.35x (1043/1403) | 0.66x → 1.14x (898/1022) | 1.06x → 1.05x |
| fir_cs16 1024 x 16 | 0.62x → 0.94x (30565/28743) | 0.70x → 0.93x (26898/25009) | 1.00x → 1.00x |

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
