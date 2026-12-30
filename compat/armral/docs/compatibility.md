# Compatibility with ArmRAL 26.10: where results may differ

The compat layer is source- and link-compatible with ArmRAL 26.10: the same
183 functions, types, enumeration values, structure layouts and return codes
(`include/armral.h`, checked token by token against ArmRAL's header). This
page lists every place where a program can observe a difference, and why.
Everything not listed here is bit-exact with ArmRAL (see `inventory.md` and
the harness in `test/ref`).

## Deliberate: cpu-dsp follows the 3GPP specification

**LDPC rate matching and recovery (TS 38.212 5.4.2).** cpu-dsp implements the
standard; ArmRAL 26.10 deviates from it in four cases, all outside the
common configuration (no limited buffer, rv 0, no repetition with filler):

| Case | TS 38.212 (cpu-dsp) | ArmRAL 26.10 |
|---|---|---|
| limited buffer, `nref < N` | `Ncb = nref`, `k0 = floor(c Ncb / (n Z)) Z`, wrap at `Ncb` | `k0 = c Z (Ncb / N)` with integer division (0 when `Ncb < N`), wrap at `N` |
| repetition (`e > N - F`) with `rv > 0` | every visit of a position is combined | recovery overwrites the second visit, then doubles it |
| repetition with filler bits | combined | the first pass is partly overwritten |
| filler bits with `F % 8 == 0`, `e` reaching the end of the buffer | all parity bits selected | the last `(N - K + 2Z) % 8` parity bits are dropped |

The harness checks both libraries against an independent bit-by-bit model of
TS 38.212 5.4.2: cpu-dsp agrees in 1500/1500 random cases, ArmRAL in about
half (the cases above), and the two libraries are bit-exact on every case
where ArmRAL agrees with the model. A transmitter and receiver that both use
the same library interoperate either way; against third-party equipment,
the standard behaviour is the one that works.

Rate recovery keeps ArmRAL's buffer semantics: the first visit of a position
overwrites the destination, later visits add with saturation to
[-128, 127], untouched positions keep their previous value, filler positions
become +127.

**Polar frozen mask with `n_pc_wm = 1`.** TS 38.212 5.3.1.2 places the
row-weight parity bit at the minimum row weight among the `|Q_I| - n_PC = K`
most reliable indices of `Q_I`; ArmRAL searches `K + 1` indices. The masks
differ in about 1 % of random `(n, e, k)` with `n_pc_wm = 1` (14 of 1000 in
the harness), only in the position of that one parity bit. Decoding a
codeword with the mask of the library that encoded it works with either.

## Different algorithms: decoders

The decoders are cpu-fec's (LDPC layered offset min-sum on int8, polar
fast-SSCL list decoder, LTE max-log-MAP turbo decoder) and a new
wrap-around Viterbi decoder for the tail-biting convolutional code. Their
hard decisions are not bit-identical to ArmRAL's on noisy input; the harness
shows equal or lower frame error rates on identical frames
(`compat_ref fer=N`, docs/performance.md) and identical output on noiseless
input. Details that an application might notice:

- LDPC: input LLRs are used at full int8 range (ArmRAL clamps them to
  [-32, 32]); -128 is treated as -127. A requested CRC is checked once after
  decoding (ArmRAL can also check after every iteration with
  `ARMRAL_LDPC_CRC_EVERY_ITER`); decoding stops when the parity checks are
  satisfied. Return codes follow ArmRAL: `ARMRAL_SUCCESS` when the parity
  checks converged, otherwise `ARMRAL_FAIL` only if a requested CRC fails.
  `its_out` is the number of iterations cpu-fec used, which is usually
  smaller than ArmRAL's. `ARMRAL_LDPC_PARITY_CHECK_DISABLE` without a CRC
  runs exactly `its_max` iterations.
- Polar: on AArch64 `armral_polar_decode_block` runs the decoder copied
  from ArmRAL 26.10 (`third_party/armral`), so its output there is
  ArmRAL's; the notes below are for the other targets. The `l` candidates are cpu-fec's surviving paths in order of path
  metric; if fewer than `l` distinct paths exist the last one is repeated.
  Parity-check bits in the returned `u` are recomputed from the information
  bits (their correct values).
- Turbo: iterations stop when the hard decisions repeat (ArmRAL stops when
  they stop changing, the same criterion in effect). `perm_idxs` is
  accepted and ignored; `armral_turbo_perm_idx_init` still fills ArmRAL's
  table bit for bit.
- Tail-biting convolutional code: `iter_max` bounds the number of Viterbi
  passes over the circular trellis, as in ArmRAL.

## Floating point

Float results are numerically equivalent, not bit-identical: summation
order and FMA use differ. The harness compares both libraries with a
double-precision reference and requires cpu-dsp's relative error to be at
most 1.25 times ArmRAL's (or below a floor near float epsilon); in practice
cpu-dsp is as accurate or more accurate everywhere. float16 functions
compute in float32 and round once, so they are typically several times more
accurate than ArmRAL's float16 arithmetic. Hermitian inverses are
Hermitian to rounding (not symmetrised afterwards).

## FFT

- 2-D complex-to-complex plans use `n0` as the contiguous dimension, which is
  what ArmRAL 26.10 does (its header documents `n1`, and its real 2-D plans
  do use `n1`). cpu-dsp follows ArmRAL's behaviour so that programs keep
  working.
- Fixed-point compute types (`ARMRAL_FFT_COMPUTE_Q0_7`, `Q0_15`) are
  computed in float with the documented 1/n output scaling; results are
  more accurate than ArmRAL's per-stage fixed-point scaling.
- float16 plans are available whenever the compiler targets Armv8.2-A FP16
  arithmetic (the default `-mcpu=cortex-a55`); ArmRAL builds without it
  return `ARMRAL_FP16_NOT_ENABLED`, as does cpu-dsp in that case.
- The set of supported (direction, input, compute, output) combinations and
  the returned status codes are ArmRAL's.
- The DCT (`armral_dct_*_f16`) is DCT-II with ArmRAL's scaling
  (`y_0 = 2 sum x`); `armral_dct_print_plan_f16` prints cpu-dsp's plan.

## Memory and threads

- All functions are reentrant. The decoders keep per-thread contexts
  (allocated on the first call in a thread, freed when the thread exits);
  other functions use the caller's buffers or a per-thread scratch area that
  grows to the largest size used. After the first call per thread and
  configuration nothing is allocated.
- `*_noalloc` functions accept ArmRAL's documented workspace sizes. Where
  cpu-dsp needs memory of its own (decoder contexts) it still uses the
  per-thread area on first use, so "no allocation" holds from the second
  call on. The `*_buffer_size` functions return cpu-dsp's needs, which are
  not ArmRAL's numbers.
- FFT and DCT plans are allocated by the create functions, as in ArmRAL.

## Edge cases

- `armral_svd_cf32` leaves its input matrix unchanged (ArmRAL overwrites it
  with Householder reflectors) and accepts `n = 1` (ArmRAL 26.10 crashes).
- `armral_corr_coeff_i16` with `n = 0` returns `ARMRAL_ARGUMENT_ERROR`.
- Batched Hermitian inverses do not require `num_mats` to be a multiple of
  the matrix size.
- Functions that ArmRAL implements only for some sizes (matrix inverses
  2/3/4/8/16, pseudo-inverse 1/2/3/4/8/16, batched mat-vec batch sizes,
  solve `num_sc_per_g` of 1/4/6) return `ARMRAL_ARGUMENT_ERROR` for the
  others, as ArmRAL does.
- int16 arithmetic reproduces ArmRAL's saturation and rounding, including
  the order of saturating accumulations; the harness exercises full-scale
  inputs (-32768) for every int16 function.

## Header

`include/armral.h` includes `<arm_neon.h>` on Arm like ArmRAL's. Elsewhere it
defines `float32_t` and makes `armral_half` a `_Float16` (or a raw `uint16_t`
when the compiler has no half type), so programs build on x86 too.
`ARMRAL_COMPAT` is defined to 1 for programs that want to know.
