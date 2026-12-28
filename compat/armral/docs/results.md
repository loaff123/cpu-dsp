# Verification results

All runs on the current tree (ArmRAL 26.10 NEON reference build, AArch64
under qemu-aarch64; x86 natively).

## Side-by-side harness (`compat_ref`, all families)

`docs/harness_results.txt` is the full output: 209 rows (one per function,
or per function and variant). Summary:

| Kind | Rows | Result |
|---|---:|---|
| bit-exact against ArmRAL | 96 | all pass (CRC, LDPC/polar/turbo/TBCC encoders, rate matching and recovery, int16 vector/matrix products, sequences, scrambling, modulation, demodulation, correlation, cs16 FIR, BFP, block scaling, mu-law, perm table, base graphs) |
| bit-exact against TS 38.212 model | 2 | pass 1500/1500 (LDPC rate matching / recovery; ArmRAL agrees in about half, see compatibility.md) |
| numeric against a double reference | 105 | all within 1.25x of ArmRAL's error or below the float floor; most more accurate |
| status codes | 1 | FFT plan creation: identical for all combinations the reference build supports |
| informational | 5 | solve outputs bit-identical with ArmRAL in 298/300 cases |

One numeric row (FFT 1-D c2r with UQ0.8 output, FP16 compute, checked
against double only) needed a looser floor for 8-bit unsigned output
quantisation; after that change all rows pass.

The FP16 FFT and DCT rows compare cpu-dsp with double only: the reference
ArmRAL build has no FP16 FFT (it returns ARMRAL_FP16_NOT_ENABLED).

Decoder error rates (`compat_ref fer=100`): equal or better at every
operating point, see performance.md.

## Golden vectors (`armral_compat_golden`, ctest)

21 groups of bit-exact functions, hashes generated from real ArmRAL:

| Build | Result |
|---|---|
| AArch64 NEON (qemu) | 21/21 |
| AArch64 scalar (`-DNR5G_NO_SIMD`, qemu) | 21/21 |
| x86-64 (SSE4.2 baseline) | 21/21 |
| x86-64 scalar (`-DNR5G_NO_SIMD`) | 21/21 |

## ArmRAL's own test suite against libarmral_compat

`tools/run_armral_tests.sh` builds each of ArmRAL's 97 tests with this
header and library (and ArmRAL's test-utility library) and runs it:
**91 pass, 6 fail**, all six for documented reasons:

| Test | Why it fails |
|---|---|
| `vec_dot_16_sme` | ArmRAL builds this test only with SME enabled; cpu-dsp, like ArmRAL without SME, returns ARMRAL_SME_NOT_ENABLED |
| `ldpc_decoding` | the "reference" sub-tests feed random LLRs to a C++ model of ArmRAL's own decoder and require identical bits (4576 of 16912 sub-runs differ); the decoding sub-tests on real codewords pass |
| `turbo_decoding`, `turbo_decoding_batch` | same: the `*-vs-Ref` sub-tests compare with a model of ArmRAL's decoder on random LLRs; all decode-and-check sub-tests pass |
| `ldpc_rate_matching`, `ldpc_rate_recovery` | the test's reference reproduces ArmRAL's limited-buffer and repetition behaviour (k0 = c Z (Ncb / N), wrap at N); cpu-dsp follows TS 38.212 (compatibility.md) |

The suite found three real differences, all fixed: polar frozen mask with
`k = 0` / `e < k + n_pc`, sub-channel interleaving with an empty `c`, and
turbo rate matching / recovery for stream lengths that are not `K + 4`.
