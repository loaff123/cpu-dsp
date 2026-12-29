# FFT design notes

## Algorithm

Every transform is a Stockham autosort FFT (out of place between two work
buffers, natural order in and out, no bit reversal). A pass of radix r on
sub-transforms of length n_k = r m with stride s reads element
`q + s (p + m k)` and writes `q + s (r p + j)`:

```
y[q + s(r p + j)] = W_{n_k}^{p j} sum_k x[q + s(p + m k)] w_r^{j k}
```

Radices: a radix-4 first pass, then radix 4 (and 3, 5), and the largest
radix (8 for odd powers of two, else 4, 5 or 3) last, because the last
pass has no twiddles. The inverse transform swaps re and im on input and
output, so every kernel is a forward DFT.

Data live in split planes (all re, then all im) between passes, four
float or eight Q15 points per vector:

- **First pass**, vectorised over p: it reads the interleaved user input
  directly, its twiddles are vectors over p, and its four outputs per
  lane go to `y[4p + j]`: ST4 writes exactly that transposition for free.
- **Middle passes**, vectorised over q (s >= 4): one twiddle per p used by
  element (FMUL/FMLA by element, SQRDMULH by element). Q15 has eight
  lanes, so its s = 4 pass puts p and p+1 in the two vector halves (their
  inputs are contiguous) and regroups the outputs with 64-bit ZIPs.
- **Last pass**: ST2 interleaves into the user output (or converts to
  Q15).
- **n = 12** (one PRB) has its own in-register codelet (radix 4 over
  lanes, TRN/ZIP transpose, radix 3).
- Sizes whose first pass has fewer than four p groups to vectorise do not
  occur except n = 12; partial last groups of the first pass are
  recomputed overlapping (out of place, so harmless).

Q15: each radix-2 level halves (SRHADD for sums, SHSUB for differences:
the rounding of one and the truncation of the other partly cancel, 2 dB
better than SHADD) or saturates (SQADD/SQSUB). Complex multiplies are
SQRDMULH followed by SQRDMLAH/SQRDMLSH. Non-power-of-two cs16 runs the
float engine with the int16 conversion fused into the first and last
pass.

Real transforms run a complex FFT of n/2 points on the even/odd samples
and combine bins k and n/2-k (forward), or prepare the half-length
spectrum (inverse), four or eight k per vector with the mirrored block
reversed in registers.

## Cortex-A55 kernels (tools/gen_fft_a55.py, tools/a55gen.py)

The A55 is in order; compiler-scheduled NEON code leaves it idle while
loads and 4-cycle FP results arrive (the C radix-4 pass runs at 42
cycles per 16 points on the llvm-mca A55 model, against a resource bound
near 25). The generator describes one loop iteration as a DAG over SSA
values and modulo-schedules it against the rules found in llvm-mca's A55
timelines:

- two instructions per cycle, in order;
- an add-class ASIMD op (FADD/FSUB, all integer ASIMD ops including
  SQRDMULH, UZP/ZIP) leads its cycle, and two never pair; a float
  multiply (FMUL/FMLA by element) may follow any op;
- two multiply units, each held two cycles (FMUL vector-by-vector takes
  both);
- one load and one store pipe; LD2 holds the load pipe 4 cycles with a
  7-cycle result, ST2/ST4 hold the store pipe 4 cycles, STP q one;
- **register writes retire in program order**: an op issued d cycles
  after another must have latency >= theirs - d. That is why a 3-cycle
  LDR (immediate offset) or ADD cannot follow a 4-cycle FP op in its
  cycle, why post-indexed addressing stalls (the base write-back has
  latency 1), why the loop branch wants stores before it, and why LD2
  (7 cycles) blocks the FP stream: the first pass uses LDR pairs + UZP1/2
  instead.

Pointer increments are separate ALU ops placed by the scheduler; memory
ops around them get adjusted immediate offsets, and offset-less ones
(register offset, LD2/ST2/ST4) a pre-biased pointer. Lifetimes longer
than the initiation interval are handled by modulo variable expansion
(the loop body is emitted U times; the remainder runs straight-line
copies and the matching epilogue). Of the first feasible IIs and a few
priority seeds, the schedule llvm-mca rates best is kept.

| Kernel | cycles per iteration (llvm-mca A55) | points |
|---|---:|---:|
| f32 radix-4 first pass | 43 | 16 |
| f32 radix-4 middle, s = 4 | 28 | 16 |
| f32 radix-4 middle, s >= 16 (two groups) | 55 | 32 |
| f32 radix-4 last | 25 | 16 |
| f32 radix-8 last | 74 | 32 |
| f32 radix-3 middle, s = 4 / s >= 8 | 21 / 28 | 12 |
| f32 radix-5 middle, s = 4 / s >= 8 | 44 / 48 | 20 |
| f32 radix-3 / radix-5 last | 20 / 40 | 12 / 20 |
| Q15 radix-4 first pass (halving) | 45 | 32 |
| Q15 radix-4 middle, s = 4 (halving) | 45 | 32 |
| Q15 radix-4 middle, s >= 16 (two groups, halving) | 76 | 64 |
| Q15 radix-4 last (halving) | 32 | 32 |

The radix-3/5 butterflies load x[0] two more times so their multiply-add
chains can accumulate into fresh registers (an accumulating instruction
overwrites its addend; the allocator rejects one whose addend is still
needed). The mixed halving patterns of the Q15 engine, n = 12 and the
DSP_FFT_RADIX8 plans use NEON intrinsics; `-ffp-contract=off` keeps the
compiler from fusing multiply-adds that the assembly does not fuse.

## Rescheduled for the A55 as measured (2026-12-28)

Probe loops on a real Cortex-A55 (issue #9) showed that several llvm-mca
rules the generator relied on are wrong; `fec/tools/a55sched.py HwMachine`
implements the measured ones. `tools/a55gen.py` now schedules against
them by default (`GEN_MODEL=mca` for the old rules):

- no in-order write-back rule (so a 3-cycle load may follow a 4-cycle FP
  op in its cycle, and LD2's 7-cycle result no longer blocks what
  follows);
- one q-form ASIMD op per cycle, first slot only (confirmed);
- `ldr q` takes two cycles in which no ASIMD op issues: every 128-bit
  load is now `ldr d` + `ldr x` + `ins v.d[1], x`, which pair behind ASIMD
  ops (register-offset loads use a second base pointer, ptr + 8, with the
  same offset registers; the GPR temporaries are allocated like the
  vector values);
- `str q` never pairs with an ASIMD op and `stp q` costs two `str q`;
  multi-register stores and loads (ST2, ST4, LD2) count as one 128-bit
  access per register, as `sort/tools/hw_a55.py` does.

Kernel cycles per loop iteration, HwMachine (llvm-mca schedule -> HwMachine
schedule): radix-4 first pass 73 -> 58, s = 4 pass 57 -> 44, s >= 16 pass
(two groups) 104 -> 86, last radix-4 41.5 -> 32, last radix-8 100 -> 82,
radix-3 s = 4 51 -> 38, radix-5 s = 4 95 -> 74; Q15 first pass 70 -> 58,
s = 4 70-72 -> 57-58, s >= 16 104-105 -> 85-86, last 38-39 -> 32-33.

The split loads add instructions, which out-of-order cores pay for (the
cortex-a78 and neoverse-n1 models: 20-40% slower). So both sets are
generated, `fft_a55_*` (HwMachine) and `fft_big_*` (llvm-mca rules, LDR Q,
the previous kernels), with identical arithmetic, and `DSP_FFT_CORE_AUTO`
picks per call by the core the thread runs on (docs/api.md). Results are
bit-identical to the previous kernels for every type and size.

### Rules the A55 kernels depend on that are not measured yet (#11)

Taken from llvm-mca's cortex-a55 model:

- FP q-form ops (FADD, FSUB, FMUL and FMLA/FMLS by element and by vector):
  scheduled as ordinary q-form ASIMD ops, one per cycle in the first slot,
  latency 4 (llvm-mca also lets FMUL/FMLA pair behind another ASIMD op,
  which HwMachine does not assume). FMLA accumulator forwarding: none
  assumed.
- Q15 ops: SQRDMULH, SQRDMLAH, SQRDMLSH latency 4; SRHADD, SHSUB latency 2;
  SQADD, SQSUB latency 3.
- UZP1/UZP2 (first pass), ZIP1/ZIP2 on 64-bit lanes (Q15 s = 4 pass),
  TRN/ZIP in the 12-point codelet: q-form ASIMD ops, latency 4.
- ST2 and ST4 (last and first passes): as two or four `str q`.
- Latencies of `ldr d`, `ldr x` (3, 4 with a register offset) and of
  `ins v.d[1], x` (3).
- Alignment: the planes are 64-byte aligned; the first pass reads and the
  last pass writes the caller's buffers, assumed 8-byte (cs16 input:
  4-byte complex, so 8-byte aligned buffers) or 16-byte aligned. Unaligned
  buffers pay #9's penalties.

C kernels that were not rescheduled: radix-2 passes, Q15 passes with mixed
halving (odd shift), n = 12, the real-FFT pre/post-processing (uses
LD2/ST2), the radix-8 plans.

## Measuring

`tools/fft_mca.py` traces one transform between two `marker()` calls
under `qemu-aarch64 -cpu cortex-a55` (no SVE, so ArmRAL's run-time SVE
dispatch takes its NEON path), maps the executed PCs to instructions and
feeds that dynamic stream to llvm-mca (`-mcpu=cortex-a55`, `cortex-a78`,
`neoverse-n1`) as one straight-line block: an end-to-end model of one
transform without caches or branch mispredictions. The qemu log streams
through a FIFO; nothing large touches the disk. `tools/mca_tables.py`
produces docs/results.md; `bench/armral_fft.c` (built by
`bench/build_armral.sh`) holds ArmRAL's side and an accuracy comparison,
and also builds natively (e.g. on a GitHub Arm runner) for wall-clock
comparisons (`armral_fft speed`).
