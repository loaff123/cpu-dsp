# libdsp_ofdm design notes

## Gold sequence

c(n) = x1(n + 1600) ^ x2(n + 1600) with two length-31 m-sequences. The
straightforward generator does 1 bit per step; ArmRAL does 64 bits per
step with three PMULLs per m-sequence (carry-less multiplications by the
recurrence). Here both m-sequences are kept as a 512-bit window and
advanced with a power of their characteristic polynomial:

    p1 = D^31 + D^3 + 1              p1^16 = D^496 + D^48 + 1
    p2 = D^31 + D^3 + D^2 + D + 1    p2^16 = D^496 + D^48 + D^32 + D^16 + 1

(squaring a GF(2) polynomial spreads its terms: p(D)^2 = p(D^2)). The
recurrences x1(m) = x1(m-448) ^ x1(m-496) and x2(m) = x2(m-448) ^
x2(m-464) ^ x2(m-480) ^ x2(m-496) have byte-aligned lags of more than 384
bits, so a new 128-bit block is

    x1' = EXT(A1, B1, #8) ^ EXT(A1, B1, #2)
    x2' = (EXT(A2, B2, #8) ^ EXT(A2, B2, #6)) ^ (EXT(A2, B2, #4) ^ EXT(A2, B2, #2))
    c   = A1 ^ A2

of the two oldest window blocks A, B: 11 NEON instructions per 128 bits,
and four consecutive blocks are independent (a block depends on blocks
four and three back). The first version used p^8 (lags 224..248, a
256-bit window): the same instruction count, but every block depended on
the previous one and the in-order A55 waited on EXT latency; p^16 removed
that.

Start: the window at n = 1600 is x1 (a constant table) and x2, which is
linear in c_init: 8 table lookups (one per c_init nibble) give 128 bits,
the scalar p^4 recurrence (EXTR on 64-bit words, lags 112..124) extends
them to 512. An offset s is a polynomial jump: a(D) = D^s mod p(D) by
square-and-multiply on 31-bit polynomials (squaring = bit spreading,
reduction by the sparse p), then x(1600+s+i) = sum_k a_k x(1600+k+i), a
XOR of shifted copies of the window. This is the matrix jump M^s in
polynomial form and costs about 1.7k cycles for any offset up to 2^64;
offsets below 4096 are reached by running the generator instead.

Consumers are fused per 128-bit block: packed bytes (RBIT), bit-per-byte
or masks (TBL replicates two bytes over 16 lanes, CMTST tests one bit per
lane), bit scrambling (EOR, AND), LLR descrambling ((llr ^ m) - m with
m = 0/-1), QPSK reference signals (DUP + CMTST + BSL per 4 floats or 8
int16).

## Cortex-A55 scheduling

The first version scheduled the A55 assembly against llvm-mca's A55 model,
in which register writes retire in program order (an EOR behind an EXT,
TBL or FMUL waits three cycles). Measurements on an i.MX 95 (issue #9)
showed that model is wrong; see "Measured A55 rules" below.

## Measured A55 rules

fec/tools/a55sched.py's `HwMachine` encodes the rules measured on silicon: no
in-order write-back stall; one q-form ASIMD op per cycle, first slot only;
LDR Q holds the load pipe for two cycles with no ASIMD issue; STR Q does
not pair with ASIMD (it pairs with a load or ALU op); STP Q costs two STR
Q; LDR D, LDR X and INS from a general register pair behind an ASIMD op
for free; q-form SSHR is a full op; MADD about 2 cycles.

What changed here:

- The Gold loops are regenerated against HwMachine
  (`GEN_MODEL=mca` gives the old rules). Their 16-byte inputs (bit
  scrambling, LLR descrambling) load as LDR D + LDR X + INS, placed behind
  ASIMD ops. HwMachine cycles per 512 bits, old schedule -> new: words
  48 -> 48, packed 56 -> 52, masks 143 -> 140, bits 189 -> 172, bit
  scrambling 270 -> 221, LLR descrambling 275 -> 225. LLR descrambling is
  at the HwMachine bound: 172 ASIMD ops plus 32 STR Q that cannot pair.
- Precoding got generated A55 kernels (tools/gen_precode_a55.py,
  src/precode_a55_asm.S) for groups of 4 and 2 ports, cf32 and cs16, with
  split loads behind the FMLA/SQRDMLAH chains; scheduled at the HwMachine
  bound for 4 ports (ASIMD ops + STR Q). HwMachine cycles per RE, before
  -> after: cf32 2x2 10.4 -> 7.9, 2x4 15.4 -> 12.2, 4x4 28.7 -> 22.2,
  4x8 57.3 -> 44.3; cs16 1x2 4.2 -> 2.6, 2x2 6.7 -> 4.1, 2x4 10.1 -> 5.7,
  4x4 14.4 -> 10.2, 4x8 28.8 -> 20.4. (llvm-mca's A55 model rates the new
  cs16 kernels slower, 12.2 -> 15.5 at 4x4: it charges the in-order
  write-back stall the hardware does not have.)
- Split loads in compiled C were tried and dropped: GCC emits LDR D,
  LDR X and INS back to back instead of behind ASIMD ops, and HwMachine
  rates that form slower (cf32 4x4 32.7 vs 28.7, FFT-bin scaling 3.99 vs
  3.48 cycles per bin). Compiled kernels keep LDR Q.
- Copies (grid runs, CP insertion) stay LDR Q / STR Q: under the measured
  rules a copy is load-bound at 8 bytes per cycle whichever form it takes
  (LDR Q holds the load pipe two cycles; two 64-bit loads cannot pair),
  and STR Q pairs behind LDR Q.
- cs16 precoding now uses one rounding convention everywhere (the weight
  is negated, sat(-b)); the C negated-x kernel and the scalar reference
  used sat(-xi), which differed only at -32768.

Rules the A55 kernels depend on that are not measured yet (asked for in
issue #11):

- latencies and issue of q-form EXT, TBL, CMTST, RBIT, REV64/REV32 (the
  Gold and precode kernels take llvm-mca's 4/4/3/4/2 and assume they issue
  like the measured EOR: one per cycle, first slot);
- FMUL/FMLA by element (latency 4 assumed, one per cycle) and whether
  they pair with LDR D / LDR X / INS like EOR does;
- SQRDMULH/SQRDMLAH by element and by vector (latency 4 assumed);
- load-to-use latency of LDR D and LDR X (4 assumed) and of INS (2);
- ST2 / LD2 on 64- and 32-bit elements (the DM-RS type 1 mapping) and
  DUP by lane + BSL (QPSK reference signals), which stay compiled C;
- the unaligned-access penalties: the generators assume 8-byte aligned
  buffers (an unaligned LDR D/X costs 2 more cycles, LDR Q 4).

## Resource-grid mapping

The plan classifies every RE of the allocation and compresses each
symbol into RUN / ALT / PER segments (see grid.c). With 273 PRB and DM-RS
type 1 a slot has about 14 segments per layer: one RUN per data symbol and
one ALT per DM-RS symbol. Execution is pure data movement with
single-register LDR/STR Q (glibc's memcpy uses LDP/STP Q, which the A55
issues as 6 load cycles), ST2/LD2 on 64-bit (cf32) or 32-bit (cs16)
elements for the alternating DM-RS type 1 pattern, and 16/32-byte
register copies for the type 2 periods. Reserved REs and PT-RS split
segments locally. The data stream is contiguous per layer in mapping
order, which is the order the equaliser and the demodulator use.

## Precoding

Separate per-layer and per-port buffers, interleaved complex samples.
For w = a + jb, w x = a x + b xs with xs = (-i0, r0, -i1, r1) =
REV64(x) with the real lanes negated. cf32: two FMLA by element per
(port, layer) and 2 REs; xs costs REV64 + EOR per layer vector and is
shared by all ports of a pass (up to 4 ports per pass). The first
version used LD2/ST2 to split re/im; both llvm-mca models charge those
to the FP pipes (the A78 model 4 FP cycles per LD2 .4s), which made it
2x slower. cs16: SQRDMLAH by element for a and by vector for
B = (-b, b, ...) on REV32(x) (one prep op per layer), Q15 with one
rounding per term; the scalar build reproduces it bit-exactly.

At 4x4 cf32 the kernel needs 16 FMLA per RE; LLVM's cortex-a78 model
issues one q-form FMLA per cycle (it uses the Cortex-A57-class model),
so 18 cycles per RE is at that model's bound. A real A78 has two 128-bit
FMA pipes, so expect about half on hardware.

## A55 vs A78

Run-time selection per core (src/tune.c). What each core runs:

| Kernel | A55 cores | Out-of-order cores |
|---|---|---|
| Gold loops | generated assembly (HwMachine) | compiled intrinsics (same p^16 window) |
| precode cf32, groups of 4 / 2 ports | generated assembly | `-mtune=cortex-a78` build |
| precode cf32, remaining port | `-mtune=cortex-a55` build | `-mtune=cortex-a78` build |
| precode cs16, groups of 4 / 2 ports | generated assembly | `-mtune=cortex-a78` build |
| everything else | the same compiled code | the same compiled code |

The compiled builds, rechecked under HwMachine on the A55 (cycles per RE,
A55 build / A78 build): cf32 1x2 7.40 / 8.40, 2x2 10.37 / 10.37, 4x4
28.69 / 29.69, 1x4 14.74 / 16.74; cs16 1x2 4.19 / 4.57, 4x4 14.95 /
14.45. The generated kernels now cover the cases where the choice
mattered. On the A78 model the two builds are within 1%.

## Not done (yet)

- DM-RS position tables (38.211 7.4.1.1.2-3/4, 6.4.1.1.3-3/4): the stack
  passes a symbol mask. The tables in the .docx are partly equation
  images; a generator needs hand-checked fallbacks.
- CSI-RS RE locations (Table 7.4.1.5.3-1): pass them as reserved REs;
  the sequence is `dsp_seq_qpsk_cf32` with `dsp_seq_cinit_csirs`.
- Windowing / time-domain filtering: left to the filter library.
- Low-PAPR type 2 (pi/2-BPSK) sequences, LTE PUSCH DM-RS group/sequence
  hopping and cyclic-shift hopping formulas (the base sequences are here).
- DVB-T2.
