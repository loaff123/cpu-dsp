#!/usr/bin/env python3
"""Generate ofdm/src/gold_a55.S: the Gold-sequence loops (see gold.c) as
AArch64 assembly scheduled for the Cortex-A55 with cpu-fec's
fec/tools/a55sched.py (llvm-mca's rules: in-order write-back, one q-form ASIMD
op per cycle in the first issue slot, one load and one store per cycle).

  void ofdm_gold_<kind>_a55(uint64_t st[16], const uint8_t *in, uint8_t *out, long n4);

st is the generator window (x1[8], x2[8]); n4 >= 1 iterations of four
128-bit blocks (512 bits). Kinds:
  words   out <- c                      (LSB-first words)
  packed  out <- rbit(c)                (MSB-first bytes)
  mask    out <- 0x00/0xFF per bit      (512 bytes per iteration)
  bits    out <- 0/1 per bit
  pm1     out <- +1/-1 per bit
  scr     out <- (in ^ mask) & 1        (bit scrambling)
  llr     out <- (in ^ mask) - mask     (int8 LLR descrambling)

Under HwMachine there is no in-order write-back stall, but LDR Q holds the
load pipe for two cycles during which no ASIMD op issues, and STR Q does
not pair with ASIMD ops. The 16-byte input loads of scr/llr are therefore
split into LDR D + LDR X + INS (each pairs behind an ASIMD op for free);
the stores stay STR Q (STP Q costs two STR Q) and can pair with those
64-bit loads.

Rules this depends on that are not measured yet (cpu-dsp issue #11):
latencies of EXT, TBL, CMTST, RBIT (llvm-mca's 4, 4, 3, 4), the load-to-use
latency of LDR D / LDR X (taken as 4) and of INS (2), and that TBL, EXT,
CMTST and RBIT q-form issue like the measured EOR (one per cycle, first
slot). Buffers are assumed 8-byte aligned (unaligned 64-bit loads cost 2
more cycles).

Usage: python3 ofdm/tools/gen_gold_a55.py > ofdm/src/gold_a55.S
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fec', 'tools'))
import a55sched  # noqa: E402
from a55sched import Block, Op, finalize, fmt, improve, schedule, sim_cost  # noqa: E402

# GEN_MODEL=hw (default): HwMachine, the A55 issue rules measured on silicon
# (cpu-dsp issue #9); GEN_MODEL=mca: llvm-mca's A55 rules (in-order write-back).
HW = a55sched.HW = os.environ.get('GEN_MODEL', 'hw') == 'hw'

SEARCH = 120
WIN = ['v0', 'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7']     # x1 blocks 0-3, x2 blocks 0-3
IDX = ['v16', 'v17', 'v18', 'v19', 'v20', 'v21', 'v22', 'v23']
SEL, ONE = 'v24', 'v25'
TEMPS = ['v%d' % r for r in list(range(8, 16)) + list(range(26, 32))]


def vop(mn, f, d, s, lat):
    return Op(mn, f, d, s, lat=lat, fp=2)


def build(b, kind):
    uses = {}
    stores = []          # store op indices, in element order
    WINDOW = 3           # elements in flight: bounds register pressure

    def use(op, *vals):
        for v in vals:
            uses.setdefault(v, []).append(op)
    nbytes_in = {'scr': 512, 'llr': 512}.get(kind, 0)
    nbytes_out = {'words': 64, 'packed': 64}.get(kind, 512)
    for j in range(4):
        a1, b1 = 'X1_%d' % j, 'X1_%d' % ((j + 1) % 4)
        a2, b2 = 'X2_%d' % j, 'X2_%d' % ((j + 1) % 4)
        c = 'c%dv' % j
        b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [c], [a1, a2], 1))
        e = []
        for (src_a, src_b, imm, nm) in ((a1, b1, 8, 'e1'), (a1, b1, 2, 'e2'),
                                        (a2, b2, 8, 'e3'), (a2, b2, 6, 'e4'),
                                        (a2, b2, 4, 'e5'), (a2, b2, 2, 'e6')):
            v = '%s_%dv' % (nm, j)
            b.add(vop('ext', 'ext\t{d0}.16b, {s0}.16b, {s1}.16b, #%d' % imm, [v], [src_a, src_b], 4))
            e.append(v)
        o = b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [a1], [e[0], e[1]], 1))
        o.redef = a1
        t1, t2 = 'f1_%dv' % j, 'f2_%dv' % j
        b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [t1], [e[2], e[3]], 1))
        b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [t2], [e[4], e[5]], 1))
        o = b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [a2], [t1, t2], 1))
        o.redef = a2
        # consumers of c
        if kind in ('words', 'packed'):
            src = c
            if kind == 'packed':
                src = 'r%dv' % j
                b.add(Op('rbit', 'rbit\t{d0}.16b, {s0}.16b', [src], [c], lat=4, fp=2))
            o = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (16 * j), [], [src, 'OUT'], lat=1, st=1, ooo=True))
            use(o, 'OUT')
            continue
        for k in range(8):
            off = 128 * j + 16 * k
            r = 't%d_%dv' % (j, k)
            r = 'q%d_%dv' % (j, k)
            lim = set(stores[-WINDOW:-WINDOW + 1]) if len(stores) >= WINDOW else set()
            tb = b.add(vop('tbl', 'tbl\t{d0}.16b, {{{s0}.16b}}, {s1}.16b', [r], [c, 'R%d' % k], 4))
            tb.after |= lim
            m = 'm%d_%dv' % (j, k)
            b.add(vop('cmtst', 'cmtst\t{d0}.16b, {s0}.16b, {s1}.16b', [m], [r, 'SEL'], 3))
            res = m
            if kind == 'bits':
                res = 'o%d_%dv' % (j, k)
                b.add(vop('and', 'and\t{d0}.16b, {s0}.16b, {s1}.16b', [res], [m, 'ONE'], 1))
            elif kind == 'pm1':
                res = 'o%d_%dv' % (j, k)
                b.add(vop('orr', 'orr\t{d0}.16b, {s0}.16b, {s1}.16b', [res], [m, 'ONE'], 1))
            elif kind in ('scr', 'llr'):
                x = 'l%d_%dv' % (j, k)
                if HW:
                    xl, tx = 'k%d_%dv' % (j, k), 't%d_%d' % (j, k)
                    o = b.add(Op('ldr', 'ldr\td{d0n}, [{s0}, #%d]' % off, [xl], ['IN'], lat=4, ld=1))
                    o.after |= lim
                    use(o, 'IN')
                    o = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #%d]' % (off + 8), [tx], ['IN'], lat=4, ld=1))
                    o.after |= lim
                    use(o, 'IN')
                    o = b.add(Op('ins', 'ins\t{d0}.d[1], {s1}', [x], [xl, tx], lat=2))
                    o.tied = True
                else:
                    o = b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % off, [x], ['IN'], lat=3, ld=1))
                    o.after |= lim
                    use(o, 'IN')
                y = 'y%d_%dv' % (j, k)
                b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [y], [x, m], 1))
                res = 'o%d_%dv' % (j, k)
                if kind == 'scr':
                    b.add(vop('and', 'and\t{d0}.16b, {s0}.16b, {s1}.16b', [res], [y, 'ONE'], 1))
                else:
                    b.add(vop('sub', 'sub\t{d0}.16b, {s0}.16b, {s1}.16b', [res], [y, m], 2))
            o = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % off, [], [res, 'OUT'], lat=1, st=1, ooo=True))
            use(o, 'OUT')
            stores.append(len(b.ops) - 1)
    o = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % nbytes_out, ['OUT'], ['OUT'], lat=3, alu=1))
    o.redef = 'OUT'
    if nbytes_in:
        o = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % nbytes_in, ['IN'], ['IN'], lat=3, alu=1))
        o.redef = 'IN'
    return uses


def gen(kind, seed):
    fixed = {'OUT': 'x2', 'IN': 'x1', 'N': 'x3', 'nzcv': 'nzcv', 'SEL': SEL, 'ONE': ONE}
    for j in range(4):
        fixed['X1_%d' % j] = WIN[j]
        fixed['X2_%d' % j] = WIN[4 + j]
    for k in range(8):
        fixed['R%d' % k] = IDX[k]
    b = Block()
    u = build(b, kind)
    b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['N', 'nzcv'], ['N'], lat=3, alu=1))
    br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
    br.after = set(range(len(b.ops) - 1))
    finalize(b, u)
    rng = random.Random(seed)
    best = None
    for t in range(120):
        r = schedule(b, fixed, TEMPS, ['x%d' % r for r in range(9, 16)], rng,
                     jitter=0.0 if t < 10 else 3.0, fpfirst=t % 2 == 0)
        if r is None:
            continue
        out, m = r
        cost = sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                         for o, reg, _ in out], 3)
        if best is None or cost < best[0]:
            best = (cost, out)
    if best is None:
        raise RuntimeError('schedule failed: ' + kind)
    for _ in range(2):
        best = improve(best[1], 3, rng, SEARCH * len(best[1]))
    name = 'ofdm_gold_%s_a55' % kind
    nbits = 512
    L = ['\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name,
         '\t.type\t%s, %%function' % name,
         '%s:\t// %d cycles per %d bits (%s), %.3f per bit' % (
             name, best[0], nbits, 'HwMachine' if HW else 'llvm-mca rules', best[0] / nbits)]
    # callee-saved d8-d15 are used as temporaries
    L += ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
          '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    L += ['\tld1\t{v0.2d, v1.2d, v2.2d, v3.2d}, [x0], #64',
          '\tld1\t{v4.2d, v5.2d, v6.2d, v7.2d}, [x0]', '\tsub\tx0, x0, #64']
    if kind not in ('words', 'packed'):
        L += ['\tadrp\tx9, .Lgold_consts', '\tadd\tx9, x9, :lo12:.Lgold_consts', '\tld1\t{v16.16b, v17.16b, v18.16b, v19.16b}, [x9], #64',
              '\tld1\t{v20.16b, v21.16b, v22.16b, v23.16b}, [x9], #64',
              '\tld1\t{v24.16b}, [x9]', '\tmovi\tv25.16b, #1']
    L.append('1:')
    L += [fmt(o, reg) for o, reg, _ in best[1]]
    L += ['\tst1\t{v0.2d, v1.2d, v2.2d, v3.2d}, [x0], #64',
          '\tst1\t{v4.2d, v5.2d, v6.2d, v7.2d}, [x0]',
          '\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
          '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #64',
          '\tret', '\t.size\t%s, .-%s' % (name, name)]
    return L, best[0]


def main():
    out = ['// Generated by ofdm/tools/gen_gold_a55.py (%s). Do not edit.' % (
               'HwMachine: A55 issue rules measured on silicon' if HW else 'llvm-mca A55 rules'),
           '#if defined(__aarch64__)', '\t.text']
    costs = []
    for i, kind in enumerate(('words', 'packed', 'mask', 'bits', 'pm1', 'scr', 'llr')):
        L, c = gen(kind, 100 + i)
        out += L
        costs.append('%s %d' % (kind, c))
    out += ['\t.section\t.rodata', '\t.p2align\t4', '.Lgold_consts:']
    for k in range(8):
        out.append('\t.byte\t' + ', '.join([str(2 * k)] * 8 + [str(2 * k + 1)] * 8))
    out.append('\t.byte\t1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128')
    out += ['#endif', '#if defined(__linux__) && defined(__ELF__)',
            '\t.section\t.note.GNU-stack,"",%progbits', '#endif']
    print('\n'.join(out))
    sys.stderr.write('%s cycles per 512 bits: ' % ('HwMachine' if HW else 'llvm-mca rules') +
                     ', '.join(costs) + '\n')


if __name__ == '__main__':
    main()
