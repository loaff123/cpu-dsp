#!/usr/bin/env python3
"""Generate src/matinv_a55.S: four 4x4 complex inverses at once (one per
vector lane), scheduled for the Cortex-A55 with the repository's
tools/a55sched.py under the issue rules measured on silicon (HwMachine;
GEN_MODEL=mca for llvm-mca's rules).

  void ac_inv4x4_x4_a55(const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst,
                        long stride);

Element e (row-major, 0..15) of the four matrices is four consecutive
complex values at src + e * stride bytes (ArmRAL's batch layout, stride =
8 * num_mats), and likewise for dst. The arithmetic is the closed form of
matinv_kern.inc: the inverse by the Schur complement of the leading 2x2
block, 2x2 inverses by the adjugate with a reciprocal estimate and two
Newton steps.

The measured rules the schedule relies on: one q-form ASIMD op per cycle,
in the first issue slot; LDR Q blocks ASIMD issue for two cycles, so the
inputs load as 64-bit LDR D / LDR X + INS, which pair with the ASIMD ops,
and are de-interleaved with UZP1/UZP2.

Usage: compat/armral/tools/gen_matinv_a55.py > compat/armral/src/matinv_a55.S
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools'))
import a55sched  # noqa: E402
from a55sched import Block, Op, finalize, fmt, improve, schedule  # noqa: E402

HW = a55sched.HW = os.environ.get('GEN_MODEL', 'hw') == 'hw'
SEARCH = int(os.environ.get('GEN_SEARCH', '400'))
TRIES = int(os.environ.get('GEN_TRIES', '60'))


class G:
    """Builds the block: complex values are (re, im) pairs of value names."""

    def __init__(s):
        s.b = Block()
        s.n = 0
        s.last = {}             # value -> index of the op that defined it

    def name(s, p='v'):
        s.n += 1
        return '%s%d' % (p, s.n)

    def op(s, *a, **k):
        tied = k.pop('tied', False)
        o = s.b.add(Op(*a, **k))
        o.tied = tied
        return o

    def v3(s, mn, a, b):
        d = s.name()
        s.op(mn, mn + '\t{d0}.4s, {s0}.4s, {s1}.4s', [d], [a, b], lat=4 if mn[0] == 'f' else 3, fp=2)
        return d

    def acc(s, mn, c, a, b):
        d = s.name()
        s.op(mn, mn + '\t{d0}.4s, {s1}.4s, {s2}.4s', [d], [c, a, b], lat=4, fp=2, tied=True)
        return d

    def v2(s, mn, a):
        d = s.name()
        s.op(mn, mn + '\t{d0}.4s, {s0}.4s', [d], [a], lat=4, fp=2)
        return d

    # complex arithmetic on (re, im) planes
    def mul(s, x, y):
        return (s.acc('fmls', s.v3('fmul', x[0], y[0]), x[1], y[1]),
                s.acc('fmla', s.v3('fmul', x[0], y[1]), x[1], y[0]))

    def mac(s, c, x, y):
        return (s.acc('fmls', s.acc('fmla', c[0], x[0], y[0]), x[1], y[1]),
                s.acc('fmla', s.acc('fmla', c[1], x[0], y[1]), x[1], y[0]))

    def msub(s, c, x, y):
        return (s.acc('fmla', s.acc('fmls', c[0], x[0], y[0]), x[1], y[1]),
                s.acc('fmls', s.acc('fmls', c[1], x[0], y[1]), x[1], y[0]))

    def zero(s):
        d = s.name()
        s.op('movi', 'movi\t{d0}.4s, #0', [d], [], lat=2, fp=2)
        return d

    def nmul(s, x, y):
        return s.msub((s.zero(), s.zero()), x, y)

    def mul2(s, x, y, kind='mul', c=None):
        o = []
        for i in range(2):
            for j in range(2):
                a, b = x[2 * i], y[j]
                if kind == 'mul':
                    t = s.mul(a, b)
                    t = s.mac(t, x[2 * i + 1], y[2 + j])
                else:
                    acc = s.nmul(a, b) if c is None else s.msub(c[2 * i + j], a, b)
                    t = s.msub(acc, x[2 * i + 1], y[2 + j])
                o.append(t)
        return o

    def inv2(s, a):
        det = s.msub(s.mul(a[0], a[3]), a[1], a[2])
        m = s.acc('fmla', s.v3('fmul', det[0], det[0]), det[1], det[1])
        e = s.v2('frecpe', m)
        for _ in range(2):
            e = s.v3('fmul', e, s.v3('frecps', m, e))
        r = (s.v3('fmul', det[0], e), s.v3('fmul', det[1], s.v2('fneg', e)))
        return [s.mul(a[3], r), s.nmul(a[1], r), s.nmul(a[2], r), s.mul(a[0], r)]

    def load(s, addr):
        """one element: LDR D + LDR X + INS per 16-byte half, then UZP"""
        q = []
        for h in range(2):
            lo, th, d = s.name(), s.name('t'), s.name()
            o1 = s.op('ldr', 'ldr\td{d0n}, [{s0}, #%d]' % (16 * h), [lo], [addr], lat=4, ld=1)
            o2 = s.op('ldr', 'ldr\t{d0}, [{s0}, #%d]' % (16 * h + 8), [th], [addr], lat=3, ld=1)
            o1.after |= s.gate
            o2.after |= s.gate
            s.op('ins', 'ins\t{d0}.d[1], {s1}', [d], [lo, th], lat=2, alu=1, tied=True)
            q.append(d)
        return (s.v3('uzp1', q[0], q[1]), s.v3('uzp2', q[0], q[1]))

    def store(s, c, addr):
        """ST2 of the planes (two store cycles, as the trace classifier counts it)"""
        s.op('st2', 'st2\t{{v{s0n}.4s, v{s1n}.4s}}, [{s2}]', [], [c[0], c[1], addr], lat=1, st=1)
        s.op('st2', '// (st2, second register)', [], [], lat=1, st=1).after.add(len(s.b.ops) - 2)

    def here(s):
        return {len(s.b.ops) - 1}


def build(stage=True):
    g = G()
    g.gate = set()
    # row bases src + 4 i stride, column offsets j stride
    s4 = g.name('t')
    g.op('lsl', 'lsl\t{d0}, {s0}, #2', [s4], ['x2'], lat=1, alu=1)
    rows, drows = ['x0'], ['x1']
    for i in range(1, 4):
        for base, lst in (('x0', rows), ('x1', drows)):
            t = g.name('t')
            g.op('add', 'add\t{d0}, {s0}, {s1}', [t], [lst[-1], s4], lat=1, alu=1)
            lst.append(t)
    cols = ['xzr', 'x2']
    for j in (2, 3):
        t = g.name('t')
        g.op('add', 'add\t{d0}, {s0}, {s1}', [t], [cols[-1], 'x2'], lat=1, alu=1)
        cols.append(t)
    a = {}

    def addr(base, e):
        t = g.name('t')
        g.op('add', 'add\t{d0}, {s0}, {s1}', [t], [base[e // 4], cols[e % 4]], lat=1, alu=1)
        return t

    def A(e):
        if e not in a:
            a[e] = g.load(addr(rows, e))
        return a[e]

    P = [A(0), A(1), A(4), A(5)]
    Pi = g.inv2(P)
    if stage:
        g.gate = g.here()
    R = [A(8), A(9), A(12), A(13)]
    X = g.mul2(R, Pi)                    # R P^-1
    if stage:
        g.gate = g.here()
    Q = [A(2), A(3), A(6), A(7)]
    Y = g.mul2(Pi, Q)                    # P^-1 Q
    S = [A(10), A(11), A(14), A(15)]
    Sc = g.mul2(X, Q, 'msub', S)         # S - R P^-1 Q
    Si = g.inv2(Sc)
    C12 = g.mul2(Y, Si, 'nmul')          # -P^-1 Q Si
    C21 = g.mul2(Si, X, 'nmul')          # -Si R P^-1
    C11 = g.mul2(C12, X, 'msub', Pi)     # P^-1 + P^-1 Q Si R P^-1
    out = {0: C11[0], 1: C11[1], 4: C11[2], 5: C11[3], 2: C12[0], 3: C12[1], 6: C12[2], 7: C12[3],
           8: C21[0], 9: C21[1], 12: C21[2], 13: C21[3], 10: Si[0], 11: Si[1], 14: Si[2], 15: Si[3]}
    for e in range(16):
        g.store(out[e], addr(drows, e))
    b = g.b
    # a destructive (tied) op overwrites its accumulator: every other reader
    # of that value goes first
    readers = {}
    for i, o in enumerate(b.ops):
        for v in o.src:
            readers.setdefault(v, []).append(i)
    for i, o in enumerate(b.ops):
        if o.tied:
            o.after |= {j for j in readers[o.src[0]] if j != i}
    finalize(b, {})
    return b


def main():
    rng = random.Random(1)
    vpool = ['v%d' % r for r in range(32)]
    xpool = ['x%d' % r for r in range(3, 18)]
    fixed = {'x0': 'x0', 'x1': 'x1', 'x2': 'x2', 'xzr': 'xzr'}
    best = None
    for t in range(TRIES):
        b = build()
        r = schedule(b, fixed, vpool, xpool, rng, jitter=0.0 if t < 4 else 4.0, fpfirst=t % 2 == 0)
        if r is None:
            continue
        out, m = r
        if best is None or m.t < best[0]:
            best = (m.t, out)
    if best is None:
        raise SystemExit('schedule failed (registers)')
    sys.stderr.write('list schedule: %d cycles\n' % best[0])
    cost, out = improve(best[1], 1, rng, SEARCH * len(best[1]))
    sys.stderr.write('annealed: %d cycles, %d instructions\n' % (cost, len(out)))
    model = 'measured A55 rules' if HW else 'llvm-mca rules'
    name = 'ac_inv4x4_x4_a55'
    L = ['/* Generated by compat/armral/tools/gen_matinv_a55.py. Do not edit. */',
         '\t.text', '\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name,
         '\t.type\t%s, %%function' % name,
         '%s:\t// %d cycles per four 4x4 inverses (%s)' % (name, cost, model),
         '\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
         '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    L += [fmt(o, reg) for o, reg, _ in out]
    L += ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
          '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #64', '\tret',
          '\t.size\t%s, .-%s' % (name, name), '\t.section\t.note.GNU-stack,"",%progbits']
    print('\n'.join(L))


if __name__ == '__main__':
    main()
