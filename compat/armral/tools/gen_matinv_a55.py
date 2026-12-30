#!/usr/bin/env python3
"""Generate src/matinv_a55.S: four 4x4 complex inverses at once (one per
vector lane), scheduled for the Cortex-A55 with the repository's
fec/tools/a55sched.py under the issue rules measured on silicon (HwMachine;
GEN_MODEL=mca for llvm-mca's rules).

  void ac_inv4x4_x4_a55(const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst,
                        long stride);
  void ac_inv4x4h_x4_a55(...)   same, Hermitian input: X = Y^H and
                                C21 = C12^H are not computed

Element e (row-major, 0..15) of the four matrices is four consecutive
complex values at src + e * stride bytes (ArmRAL's batch layout, stride =
8 * num_mats), and likewise for dst. The arithmetic is the closed form of
matinv_kern.inc: the inverse by the Schur complement of the leading 2x2
block, 2x2 inverses by the adjugate with a reciprocal estimate and two
Newton steps.

The measured rules the schedule relies on: one q-form ASIMD op per cycle,
in the first issue slot; LDR Q blocks ASIMD issue for two cycles, so the
inputs load as 64-bit LDR D / LDR X + INS, which pair with the ASIMD ops,
and are de-interleaved with UZP1/UZP2 (re-interleaved with ZIP1/ZIP2
for the stores).

Usage: compat/armral/tools/gen_matinv_a55.py > compat/armral/src/matinv_a55.S
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'fec', 'tools'))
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
        re = s.acc('fmls', s.v3('fmul', x[1], y[1]), x[0], y[0])
        return (re, s.v2('fneg', s.acc('fmla', s.v3('fmul', x[0], y[1]), x[1], y[0])))

    def mul2(s, x, y, kind='mul', c=None):
        o = []
        ends = s.ends
        for i in range(2):
            for j in range(2):
                start = len(s.b.ops)
                a, b = x[2 * i], y[j]
                if kind == 'mul':
                    t = s.mul(a, b)
                    t = s.mac(t, x[2 * i + 1], y[2 + j])
                else:
                    acc = s.nmul(a, b) if c is None else s.msub(c[2 * i + j], a, b)
                    t = s.msub(acc, x[2 * i + 1], y[2 + j])
                # two output elements (four FMA chains) in flight: enough
                # for the 4-cycle latency at one q-form op per cycle
                if len(ends) >= 2:
                    for k in range(start, len(s.b.ops)):
                        if not s.b.ops[k].tied:
                            s.b.ops[k].after.add(ends[-2])
                ends.append(len(s.b.ops) - 1)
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

    def load(s, src, off):
        """one element: LDR D + LDR X + INS per 16-byte half, then UZP"""
        q = []
        for h in range(2):
            lo, th, d = s.name(), s.name('t'), s.name()
            o1 = s.op('ldr', 'ldr\td{d0n}, [{s0}, {s1}]', [lo], [src[2 * h], off], lat=4, ld=1)
            o2 = s.op('ldr', 'ldr\t{d0}, [{s0}, {s1}]', [th], [src[2 * h + 1], off], lat=3, ld=1)
            o1.after |= s.gate | s.prev
            o2.after |= s.gate | s.prev
            s.op('ins', 'ins\t{d0}.d[1], {s1}', [d], [lo, th], lat=2, alu=1, tied=True)
            q.append(d)
        r = (s.v3('uzp1', q[0], q[1]), s.v3('uzp2', q[0], q[1]))
        s.prev = {len(s.b.ops) - 2, len(s.b.ops) - 1}
        return r

    def store(s, c, addr):
        """ZIP back to complex pairs, two STR Q (ST2 needs consecutive
        registers, which the allocator does not give)"""
        for h, mn in enumerate(('zip1', 'zip2')):
            v = s.v3(mn, c[0], c[1])
            s.b.ops[-1].after |= s.gate
            s.op('str', 'str\tq{s0n}, [{s1}, #%d]' % (16 * h), [], [v, addr], lat=1, st=1)

    def deps(s, c):
        """indices of the ops defining the planes of c"""
        return {i for i, o in enumerate(s.b.ops) if set(o.dst) & set(c)}

    def here(s):
        return {len(s.b.ops) - 1}


def build(stage=True, herm=False):
    g = G()
    g.gate = set()
    g.prev = set()
    g.ends = []
    # element e at byte offset (4 i + j) stride: row offsets 4 i stride,
    # column offsets j stride; bases for the four 8-byte columns
    s4 = g.name('t')
    g.op('lsl', 'lsl\t{d0}, {s0}, #2', [s4], ['x2'], lat=1, alu=1)
    rowo = ['xzr', s4]
    for i in (2, 3):
        t = g.name('t')
        g.op('add', 'add\t{d0}, {s0}, {s1}', [t], [rowo[-1], s4], lat=1, alu=1)
        rowo.append(t)
    cols = ['xzr', 'x2']
    for j in (2, 3):
        t = g.name('t')
        g.op('add', 'add\t{d0}, {s0}, {s1}', [t], [cols[-1], 'x2'], lat=1, alu=1)
        cols.append(t)
    src = ['x0']
    for k in (8, 16, 24):
        t = g.name('t')
        g.op('add', 'add\t{d0}, {s0}, #%d' % k, [t], ['x0'], lat=1, alu=1)
        src.append(t)
    a = {}

    def off(e):
        t = g.name('t')
        o = g.op('add', 'add\t{d0}, {s0}, {s1}', [t], [rowo[e // 4], cols[e % 4]], lat=1, alu=1)
        o.after |= g.gate | g.prev
        return t

    def daddr(e):
        t = g.name('t')
        g.op('add', 'add\t{d0}, {s0}, {s1}', [t], ['x1', off(e)], lat=1, alu=1)
        return t

    def A(e):
        if e not in a:
            a[e] = g.load(src, off(e))
        return a[e]

    P = [A(0), A(1), A(4), A(5)]
    Pi = g.inv2(P)
    if stage:
        g.gate = set(range(len(g.b.ops)))
    Q = [A(2), A(3), A(6), A(7)]
    Y = g.mul2(Pi, Q)                    # P^-1 Q
    if stage:
        g.gate = set(range(len(g.b.ops)))
    R = [A(8), A(9), A(12), A(13)]
    if not herm:
        X = g.mul2(R, Pi)                # R P^-1
    spill = []

    def stash(blocks, base):
        for k, c in enumerate(blocks):
            for h in range(2):
                g.op('str', 'str\tq{s0n}, [sp, #%d]' % (base + 32 * k + 16 * h), ['SP'], [c[h]], lat=1, st=1)
                spill.append(len(g.b.ops) - 1)

    def unstash(base):
        before = set(range(len(g.b.ops)))
        r = []
        for k in range(4):
            c = []
            for h in range(2):
                d = g.name()
                o = g.op('ldr', 'ldr\tq{d0n}, [sp, #%d]' % (base + 32 * k + 16 * h), [d], ['SP'], lat=5, ld=1)
                o.after |= set(spill) | before
                c.append(d)
            r.append(tuple(c))
        return r

    def put(blocks, es):
        for c, e in zip(blocks, es):
            g.gate = g.deps(c) | g.prev
            g.store(c, daddr(e))
            g.prev = {len(g.b.ops) - 1, len(g.b.ops) - 3}     # both STR Q

    # P^-1 and C21 wait on the stack for the last block
    stash(Pi, 64)
    if stage:
        g.gate = set(range(len(g.b.ops)))
    S = [A(10), A(11), A(14), A(15)]
    Sc = g.mul2(R, Y, 'msub', S)         # S - R P^-1 Q
    Si = g.inv2(Sc)
    if herm:
        # Hermitian input: Si is Hermitian and C21 = C12^H; C11 = P^-1 +
        # Y Si Y^H = P^-1 - Y C21
        C12 = g.mul2(Y, Si, 'nmul')      # -P^-1 Q Si
        put(Si, (10, 11, 14, 15))
        put(C12, (2, 3, 6, 7))
        C21 = [(C12[2 * j + i][0], g.v2('fneg', C12[2 * j + i][1])) for i in range(2) for j in range(2)]
    else:
        C21 = g.mul2(Si, X, 'nmul')      # -Si R P^-1
        stash(C21, 192)
        put(C21, (8, 9, 12, 13))
        C12 = g.mul2(Y, Si, 'nmul')      # -P^-1 Q Si
        put(Si, (10, 11, 14, 15))
        put(C12, (2, 3, 6, 7))
    Pr = unstash(64)
    if herm:
        C11 = g.mul2(Y, C21, 'msub', Pr)
        put(C21, (8, 9, 12, 13))
    else:
        C11 = g.mul2(Y, unstash(192), 'msub', Pr)   # P^-1 + P^-1 Q Si R P^-1
    put(C11, (0, 1, 4, 5))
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


def gen(name, herm, rng):
    vpool = ['v%d' % r for r in range(32)]
    xpool = ['x%d' % r for r in range(3, 18)]
    # SP: the stack slots as a register, so the annealer keeps reloads
    # behind the spills (it tracks registers only)
    fixed = {'x0': 'x0', 'x1': 'x1', 'x2': 'x2', 'xzr': 'xzr', 'SP': 'sp'}
    best = None
    for t in range(TRIES):
        b = build(herm=herm)
        r = schedule(b, fixed, vpool, xpool, rng, jitter=0.0 if t < 4 else 4.0, fpfirst=t % 2 == 0)
        if r is None:
            continue
        out, m = r
        if best is None or m.t < best[0]:
            best = (m.t, out)
    if best is None:
        raise SystemExit('schedule failed (registers): ' + name)
    cost, out = improve(best[1], 1, rng, SEARCH * len(best[1]))
    sys.stderr.write('%s: list schedule %d, annealed %d cycles, %d instructions\n'
                     % (name, best[0], cost, len(out)))
    # the annealer only tracks registers: check the stack spill order
    body = [fmt(o, reg) for o, reg, _ in out]
    for i, ln in enumerate(body):
        if ln.startswith('\tldr\tq') and '[sp, #' in ln:
            slot = ln.split('[sp, #')[1]
            assert any(l2.startswith('\tstr\tq') and l2.endswith('[sp, #' + slot) for l2 in body[:i]), ln
    model = 'measured A55 rules' if HW else 'llvm-mca rules'
    what = 'Hermitian ' if herm else ''
    L = ['\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name,
         '\t.type\t%s, %%function' % name,
         '%s:\t// %d cycles per four %s4x4 inverses (%s)' % (name, cost, what, model),
         '\tstp\td8, d9, [sp, #-320]!', '\tstp\td10, d11, [sp, #16]',
         '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    L += body
    L += ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
          '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #320', '\tret',
          '\t.size\t%s, .-%s' % (name, name)]
    return L


def main():
    rng = random.Random(1)
    L = ['/* Generated by compat/armral/tools/gen_matinv_a55.py. Do not edit. */', '\t.text']
    L += gen('ac_inv4x4_x4_a55', False, rng)
    L += gen('ac_inv4x4h_x4_a55', True, rng)
    L.append('\t.section\t.note.GNU-stack,"",%progbits')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
