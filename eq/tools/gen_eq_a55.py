#!/usr/bin/env python3
"""Generate eq/src/eq_a55.S: the per-RE equalizer kernels (ZF and MMSE,
white noise, one channel matrix per RE) as AArch64 assembly scheduled for
the Cortex-A55 with eq/tools/eqsched.py, against llvm-mca's A55 rules
(in-order write-back, one q-form ASIMD op per cycle in the first issue
slot, one load and one store per cycle, LD2/ST2 holding their pipe four
cycles).

The arithmetic is exactly that of kern_re() in eq_mimo.c (same operations
in the same association), so the assembly and the C/NEON kernel give
bit-identical results; eq_test checks that. Each function

  void eq_a55_<nr>x<nl>_<zf|mmse>(const struct kargs *a, int nvec)

processes nvec RE vectors (4 REs each), nvec a positive multiple of the
kernel's U (vectors per loop iteration; eq_a55_tab[] lists U). The loop is
software pipelined where the registers allow: one iteration finishes the
solve and stores of vectors i while it loads the next U vectors and forms
their Gram matrix and matched filter.

Usage: eq/tools/gen_eq_a55.py > eq/src/eq_a55.S   (takes a few minutes)
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqsched import Block, Op, finalize, fmt, improve, schedule, sim_cost  # noqa: E402

# struct kargs offsets (checked by _Static_assert in eq_mimo.c)
OFF_Y, OFF_H, OFF_X, OFF_NV, OFF_S2 = 0, 64, 320, 352, 384
D_REL_BITS = 0x35800000      # 2^-20
D_ABS_BITS = 0x0DA24260      # 1e-30f
SEARCH = int(os.environ.get('EQ_SEARCH', '60000'))
import eqsched as _es  # noqa: E402
# q-register loads: 'dxi' = LDR D + LDR X + INS (measured rules), 'q' = LDR Q
QLOAD = os.environ.get('EQ_QLOAD', 'dxi' if _es.HW else 'q')
SET = 'a55' if _es.HW else 'lq'      # kernel set: eq_a55.S / eq_lq.S
PREFIX = 'eq_%s_' % SET
POLISH = int(os.environ.get('EQ_POLISH', '1500'))
STAGGER = float(os.environ.get('EQ_STAGGER', '0.4'))
ZSPLIT = int(os.environ.get('EQ_ZSPLIT', '0'))
CHV = 32        # RE vectors per chunk of the two-phase path (eq_mimo.c CHV)
CB = 16         # blocks of four channel groups per chunk of the grouped path (eq_mimo.c)
GBQ = os.environ.get('EQ_GBQ', '1') == '1'   # GB2: LDR Q for the L buffer (no GPR temporaries)
GBSTAG = float(os.environ.get('EQ_GBSTAG', '0.9'))   # W kernel: solve r after this share of r-1
GXI = os.environ.get('EQ_GXI', '1') == '1'   # interleaved apply (signed W pairs)
GSSTAG = float(os.environ.get('EQ_GSSTAG', '0.5'))   # shared-factor apply: vector overlap
GXSTAG = float(os.environ.get('EQ_GXSTAG', '0.9'))   # apply kernel: vector v after this share of v-1   # phase A: matched-filter layers in the Gram pass   # two-vector phase-B kernels   # llvm-mca-evaluated moves per kernel


def mca_cycles(lines, iters=10):
    """llvm-mca -mcpu=cortex-a55 cycles per pass of a loop body."""
    import subprocess
    import tempfile
    src = '.Lt:\n' + '\n'.join(l.replace('1b', '.Lt') for l in lines) + '\n'
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False) as f:
        f.write(src)
        fn = f.name
    try:
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=cortex-a55', '-iterations=%d' % iters,
                            '-resource-pressure=false', '-instruction-info=false', fn],
                           capture_output=True, text=True)
    finally:
        os.unlink(fn)
    import re as _re
    return int(_re.search(r'Total Cycles:\s+(\d+)', r.stdout).group(1)) / iters


def polish(out, rng, steps):
    """Hill climbing on the scheduled loop body with llvm-mca as the cost
    (the model in eqsched is close but not exact): move one instruction
    between its nearest physical-register dependences."""
    ins = [(o, reg) for o, reg, _ in out]

    def regs(x):
        o, reg = x
        return ({reg[v] for v in o.src if v in reg}, {reg[v] for v in o.dst if v in reg})

    def dep(a, b):
        sa, da = regs(a)
        sb, db = regs(b)
        return bool(da & sb or db & sa or da & db) or a[0].br or b[0].br

    def lines(l):
        return [fmt(o, reg) for o, reg in l]
    cost = mca_cycles(lines(ins))
    n = len(ins)
    for step in range(steps):
        i = rng.randrange(n)
        lo = i
        while lo > 0 and not dep(ins[lo - 1], ins[i]):
            lo -= 1
        hi = i
        while hi < n - 1 and not dep(ins[i], ins[hi + 1]):
            hi += 1
        if lo == hi:
            continue
        j = rng.randint(lo, hi)
        if j == i:
            continue
        new = list(ins)
        x = new.pop(i)
        new.insert(j, x)
        c = mca_cycles(lines(new))
        if c <= cost:
            ins, cost = new, c
    return cost, [(o, reg, 0) for o, reg in ins]

VEC3 = {'fmul', 'fadd', 'fsub', 'fmax', 'frecps', 'uzp1', 'uzp2', 'zip1', 'zip2'}


class Dag:
    """SSA dataflow of one kernel step, mirroring eq_mimo.c."""

    def __init__(s, prefix='q'):
        s.ops = []
        s.k = 0
        s.prefix = prefix

    def new(s):
        s.k += 1
        return '%s%d' % (s.prefix, s.k)

    def op(s, mn, srcs, **kw):
        d = s.new()
        s.ops.append(dict(mn=mn, dst=[d], src=list(srcs), **kw))
        return d

    def mul(s, a, b): return s.op('fmul', [a, b])
    def add(s, a, b): return s.op('fadd', [a, b])
    def sub(s, a, b): return s.op('fsub', [a, b])
    def max(s, a, b): return s.op('fmax', [a, b])
    def fma(s, c, a, b): return s.op('fmla', [c, a, b])
    def fms(s, c, a, b): return s.op('fmls', [c, a, b])

    def recip(s, d, steps):
        e = s.op('frecpe', [d])
        for _ in range(steps):
            e = s.mul(e, s.op('frecps', [d, e]))
        return e

    def mul_e(s, a, c): return s.op('fmul_e', [a, c])          # a * c[0]
    def fma_e(s, acc, a, c): return s.op('fmla_e', [acc, a, c])  # acc + a * c[0]
    def fms_e(s, acc, a, c): return s.op('fmls_e', [acc, a, c])

    def load(s, ptr, off):
        a = s.op('ldr', [ptr], off=off)
        b = s.op('ldr', [ptr], off=off + 16)
        return s.op('uzp1', [a, b]), s.op('uzp2', [a, b])

    def store(s, ptr, off, re, im):
        s.ops.append(dict(mn='st2x', dst=[], src=[re, im, ptr], off=off))

    def store1(s, ptr, off, v):
        s.ops.append(dict(mn='str', dst=[], src=[v, ptr], off=off))


# ---- the arithmetic of eq_mimo.c ------------------------------------------

def gram(g, NR, NL, hr, hi):
    ad, ar, ai = [None] * NL, {}, {}
    for i in range(NL):
        d = g.mul(hr[i], hr[i])
        d = g.fma(d, hi[i], hi[i])
        for r in range(1, NR):
            d = g.fma(d, hr[r * NL + i], hr[r * NL + i])
            d = g.fma(d, hi[r * NL + i], hi[r * NL + i])
        ad[i] = d
        for j in range(i):
            sr, si = g.mul(hr[i], hr[j]), g.mul(hr[i], hi[j])
            sr = g.fma(sr, hi[i], hi[j])
            si = g.fms(si, hi[i], hr[j])
            for r in range(1, NR):
                air, aii = hr[r * NL + i], hi[r * NL + i]
                ajr, aji = hr[r * NL + j], hi[r * NL + j]
                sr = g.fma(sr, air, ajr)
                sr = g.fma(sr, aii, aji)
                si = g.fma(si, air, aji)
                si = g.fms(si, aii, ajr)
            ar[i, j], ai[i, j] = sr, si
    return ad, ar, ai


def matched(g, NR, NL, hr, hi, yr, yi):
    zr, zi = [None] * NL, [None] * NL
    for l in range(NL):
        sr, si = g.mul(hr[l], yr[0]), g.mul(hr[l], yi[0])
        sr = g.fma(sr, hi[l], yi[0])
        si = g.fms(si, hi[l], yr[0])
        for r in range(1, NR):
            sr = g.fma(sr, hr[r * NL + l], yr[r])
            sr = g.fma(sr, hi[r * NL + l], yi[r])
            si = g.fma(si, hr[r * NL + l], yi[r])
            si = g.fms(si, hi[r * NL + l], yr[r])
        zr[l], zi[l] = sr, si
    return zr, zi


def ldl(g, NL, ad, ar, ai, C):
    lr, li, tr, ti, rd = {}, {}, {}, {}, [None] * NL
    for j in range(NL):
        fl = g.max(g.mul(ad[j], C['drel']), C['dabs'])   # before the chain consumes ad[j]
        dj = ad[j]
        for k in range(j):
            dj = g.fms(dj, lr[j, k], tr[j, k])
            dj = g.fms(dj, li[j, k], ti[j, k])
        dj = g.max(dj, fl)
        rd[j] = g.recip(dj, 2)
        for i in range(j + 1, NL):
            t_r, t_i = ar[i, j], ai[i, j]
            for k in range(j):
                t_r = g.fms(t_r, tr[i, k], lr[j, k])
                t_r = g.fms(t_r, ti[i, k], li[j, k])
                t_i = g.fms(t_i, ti[i, k], lr[j, k])
                t_i = g.fma(t_i, tr[i, k], li[j, k])
            tr[i, j], ti[i, j] = t_r, t_i
            lr[i, j], li[i, j] = g.mul(t_r, rd[j]), g.mul(t_i, rd[j])
    return lr, li, rd


def ldl_solve(g, NL, lr, li, rd, wr, wi):
    wr, wi = list(wr), list(wi)
    for i in range(1, NL):
        for k in range(i):
            wr[i] = g.fms(wr[i], lr[i, k], wr[k])
            wr[i] = g.fma(wr[i], li[i, k], wi[k])
            wi[i] = g.fms(wi[i], lr[i, k], wi[k])
            wi[i] = g.fms(wi[i], li[i, k], wr[k])
    for i in range(NL):
        wr[i], wi[i] = g.mul(wr[i], rd[i]), g.mul(wi[i], rd[i])
    for i in range(NL - 2, -1, -1):
        for k in range(i + 1, NL):
            wr[i] = g.fms(wr[i], lr[k, i], wr[k])
            wr[i] = g.fms(wr[i], li[k, i], wi[k])
            wi[i] = g.fms(wi[i], lr[k, i], wi[k])
            wi[i] = g.fma(wi[i], li[k, i], wr[k])
    return wr, wi


def ldl_diag(g, NL, lr, li, rd):
    nr, ni = {}, {}
    for j in range(NL):
        for i in range(j + 1, NL):
            mr, mi = lr[i, j], li[i, j]
            for k in range(j + 1, i):
                mr = g.fms(mr, lr[i, k], nr[k, j])
                mr = g.fma(mr, li[i, k], ni[k, j])
                mi = g.fms(mi, lr[i, k], ni[k, j])
                mi = g.fms(mi, li[i, k], nr[k, j])
            nr[i, j], ni[i, j] = mr, mi
    q = [None] * NL
    for i in range(NL):
        if i == NL - 1:
            q[i] = rd[i]
            break
        acc = None
        for k in range(i + 1, NL):
            m2 = g.fma(g.mul(nr[k, i], nr[k, i]), ni[k, i], ni[k, i])
            acc = g.mul(m2, rd[k]) if k == i + 1 else g.fma(acc, m2, rd[k])
        q[i] = g.add(acc, rd[i])
    return q


def stage_a(g, NR, NL, MMSE, C, u, U, reload=False):
    """Loads of vector u and its Gram matrix / matched filter. reload: load
    H a second time for the matched filter (fewer live registers)."""
    yr, yi, hr, hi = [], [], [None] * (NR * NL), [None] * (NR * NL)
    if reload:
        for k in range(NR * NL):
            hr[k], hi[k] = g.load('H%d' % k, 32 * u)
        ad, ar, ai = gram(g, NR, NL, hr, hi)       # first pass: H only
        h2r, h2i = [None] * (NR * NL), [None] * (NR * NL)
        for r in range(NR):
            a, b = g.load('Y%d' % r, 32 * u)
            yr.append(a)
            yi.append(b)
            for l in range(NL):
                h2r[r * NL + l], h2i[r * NL + l] = g.load('H%d' % (r * NL + l), 32 * u)
        zr, zi = matched(g, NR, NL, h2r, h2i, yr, yi)
        if MMSE:
            ad = [g.add(a, C['s2']) for a in ad]
        out = {}
        for l in range(NL):
            out['ad%d' % l], out['zr%d' % l], out['zi%d' % l] = ad[l], zr[l], zi[l]
        for (i, j), v in ar.items():
            out['ar%d%d' % (i, j)] = v
            out['ai%d%d' % (i, j)] = ai[i, j]
        return out
    for r in range(NR):
        a, b = g.load('Y%d' % r, 32 * u)
        yr.append(a)
        yi.append(b)
        for l in range(NL):
            hr[r * NL + l], hi[r * NL + l] = g.load('H%d' % (r * NL + l), 32 * u)
    zr, zi = matched(g, NR, NL, hr, hi, yr, yi)
    if NL == 1:
        gg = g.mul(hr[0], hr[0])
        gg = g.fma(gg, hi[0], hi[0])
        for r in range(1, NR):
            gg = g.fma(gg, hr[r], hr[r])
            gg = g.fma(gg, hi[r], hi[r])
        return {'g': gg, 'zr0': zr[0], 'zi0': zi[0]}
    ad, ar, ai = gram(g, NR, NL, hr, hi)
    if MMSE:
        ad = [g.add(a, C['s2']) for a in ad]
    out = {}
    for l in range(NL):
        out['ad%d' % l] = ad[l]
        out['zr%d' % l] = zr[l]
        out['zi%d' % l] = zi[l]
    for (i, j), v in ar.items():
        out['ar%d%d' % (i, j)] = v
        out['ai%d%d' % (i, j)] = ai[i, j]
    return out


def stage_b(g, NR, NL, MMSE, C, u, ins):
    if NL == 1:
        rd = g.recip(g.max(ins['g'], C['dabs']), 1)
        xr, xi = [g.mul(ins['zr0'], rd)], [g.mul(ins['zi0'], rd)]
        nv = [g.mul(C['s2'], rd)]
    else:
        ad = [ins['ad%d' % l] for l in range(NL)]
        ar = {(i, j): ins['ar%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        ai = {(i, j): ins['ai%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        lr, li, rd = ldl(g, NL, ad, ar, ai, C)
        xr, xi = ldl_solve(g, NL, lr, li, rd, [ins['zr%d' % l] for l in range(NL)],
                           [ins['zi%d' % l] for l in range(NL)])
        q = ldl_diag(g, NL, lr, li, rd)
        nv = [None] * NL
        for l in range(NL):
            if MMSE:
                mu = g.max(g.sub(C['one'], g.mul(C['s2'], q[l])), C['mufl'])
                inv = g.recip(mu, 1)
                xr[l], xi[l] = g.mul(xr[l], inv), g.mul(xi[l], inv)
                nv[l] = g.sub(inv, C['one'])
            else:
                nv[l] = g.mul(C['s2'], q[l])
    for l in range(NL):
        g.store('X%d' % l, 32 * u, xr[l], xi[l])
        g.store1('N%d' % l, 16 * u, nv[l])


# ---- lowering to scheduler ops ------------------------------------------------

FMT = {
    'fmul': 'fmul\t{d0}.4s, {s0}.4s, {s1}.4s', 'fadd': 'fadd\t{d0}.4s, {s0}.4s, {s1}.4s',
    'fsub': 'fsub\t{d0}.4s, {s0}.4s, {s1}.4s', 'fmax': 'fmax\t{d0}.4s, {s0}.4s, {s1}.4s',
    'frecps': 'frecps\t{d0}.4s, {s0}.4s, {s1}.4s', 'frecpe': 'frecpe\t{d0}.4s, {s0}.4s',
    'uzp1': 'uzp1\t{d0}.4s, {s0}.4s, {s1}.4s', 'uzp2': 'uzp2\t{d0}.4s, {s0}.4s, {s1}.4s',
    'zip1': 'zip1\t{d0}.4s, {s0}.4s, {s1}.4s', 'zip2': 'zip2\t{d0}.4s, {s0}.4s, {s1}.4s',
    'fmla': 'fmla\t{d0}.4s, {s1}.4s, {s2}.4s', 'fmls': 'fmls\t{d0}.4s, {s1}.4s, {s2}.4s',
    'mov': 'mov\t{d0}.16b, {s0}.16b',
}
LATV = {'uzp1': 2, 'uzp2': 2, 'zip1': 2, 'zip2': 2, 'mov': 1}
ACC = ('fmla', 'fmls', 'fmla_e', 'fmls_e')


def prepare(ops, fixed_in):
    """Resolve the destructive accumulators of FMLA/FMLS.

    A chain of FMLA/FMLS starting from a loop-carried (fixed) value runs in
    that fixed register (the values are renamed to it), if the fixed value's
    other readers come before the chain; otherwise the chain starts with a
    copy. Elsewhere the accumulator's other readers are ordered before the
    FMLA. Returns (ops, rename, order pairs)."""
    ops = [dict(o) for o in ops]
    readers = {}
    for i, o in enumerate(ops):
        for v in o['src']:
            readers.setdefault(v, []).append(i)
    prod = {d: i for i, o in enumerate(ops) for d in o['dst']}
    rename = {}
    out = []
    for i, o in enumerate(ops):
        if o['mn'] in ACC and o['src'][0] in fixed_in:
            root = o['src'][0]
            first = all(j < i for j in readers[root] if j != i) and root not in rename.values()
            if first:
                # follow the chain while each value has this op as only reader
                v, k = o['dst'][0], i
                rename[v] = root
                while True:
                    rs = readers.get(v, [])
                    nxt = [j for j in rs if ops[j]['mn'] in ACC and ops[j]['src'][0] == v]
                    if len(nxt) == 1 and len(rs) == 1:
                        v = ops[nxt[0]]['dst'][0]
                        rename[v] = root
                    else:
                        break
                # readers of the final value must not see a later redefinition
                fixed_in = fixed_in | {root}
            else:
                c = '%s_c%d' % (root, i)
                out.append(dict(mn='mov', dst=[c], src=[root]))
                o = dict(o)
                o['src'] = [c] + o['src'][1:]
        out.append(o)
    return out, rename


def tie_pairs(ops, rename):
    prod, readers = {}, {}
    for i, o in enumerate(ops):
        for d in o['dst']:
            prod[d] = i
        for v in o['src']:
            readers.setdefault(v, []).append(i)
    succ = {i: set() for i in range(len(ops))}
    for i, o in enumerate(ops):
        for v in o['src']:
            if v in prod:
                succ[prod[v]].add(i)
    extra = []
    for i, o in enumerate(ops):
        if o['mn'] not in ACC or o['dst'][0] in rename:
            continue
        acc = o['src'][0]
        others = [j for j in readers.get(acc, []) if j != i]
        if not others:
            continue
        seen, st = set(), [i]
        while st:
            k = st.pop()
            for n in succ[k]:
                if n not in seen:
                    seen.add(n)
                    st.append(n)
        for j in others:
            if j in seen:
                raise RuntimeError('accumulator %s needs a copy' % acc)
            extra.append((j, i))
    return extra


def use(uses_old, op, v):
    uses_old.setdefault(v, []).append(op)


def lower(ops, b, uses, rename, st2, steps, fixed_names):
    """Append the dag ops to block b. rename: SSA name -> fixed name."""
    nm = lambda v: rename.get(v, v)
    first = len(b.ops)
    idx = []            # block index of each dag op (its main instruction)
    prod = {}
    for o in ops:
        mn = o['mn']
        dst = [nm(v) for v in o['dst']]
        src = [nm(v) for v in o['src']]
        if mn in ('ldr', 'ldr1') and QLOAD == 'dxi':
            # measured A55 (#9): LDR D + LDR X + INS v.d[1] pair behind ASIMD
            # ops for free, where LDR Q blocks ASIMD issue for 2 cycles
            lo, t = dst[0] + '_lo', 't' + dst[0] + '_hi'
            a1 = b.add(Op('ldr', 'ldr\td{d0n}, [{s0}, #%d]' % o['off'], [lo], src, lat=3, ld=1))
            a1.p1 = True
            a2 = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #%d]' % (o['off'] + 8), [t], src, lat=3, ld=1))
            a2.p1 = True
            use(uses, a1, src[0])
            use(uses, a2, src[0])
            op = Op('ins', 'ins\t{d0}.d[1], {s1}', dst, [lo, t], lat=2)
            op.tied = True
        elif mn in ('ldr', 'ldr1', 'ldrq'):
            op = Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % o['off'], dst, src, lat=3, ld=1)
            if mn == 'ldrq':
                op.p1 = True
            op.p1 = True     # held back when registers run short (eqsched res)
        elif mn == 'str':
            op = Op('str', 'str\tq{s0n}, [{s1}, #%d]' % o['off'], [], src, lat=1, st=1, ooo=True)
        elif mn == 'st2x':
            re, im, p = src
            pr = prod.get(re)
            pi = prod.get(im)
            ok = st2 and pr is not None and pi is not None and pr.mn in ('fmul',) and \
                pi.mn in ('fmul',) and re not in fixed_names and im not in fixed_names
            if ok:
                pr.respair = (re, im)
                pi.after.add(b.ops.index(pr))
                if o['off']:
                    t = 'ta%d' % len(b.ops)
                    a = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % o['off'], [t], [p], lat=3, alu=1))
                    use(uses, a, p)
                    addr = t
                else:
                    addr = p
                op = Op('st2', 'st2\t{{{s0}.4s, {s1}.4s}}, [{s2}]', [], [re, im, addr], lat=5, st=4,
                        ooo=True)
            else:
                lo, hi = 'zl%d' % len(b.ops), 'zh%d' % len(b.ops)
                b.add(Op('zip1', FMT['zip1'], [lo], [re, im], lat=2, fp=2))
                b.add(Op('zip2', FMT['zip2'], [hi], [re, im], lat=2, fp=2))
                s1 = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % o['off'], [], [lo, p], lat=1, st=1,
                              ooo=True))
                use(uses, s1, p)
                op = Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (o['off'] + 16), [], [hi, p], lat=1, st=1,
                        ooo=True)
        elif mn == 'ldrs':
            op = Op('ldr', 'ldr\ts{d0n}, [{s0}, #%d]' % o['off'], dst, src, lat=3, ld=1)
            op.p1 = True
        elif mn == 'ld1r':
            t = 'tr%d' % len(b.ops)
            ad_ = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % o['off'], [t], src, lat=1, alu=1))
            use(uses, ad_, src[0])
            op = Op('ld1r', 'ld1r\t{{{d0}.4s}}, [{s0}]', dst, [t], lat=3, ld=1)
        elif mn == 'rev64':
            op = Op('rev64', 'rev64\t{d0}.4s, {s0}.4s', dst, src, lat=2, fp=2)
        elif mn == 'ld1r2':
            t = 'tr%d' % len(b.ops)
            ad_ = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % o['off'], [t], src, lat=1, alu=1))
            use(uses, ad_, src[0])
            op = Op('ld1r', 'ld1r\t{{{d0}.2d}}, [{s0}]', dst, [t], lat=3, ld=1)
            op.p1 = True
        elif mn == 'fneg':
            op = Op('fneg', 'fneg\t{d0}.4s, {s0}.4s', dst, src, lat=4, fp=2)
        elif mn == 'fmul_e':
            op = Op('fmul', 'fmul\t{d0}.4s, {s0}.4s, {s1}.s[0]', dst, src, lat=4, fp=2)
        elif mn in ('fmla_e', 'fmls_e'):
            op = Op(mn[:4], mn[:4] + '\t{d0}.4s, {s1}.4s, {s2}.s[0]', dst, src, lat=4, fp=2)
            op.tied = True
        elif mn in ACC:
            op = Op(mn, FMT[mn], dst, src, lat=4, fp=2)
            if dst[0] in fixed_names:
                op.redef = dst[0]
            else:
                op.tied = True
        else:
            op = Op(mn, FMT[mn], dst, src, lat=LATV.get(mn, 4), fp=2)
            if dst and dst[0] in fixed_names:
                op.redef = dst[0]
        b.add(op)
        idx.append(len(b.ops) - 1)
        for d in dst:
            prod[d] = op
        for v in src:
            use(uses, op, v)
    for p, step in steps:
        op = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % step, [p], [p], lat=3, alu=1))
        op.redef = p
        use(uses, op, p)
    return idx


def build_kernel(NR, NL, MMSE, U, piped, st2):
    C = {'s2': 'CS2', 'dabs': 'CABS', 'drel': 'CREL', 'one': 'CONE', 'mufl': 'CREL'}
    consts = set(C.values())

    ga = Dag('qa')
    outs = {}
    for u in range(U):
        o = stage_a(ga, NR, NL, MMSE, C, u, U)
        for k, v in o.items():
            outs['F%d_%s' % (u, k)] = v
    keys = sorted(outs)
    inmap = [{k.split('_', 1)[1]: k for k in keys if k.startswith('F%d_' % u)} for u in range(U)]
    # stage A: every output chain runs in its fixed register
    ren_a = {}
    prod = {d: o for o in ga.ops for d in o['dst']}
    nread = {}
    for o in ga.ops:
        for v in o['src']:
            nread[v] = nread.get(v, 0) + 1
    for name, v in outs.items():
        while True:
            ren_a[v] = name
            o = prod[v]
            if o['mn'] in ACC and nread.get(o['src'][0], 0) == 1:
                v = o['src'][0]
            else:
                break
    gb = Dag('qb')
    for u in range(U):
        stage_b(gb, NR, NL, MMSE, C, u, inmap[u])
    ops_b, ren_b = prepare(gb.ops, set(keys))
    gf = Dag('qf')
    for u in range(U):
        o = stage_a(gf, NR, NL, MMSE, C, u, U)
        stage_b(gf, NR, NL, MMSE, C, u, o)
    ystep = [('Y%d' % r, 32 * U) for r in range(NR)] + [('H%d' % k, 32 * U) for k in range(NR * NL)]
    xstep = [('X%d' % l, 32 * U) for l in range(NL)] + [('N%d' % l, 16 * U) for l in range(NL)]
    fixed_names = set(keys)

    def block(kind):
        b = Block()
        uses = {}
        parts = []
        if kind == 'flat':
            parts.append((gf.ops, {}, ystep + xstep))
        if kind in ('body', 'epi'):
            parts.append((ops_b, ren_b, xstep))
        if kind in ('pro', 'body'):
            parts.append((ga.ops, ren_a, ystep))
        for ops, ren, steps in parts:
            idx = lower(ops, b, uses, ren, st2, steps, fixed_names)
            for j, i in tie_pairs(ops, ren):
                b.ops[idx[i]].after.add(idx[j])
        if kind in ('body', 'flat'):
            b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['CNT', 'nzcv'], ['CNT'], lat=3, alu=1))
            br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
            br.after = set(range(len(b.ops) - 1))
        finalize(b, uses)
        return b

    return block, keys


def phase_keys(NL):
    """Buffer layout between the phases, q registers per RE vector (the C
    phase A in eq_mimo.c writes the same): diagonal, strictly lower real
    parts row by row, imaginary parts, z real, z imaginary."""
    low = [(i, j) for i in range(NL) for j in range(i)]
    return (['ad%d' % l for l in range(NL)] + ['ar%d%d' % ij for ij in low] +
            ['ai%d%d' % ij for ij in low] + ['zr%d' % l for l in range(NL)] + ['zi%d' % l for l in range(NL)])


def planar_np(NR, NL):
    """q registers per RE vector in the planar buffer of phase A1: y_r re, im
    (2r, 2r + 1), then h_k re, im (2 NR + 2k, + 1), k = r * NL + l."""
    return 2 * NR * (NL + 1)


def stage_a1(g, NR, NL, MMSE, C, u, direct=False, mf=True, hstore=None):
    """Gram matrix and matched filter from planar (deinterleaved) inputs,
    streamed antenna by antenna: pass 1 updates all Gram accumulators
    (NL^2 vectors) from one antenna row of H at a time, pass 2 the matched
    filter (H reloaded with y). The loads of row r + 1 wait for those of
    row r (dag 'after'), which bounds the live set. Each accumulation chain
    is the one gram()/matched() compute: bit-identical to the C phase A."""
    NP = planar_np(NR, NL)
    hre = lambda r, l: 2 * NR + 2 * (r * NL + l)

    mark = [None]

    def row(planes):
        # this row's loads wait until two thirds of the previous row's
        # arithmetic has issued (at most about one row of loads in flight)
        if mark[0] is not None:
            lo, hi_ = mark[0], len(g.ops)
            dep = list(range(lo, lo + 2 * (hi_ - lo) // 3))
        else:
            dep = []
        start = len(g.ops)
        if direct:
            # interleaved inputs: plane q -> (stream, re/im), loaded in pairs
            vals = []
            for q in planes[::2]:
                st = 'Y%d' % (q // 2) if q < 2 * NR else 'H%d' % ((q - 2 * NR) // 2)
                vals += list(g.load(st, 32 * u))
        else:
            vals = [g.op('ldr1', ['P'], off=16 * (u * NP + q)) for q in planes]
        for i in range(start, len(g.ops)):
            g.ops[i]['after'] = dep
        mark[0] = len(g.ops)
        return vals

    ad, ar, ai = [None] * NL, {}, {}
    zr, zi = [None] * NL, [None] * NL
    Z1 = min(ZSPLIT, NL) if mf else 0   # matched filter of layers 0..Z1-1 in the Gram pass

    def zacc(l, r, hr, hi, yr, yi):
        if r == 0:
            sr, si = g.mul(hr, yr), g.mul(hr, yi)
            zr[l] = g.fma(sr, hi, yi)
            zi[l] = g.fms(si, hi, yr)
        else:
            zr[l] = g.fma(zr[l], hr, yr)
            zr[l] = g.fma(zr[l], hi, yi)
            zi[l] = g.fma(zi[l], hr, yi)
            zi[l] = g.fms(zi[l], hi, yr)

    for r in range(NR):
        v = row(([2 * r, 2 * r + 1] if Z1 else []) + [q for l in range(NL) for q in (hre(r, l), hre(r, l) + 1)])
        o = 2 if Z1 else 0
        hr = [v[o + 2 * l] for l in range(NL)]
        hi = [v[o + 2 * l + 1] for l in range(NL)]
        if hstore:   # GAH: the planes of H for the shared-factor apply
            for l in range(NL):
                k = r * NL + l
                g.ops.append(dict(mn='str', dst=[], src=[hr[l], 'P'], off=16 * (u * hstore + 2 * k)))
                g.ops.append(dict(mn='str', dst=[], src=[hi[l], 'P'], off=16 * (u * hstore + 2 * k + 1)))
        for i in range(NL):
            if r == 0:
                d = g.mul(hr[i], hr[i])
                ad[i] = g.fma(d, hi[i], hi[i])
            else:
                ad[i] = g.fma(ad[i], hr[i], hr[i])
                ad[i] = g.fma(ad[i], hi[i], hi[i])
            for j in range(i):
                if r == 0:
                    sr, si = g.mul(hr[i], hr[j]), g.mul(hr[i], hi[j])
                    ar[i, j] = g.fma(sr, hi[i], hi[j])
                    ai[i, j] = g.fms(si, hi[i], hr[j])
                else:
                    ar[i, j] = g.fma(ar[i, j], hr[i], hr[j])
                    ar[i, j] = g.fma(ar[i, j], hi[i], hi[j])
                    ai[i, j] = g.fma(ai[i, j], hr[i], hi[j])
                    ai[i, j] = g.fms(ai[i, j], hi[i], hr[j])
        for l in range(Z1):
            zacc(l, r, hr[l], hi[l], v[0], v[1])
    for r in range(NR):
        if Z1 >= NL or not mf:
            break
        v = row([2 * r, 2 * r + 1] + [q for l in range(Z1, NL) for q in (hre(r, l), hre(r, l) + 1)])
        for k, l in enumerate(range(Z1, NL)):
            zacc(l, r, v[2 + 2 * k], v[3 + 2 * k], v[0], v[1])
    out = {}
    for l in range(NL):
        out['ad%d' % l] = g.add(ad[l], C['s2']) if MMSE else ad[l]
        if mf:
            out['zr%d' % l], out['zi%d' % l] = zr[l], zi[l]
    for (i, j), v in ar.items():
        out['ar%d%d' % (i, j)], out['ai%d%d' % (i, j)] = v, ai[i, j]
    return out


class LazyLoads(dict):
    """Phase-B inputs loaded at their first use: the load op is created where
    the dataflow first needs it and may move at most LEAD ops earlier, so
    the scheduler cannot hoist all inputs and run out of registers."""
    LEAD = 12

    def __init__(s, g, keys, u, NA, ptr='B', q=False):
        super().__init__()
        s.g, s.idx, s.u, s.NA, s.ptr, s.q = g, {k: i for i, k in enumerate(keys)}, u, NA, ptr, q

    def __missing__(s, name):
        g = s.g
        here = len(g.ops)
        v = g.op('ldrq' if s.q else 'ldr1', [s.ptr], off=16 * (s.u * s.NA + s.idx[name]))
        if here - s.LEAD > 0:
            g.ops[-1]['after'] = list(g.ops[-1].get('after', [])) + [here - s.LEAD]
        s[name] = v
        return v


def phase_l_keys(NL):
    """B1 -> B2 intermediate (after the chunk's input region): l_ij re, im
    (i > j, row by row) and the pivot reciprocals rd_j."""
    low = [(i, j) for i in range(NL) for j in range(i)]
    return ['lr%d%d' % ij for ij in low] + ['li%d%d' % ij for ij in low] + ['rd%d' % j for j in range(NL)]


def gram_keys(NL):
    low = [(i, j) for i in range(NL) for j in range(i)]
    return ['ad%d' % l for l in range(NL)] + ['ar%d%d' % ij for ij in low] + ['ai%d%d' % ij for ij in low]


def w_keys(NR, NL):
    """W buffer of a block (one q register = four groups): wr(l, r), wi(l, r),
    nvar(l), then for each (l, r) two q registers of signed pairs
    (-wi_g, wi_g) for groups 0, 1 and 2, 3 (the interleaved apply loads one
    pair with LD1R {v.2d})."""
    return (['wr%d%d' % (l, r) for l in range(NL) for r in range(NR)] +
            ['wi%d%d' % (l, r) for l in range(NL) for r in range(NR)] + ['nv%d' % l for l in range(NL)] +
            ['p%d%d_%d' % (l, r, h) for l in range(NL) for r in range(NR) for h in (0, 1)])


def store_pairs(g, NR, NL, u, wi_vals, WK):
    """(-wi, wi) pairs of each W coefficient vector."""
    K = len(WK)
    for (l, r), wi_ in wi_vals.items():
        n = g.op('fneg', [wi_])
        for h, z in ((0, 'zip1'), (1, 'zip2')):
            p_ = g.op(z, [n, wi_])
            g.ops.append(dict(mn='str', dst=[], src=[p_, 'W'], off=16 * (u * K + WK.index('p%d%d_%d' % (l, r, h)))))


def stage_gb(g, NR, NL, MMSE, C, u, gram_in=None, h_in=None):
    """W and nvar of one block, as grp_w() in eq_mimo.c (white noise).
    gram_in: the block's Gram values (fused kernel) instead of buffer loads."""
    WK = w_keys(NR, NL)
    K = len(WK)
    out = {}
    if NL == 1:
        hr, hi = [None] * NR, [None] * NR
        for r in range(NR):
            hr[r], hi[r] = g.load('H%d' % r, 32 * u)
        gg = g.mul(hr[0], hr[0])
        gg = g.fma(gg, hi[0], hi[0])
        for r in range(1, NR):
            gg = g.fma(gg, hr[r], hr[r])
            gg = g.fma(gg, hi[r], hi[r])
        rd = g.recip(g.max(gg, C['dabs']), 1)
        for r in range(NR):
            out['wr0%d' % r] = g.mul(hr[r], rd)
            out['wi0%d' % r] = g.op('fneg', [g.mul(hi[r], rd)])
        out['nv0'] = g.mul(C['s2'], rd)
    else:
        GK = gram_keys(NL)
        ins = gram_in if gram_in is not None else LazyLoads(g, GK, u, len(GK))
        ad = [ins['ad%d' % l] for l in range(NL)]
        ar = {(i, j): ins['ar%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        ai = {(i, j): ins['ai%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        lr, li, rd = ldl(g, NL, ad, ar, ai, C)
        q = ldl_diag(g, NL, lr, li, rd)
        sc = [None] * NL
        for l in range(NL):
            if MMSE:
                mu = g.max(g.sub(C['one'], g.mul(C['s2'], q[l])), C['mufl'])
                inv = g.recip(mu, 1)
                sc[l] = g.mul(C['one'], inv)        # finish() on (1, 1): 1 * inv
                out['nv%d' % l] = g.sub(inv, C['one'])
            else:
                out['nv%d' % l] = g.mul(C['s2'], q[l])
        for r in range(NR):
            br, bi = [None] * NL, [None] * NL
            for l in range(NL):
                if h_in:
                    br[l], hi_ = h_in[0][r * NL + l], h_in[1][r * NL + l]
                else:
                    br[l], hi_ = g.load('H%d' % (r * NL + l), 32 * u)
                bi[l] = g.op('fneg', [hi_])
            br, bi = ldl_solve(g, NL, lr, li, rd, br, bi)
            for l in range(NL):
                out['wr%d%d' % (l, r)] = g.mul(br[l], sc[l]) if MMSE else br[l]
                out['wi%d%d' % (l, r)] = g.mul(bi[l], sc[l]) if MMSE else bi[l]
    for k, name in enumerate(WK):
        if name in out:
            g.ops.append(dict(mn='str', dst=[], src=[out[name], 'W'], off=16 * (u * K + k)))
    store_pairs(g, NR, NL, u, {(l, r): out['wi%d%d' % (l, r)] for l in range(NL) for r in range(NR)}, WK)


def gl_keys(NL, MMSE):
    """GB1 -> GB2 (after the chunk's Gram region): l_ij, rd_j, and the MMSE
    row scales."""
    return phase_l_keys(NL) + (['sc%d' % l for l in range(NL)] if MMSE else [])


def stage_gb1(g, NR, NL, MMSE, C, u):
    """LDL^H, diag(A^-1), nvar (to W) and the row scales (to L) of a block."""
    GK, WK, LKs = gram_keys(NL), w_keys(NR, NL), gl_keys(NL, MMSE)
    ins = LazyLoads(g, GK, u, len(GK))
    ad = [ins['ad%d' % l] for l in range(NL)]
    ar = {(i, j): ins['ar%d%d' % (i, j)] for i in range(NL) for j in range(i)}
    ai = {(i, j): ins['ai%d%d' % (i, j)] for i in range(NL) for j in range(i)}
    lr, li, rd = ldl(g, NL, ad, ar, ai, C)
    q = ldl_diag(g, NL, lr, li, rd)
    vals = {}
    for (i, j) in lr:
        vals['lr%d%d' % (i, j)], vals['li%d%d' % (i, j)] = lr[i, j], li[i, j]
    for j in range(NL):
        vals['rd%d' % j] = rd[j]
    for l in range(NL):
        if MMSE:
            mu = g.max(g.sub(C['one'], g.mul(C['s2'], q[l])), C['mufl'])
            inv = g.recip(mu, 1)
            vals['sc%d' % l] = g.mul(C['one'], inv)
            nv = g.sub(inv, C['one'])
        else:
            nv = g.mul(C['s2'], q[l])
        g.ops.append(dict(mn='str', dst=[], src=[nv, 'W'], off=16 * (u * len(WK) + WK.index('nv%d' % l))))
    for k, name in enumerate(LKs):
        g.ops.append(dict(mn='str', dst=[], src=[vals[name], 'L'], off=16 * (u * len(LKs) + k)))


def stage_gb2(g, NR, NL, MMSE, C, u):
    """The NR solves of a block: W[:, r] = diag(sc) A^-1 conj(h_r)."""
    WK, LKs = w_keys(NR, NL), gl_keys(NL, MMSE)
    prev = None
    for r in range(NR):
        start = len(g.ops)
        lin = LazyLoads(g, LKs, u, len(LKs), ptr='L', q=GBQ)
        br, bi = [None] * NL, [None] * NL
        for l in range(NL):
            br[l], hi_ = g.load('H%d' % (r * NL + l), 32 * u)
            bi[l] = g.op('fneg', [hi_])
        lr = {(i, j): lin['lr%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        li = {(i, j): lin['li%d%d' % (i, j)] for i in range(NL) for j in range(i)}
        rd = [lin['rd%d' % j] for j in range(NL)]
        br, bi = ldl_solve(g, NL, lr, li, rd, br, bi)
        for l in range(NL):
            wr_ = g.mul(br[l], lin['sc%d' % l]) if MMSE else br[l]
            wi_ = g.mul(bi[l], lin['sc%d' % l]) if MMSE else bi[l]
            g.ops.append(dict(mn='str', dst=[], src=[wr_, 'W'], off=16 * (u * len(WK) + WK.index('wr%d%d' % (l, r)))))
            g.ops.append(dict(mn='str', dst=[], src=[wi_, 'W'], off=16 * (u * len(WK) + WK.index('wi%d%d' % (l, r)))))
            store_pairs(g, NR, NL, u, {(l, r): wi_}, WK)
        if prev is not None:   # solve r starts after 60% of solve r-1
            dep = start - 1 if GBSTAG >= 1 else prev + int(GBSTAG * (start - prev))
            for i in range(start, len(g.ops)):
                g.ops[i]['after'] = list(g.ops[i].get('after', [])) + [dep]
        prev = start


def stage_gs(g, NR, NL, MMSE, m, u):
    """Shared-factor apply (eq_mimo.c grp_s_apply): per RE vector of group j,
    z = H^H y and x = A^-1 z with the group's L, by element; the arithmetic
    of matched() and ldl_solve() with the coefficient in lane 0."""
    WK, LK = w_keys(NR, NL), gl_keys(NL, MMSE)
    K, NLL, NH = len(WK), len(LK), 2 * NR * NL
    lidx = {k: i for i, k in enumerate(LK)}
    prev = None
    for j in range(4):
        for t in range(m):
            v = j * m + t
            start = len(g.ops)
            yr, yi = [None] * NR, [None] * NR
            for r in range(NR):
                yr[r], yi[r] = g.load('Y%d' % r, 32 * (4 * m * u + v))
            if prev is not None:   # vector v's loads after GSSTAG of vector v-1 (creation order)
                dep = prev[0] + int(GSSTAG * (start - prev[0]))
                for i in range(start, len(g.ops)):
                    g.ops[i]['after'] = list(g.ops[i].get('after', [])) + [dep]

            def cf(ptr, off):
                here = len(g.ops)
                o_ = g.op('ldrs', [ptr], off=off + 4 * j)
                if here > 8:
                    g.ops[-1]['after'] = [here - 8]
                return o_
            hc = lambda k, c: cf('P', 16 * (u * NH + 2 * k + c))
            lc = lambda name: cf('L', 16 * (u * NLL + lidx[name]))
            # z = H^H y (matched)
            zr, zi = [None] * NL, [None] * NL
            for l in range(NL):
                h0r, h0i = hc(l, 0), hc(l, 1)
                sr, si = g.mul_e(yr[0], h0r), g.mul_e(yi[0], h0r)
                sr = g.fma_e(sr, yi[0], h0i)
                si = g.fms_e(si, yr[0], h0i)
                for r in range(1, NR):
                    a_r, a_i = hc(r * NL + l, 0), hc(r * NL + l, 1)
                    sr = g.fma_e(sr, yr[r], a_r)
                    sr = g.fma_e(sr, yi[r], a_i)
                    si = g.fma_e(si, yi[r], a_r)
                    si = g.fms_e(si, yr[r], a_i)
                zr[l], zi[l] = sr, si
            # ldl_solve with by-element coefficients
            wr, wi = list(zr), list(zi)
            for i in range(1, NL):
                for k in range(i):
                    l_r, l_i = lc('lr%d%d' % (i, k)), lc('li%d%d' % (i, k))
                    wr[i] = g.fms_e(wr[i], wr[k], l_r)
                    wr[i] = g.fma_e(wr[i], wi[k], l_i)
                    wi[i] = g.fms_e(wi[i], wi[k], l_r)
                    wi[i] = g.fms_e(wi[i], wr[k], l_i)
            for i in range(NL):
                rdi = lc('rd%d' % i)
                wr[i], wi[i] = g.mul_e(wr[i], rdi), g.mul_e(wi[i], rdi)
            for i in range(NL - 2, -1, -1):
                for k in range(i + 1, NL):
                    l_r, l_i = lc('lr%d%d' % (k, i)), lc('li%d%d' % (k, i))
                    wr[i] = g.fms_e(wr[i], wr[k], l_r)
                    wr[i] = g.fms_e(wr[i], wi[k], l_i)
                    wi[i] = g.fms_e(wi[i], wi[k], l_r)
                    wi[i] = g.fma_e(wi[i], wr[k], l_i)
            first_store = None
            for l in range(NL):
                if MMSE:
                    scl = lc('sc%d' % l)
                    wr[l], wi[l] = g.mul_e(wr[l], scl), g.mul_e(wi[l], scl)
                g.store('X%d' % l, 32 * (4 * m * u + v), wr[l], wi[l])
                if first_store is None:
                    first_store = len(g.ops) - 1
                nvv = g.op('ld1r', ['W'], off=16 * (u * K + WK.index('nv%d' % l)) + 4 * j)
                g.store1('N%d' % l, 16 * (4 * m * u + v), nvv)
            prev = (start,)


def stage_gx2(g, NR, NL, m, u):
    """Interleaved apply: per q register of y (2 REs), X_l = sum_r Y_r wr_lr[j]
    (by element) + rev64(Y_r) (-wi_lr, wi_lr) (pair loaded with LD1R .2d);
    the multiply-adds per accumulator are those of grp_apply(). Each
    coefficient is loaded once per RE vector and serves both halves."""
    WK = w_keys(NR, NL)
    K = len(WK)
    kidx = {k: i for i, k in enumerate(WK)}
    prev = None
    for j in range(4):
        for t in range(m):
            v = j * m + t
            start = len(g.ops)
            Y = [[None] * NR for _ in range(2)]
            Yr = [[None] * NR for _ in range(2)]
            for h in range(2):
                for r in range(NR):
                    Y[h][r] = g.op('ldr1', ['Y%d' % r], off=32 * (4 * m * u + v) + 16 * h)
                    Yr[h][r] = g.op('rev64', [Y[h][r]])
            if prev is not None:   # this vector's loads after the previous vector's first store
                for i in range(start, len(g.ops)):
                    g.ops[i]['after'] = list(g.ops[i].get('after', [])) + [prev]
            first_store = None
            for l in range(NL):
                lstart = len(g.ops)
                X = [None, None]
                for r in range(NR):
                    here = len(g.ops)
                    w = g.op('ldrs', ['W'], off=16 * (u * K + kidx['wr%d%d' % (l, r)]) + 4 * j)
                    p_ = g.op('ld1r2', ['W'], off=16 * (u * K + kidx['p%d%d_%d' % (l, r, j // 2)]) + 8 * (j % 2))
                    if here > 8:
                        g.ops[-1]['after'] = [here - 8]
                        g.ops[-2]['after'] = [here - 8]
                    for h in range(2):
                        if r == 0:
                            X[h] = g.mul_e(Y[h][0], w)
                        else:
                            X[h] = g.fma_e(X[h], Y[h][r], w)
                        X[h] = g.fma(X[h], Yr[h][r], p_)
                for h in range(2):
                    g.store1('X%d' % l, 32 * (4 * m * u + v) + 16 * h, X[h])
                    if first_store is None:
                        first_store = len(g.ops) - 1
            for l in range(NL):
                nvv = g.op('ld1r', ['W'], off=16 * (u * K + kidx['nv%d' % l]) + 4 * j)
                g.store1('N%d' % l, 16 * (4 * m * u + v), nvv)
            prev = first_store


def stage_gx(g, NR, NL, m, u):
    """Apply W of one block: group j (lane j) covers RE vectors j m .. j m + m - 1."""
    WK = w_keys(NR, NL)
    K = len(WK)
    kidx = {k: i for i, k in enumerate(WK)}
    prev = None

    for j in range(4):
        for t in range(m):
            v = j * m + t
            start = len(g.ops)
            yr, yi = [None] * NR, [None] * NR
            for r in range(NR):
                yr[r], yi[r] = g.load('Y%d' % r, 32 * (4 * m * u + v))
            if prev is not None:   # this vector's loads after 60% of the previous vector
                dep = prev[0] + int(GXSTAG * (start - prev[0]))
                for i in range(start, len(g.ops)):
                    g.ops[i]['after'] = list(g.ops[i].get('after', [])) + [dep]
            prev = (start,)

            def c(nm):
                here = len(g.ops)
                o_ = g.op('ldrs', ['W'], off=16 * (u * K + kidx[nm]) + 4 * j)
                if here > 8:
                    g.ops[-1]['after'] = list(g.ops[-1].get('after', [])) + [here - 8]
                return o_
            lprev = None
            for l in range(NL):
                lstart = len(g.ops)
                cr0, ci0 = c('wr%d0' % l), c('wi%d0' % l)
                if lprev is not None:   # at most about two layer chains in flight
                    dep = lprev + (lstart - lprev) // 2
                    for i in range(lstart, len(g.ops)):
                        g.ops[i]['after'] = list(g.ops[i].get('after', [])) + [dep]
                lprev = lstart
                xr = g.mul_e(yr[0], cr0)
                xi = g.mul_e(yi[0], cr0)
                xr = g.fms_e(xr, yi[0], ci0)
                xi = g.fma_e(xi, yr[0], ci0)
                for r in range(1, NR):
                    cr, ci = c('wr%d%d' % (l, r)), c('wi%d%d' % (l, r))
                    xr = g.fma_e(xr, yr[r], cr)
                    xr = g.fms_e(xr, yi[r], ci)
                    xi = g.fma_e(xi, yi[r], cr)
                    xi = g.fma_e(xi, yr[r], ci)
                g.store('X%d' % l, 32 * (4 * m * u + v), xr, xi)
                nvv = g.op('ld1r', ['W'], off=16 * (u * K + kidx['nv%d' % l]) + 4 * j)
                g.store1('N%d' % l, 16 * (4 * m * u + v), nvv)


def build_phase(NR, NL, MMSE, U, phase, m=1):
    """Two-phase kernels for many layers: 'A' = loads, Gram matrix and
    matched filter, results stored to the scratch buffer B (NA q registers
    per RE vector); 'B' = reload, LDL^H, solve, noise, stores."""
    C = {'s2': 'CS2', 'dabs': 'CABS', 'drel': 'CREL', 'one': 'CONE', 'mufl': 'CREL'}
    keys = phase_keys(NL)
    NA = len(keys)
    g = Dag('qf')
    LK = phase_l_keys(NL)
    NLL = len(LK)
    for u in range(U):
        if phase == 'GA':
            o = stage_a1(g, NR, NL, MMSE, C, u, direct=True, mf=False)
            for k, name in enumerate(gram_keys(NL)):
                g.store1('B', 16 * (u * len(gram_keys(NL)) + k), o[name])
            continue
        if phase == 'GB':
            stage_gb(g, NR, NL, MMSE, C, u)
            continue
        if phase == 'GAB':   # fused Gram + W (no Gram buffer), H loaded once
            first = len(g.ops)
            hr, hi = [None] * (NR * NL), [None] * (NR * NL)
            for k in range(NR * NL):
                hr[k], hi[k] = g.load('H%d' % k, 32 * u)
            ad, ar_, ai_ = gram(g, NR, NL, hr, hi)
            o = {}
            for l in range(NL):
                o['ad%d' % l] = g.add(ad[l], C['s2']) if MMSE else ad[l]
            for (i, j), v in ar_.items():
                o['ar%d%d' % (i, j)], o['ai%d%d' % (i, j)] = v, ai_[i, j]
            stage_gb(g, NR, NL, MMSE, C, u, gram_in=o, h_in=(hr, hi))
            if u and STAGGER:
                dep = prev_lo + int(STAGGER * (first - prev_lo))
                for i in range(first, len(g.ops)):
                    if g.ops[i]['mn'] in ('ldr', 'ldr1', 'ldrq'):
                        g.ops[i]['after'] = list(g.ops[i].get('after', [])) + [dep]
            prev_lo = first
            continue
        if phase == 'GB1':
            stage_gb1(g, NR, NL, MMSE, C, u)
            continue
        if phase == 'GAH':
            o = stage_a1(g, NR, NL, MMSE, C, u, direct=True, mf=False, hstore=2 * NR * NL)
            for k, name in enumerate(gram_keys(NL)):
                g.store1('B', 16 * (u * len(gram_keys(NL)) + k), o[name])
            continue
        if phase == 'GS':
            stage_gs(g, NR, NL, MMSE, m, u)
            continue
        if phase == 'GB2':
            stage_gb2(g, NR, NL, MMSE, C, u)
            continue
        if phase == 'GX':
            (stage_gx2 if GXI else stage_gx)(g, NR, NL, m, u)
            continue
        if phase == 'B1':
            first = len(g.ops)
            ins = LazyLoads(g, keys, u, NA)
            ad = [ins['ad%d' % l] for l in range(NL)]
            ar = {(i, j): ins['ar%d%d' % (i, j)] for i in range(NL) for j in range(i)}
            ai = {(i, j): ins['ai%d%d' % (i, j)] for i in range(NL) for j in range(i)}
            lr, li, rd = ldl(g, NL, ad, ar, ai, C)
            vals = {}
            for (i, j) in lr:
                vals['lr%d%d' % (i, j)], vals['li%d%d' % (i, j)] = lr[i, j], li[i, j]
            for j in range(NL):
                vals['rd%d' % j] = rd[j]
            for k, name in enumerate(LK):
                g.ops.append(dict(mn='str', dst=[], src=[vals[name], 'L'], off=16 * (u * NLL + k)))
            if u and STAGGER:
                dep = list(range(prev_lo, prev_lo + int(STAGGER * (first - prev_lo))))
                for i in range(first, len(g.ops)):
                    if g.ops[i]['mn'] == 'ldr1':
                        g.ops[i]['after'] = list(g.ops[i].get('after', [])) + dep
            prev_lo = first
            continue
        if phase == 'B2':
            zin = LazyLoads(g, keys, u, NA)
            lin = LazyLoads(g, LK, u, NLL, ptr='L')
            lr = {(i, j): lin['lr%d%d' % (i, j)] for i in range(NL) for j in range(i)}
            li = {(i, j): lin['li%d%d' % (i, j)] for i in range(NL) for j in range(i)}
            rd = [lin['rd%d' % j] for j in range(NL)]
            xr, xi = ldl_solve(g, NL, lr, li, rd, [zin['zr%d' % l] for l in range(NL)],
                               [zin['zi%d' % l] for l in range(NL)])
            q = ldl_diag(g, NL, lr, li, rd)
            for l in range(NL):
                if MMSE:
                    mu = g.max(g.sub(C['one'], g.mul(C['s2'], q[l])), C['mufl'])
                    inv = g.recip(mu, 1)
                    xr[l], xi[l] = g.mul(xr[l], inv), g.mul(xi[l], inv)
                    nv = g.sub(inv, C['one'])
                else:
                    nv = g.mul(C['s2'], q[l])
                g.store('X%d' % l, 32 * u, xr[l], xi[l])
                g.store1('N%d' % l, 16 * u, nv)
            continue
        if phase in ('A', 'A1', 'A2'):
            o = stage_a1(g, NR, NL, MMSE, C, u, direct=phase == 'A2') if phase in ('A1', 'A2') else \
                stage_a(g, NR, NL, MMSE, C, u, U, reload=NL >= 3)
            for k, name in enumerate(keys):
                g.store1('B', 16 * (u * NA + k), o[name])
        else:
            first = len(g.ops)
            ins = LazyLoads(g, keys, u, NA)
            stage_b(g, NR, NL, MMSE, C, u, ins)
            if u and STAGGER:
                # vector u starts when STAGGER of vector u-1's ops are placed: the two
                # live sets do not peak together (U = 2 fits the registers)
                dep = list(range(prev_lo, prev_lo + int(STAGGER * (first - prev_lo))))
                for i in range(first, len(g.ops)):
                    if g.ops[i]['mn'] == 'ldr1':
                        g.ops[i]['after'] = list(g.ops[i].get('after', [])) + dep
            prev_lo = first
    if phase in ('A', 'A2'):
        steps = [('Y%d' % r, 32 * U) for r in range(NR)] + [('H%d' % k, 32 * U) for k in range(NR * NL)]
    elif phase == 'A1':
        steps = [('P', 16 * planar_np(NR, NL) * U)]
    elif phase == 'GA':
        steps = [('H%d' % k, 32 * U) for k in range(NR * NL)] + [('B', 16 * len(gram_keys(NL)) * U)]
    elif phase == 'GB':
        steps = [('H%d' % k, 32 * U) for k in range(NR * NL)] + [('W', 16 * len(w_keys(NR, NL)) * U)]
        if NL > 1:
            steps.append(('B', 16 * len(gram_keys(NL)) * U))
    elif phase == 'GAB':
        steps = [('H%d' % k, 32 * U) for k in range(NR * NL)] + [('W', 16 * len(w_keys(NR, NL)) * U)]
    elif phase == 'GB1':
        steps = [('B', 16 * len(gram_keys(NL)) * U), ('W', 16 * len(w_keys(NR, NL)) * U),
                 ('L', 16 * len(gl_keys(NL, MMSE)) * U)]
    elif phase == 'GAH':
        steps = [('H%d' % k, 32 * U) for k in range(NR * NL)] + [('B', 16 * len(gram_keys(NL)) * U),
                                                                   ('P', 16 * 2 * NR * NL * U)]
    elif phase == 'GS':
        steps = [('Y%d' % r, 32 * 4 * m * U) for r in range(NR)] + [('X%d' % l, 32 * 4 * m * U) for l in range(NL)] + \
            [('N%d' % l, 16 * 4 * m * U) for l in range(NL)] + [('W', 16 * len(w_keys(NR, NL)) * U),
                                                                 ('L', 16 * len(gl_keys(NL, MMSE)) * U),
                                                                 ('P', 16 * 2 * NR * NL * U)]
    elif phase == 'GB2':
        steps = [('H%d' % k, 32 * U) for k in range(NR * NL)] + [('W', 16 * len(w_keys(NR, NL)) * U),
                                                                   ('L', 16 * len(gl_keys(NL, MMSE)) * U)]
    elif phase == 'GX':
        steps = [('Y%d' % r, 32 * 4 * m * U) for r in range(NR)] + [('X%d' % l, 32 * 4 * m * U) for l in range(NL)] + \
            [('N%d' % l, 16 * 4 * m * U) for l in range(NL)] + [('W', 16 * len(w_keys(NR, NL)) * U)]
    elif phase == 'B1':
        steps = [('L', 16 * NLL * U)]
    else:
        steps = [('X%d' % l, 32 * U) for l in range(NL)] + [('N%d' % l, 16 * U) for l in range(NL)]
        if phase == 'B2':
            steps.append(('L', 16 * NLL * U))
    if phase not in ('GA', 'GB', 'GX', 'GB1', 'GB2', 'GAB', 'GAH', 'GS'):
        steps.append(('B', 16 * NA * U))

    def block(kind):
        b = Block()
        uses = {}
        idx = lower(g.ops, b, uses, {}, not _es.HW, steps, set())   # ST2 not measured (#11)
        for j, i in tie_pairs(g.ops, {}):
            b.ops[idx[i]].after.add(idx[j])
        for i, o in enumerate(g.ops):
            for j in o.get('after', ()):
                b.ops[idx[i]].after.add(idx[j])
        b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['CNT', 'nzcv'], ['CNT'], lat=3, alu=1))
        br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
        br.after = set(range(len(b.ops) - 1))
        finalize(b, uses)
        return b
    return block, keys, NA


VALL = ['v%d' % r for r in range(32)]
# pointer registers: x1 is the count; x16 is set-up scratch, then a temporary
XPTR = ['x%d' % r for r in list(range(2, 16)) + list(range(19, 31)) + [17, 0]]


def gen(NR, NL, MMSE, U, piped, st2, seed, do_polish=False, phase=None, m=1):
    if _es.HW:
        st2 = False      # ST2 not measured on silicon (#11): ZIP + STR Q
    if phase:
        block, keys, _ = build_phase(NR, NL, MMSE, U, phase, m)
        piped = False
    else:
        block, keys = build_kernel(NR, NL, MMSE, U, piped, st2)
    pre = PREFIX
    if phase == 'GSB':
        phase = 'GB1'
        block, keys, _ = build_phase(NR, NL, MMSE, U, phase, m)
        name = pre + 's%dx%d_%s_b' % (NR, NL, 'mmse' if MMSE else 'zf')
    elif phase == 'GAH':
        name = pre + 's%dx%d_%s_a' % (NR, NL, 'mmse' if MMSE else 'zf')
    elif phase == 'GS':
        name = pre + 's%dx%d_%s_x%d' % (NR, NL, 'mmse' if MMSE else 'zf', 4 * m)
    elif phase == 'GA':
        name = pre + 'g%dx%d_%s_a' % (NR, NL, 'mmse' if MMSE else 'zf')
    elif phase in ('GB', 'GAB'):
        name = pre + 'g%dx%d_%s_w' % (NR, NL, 'mmse' if MMSE and NL > 1 else 'zf')
    elif phase in ('GB1', 'GB2'):
        name = pre + 'g%dx%d_%s_w%s' % (NR, NL, 'mmse' if MMSE else 'zf', phase[-1])
    elif phase == 'GX':
        name = pre + 'g%dx%d_x%d' % (NR, NL, 4 * m)
    elif phase in ('B1', 'B2'):
        name = pre + 'l%d_%s_%s' % (NL, 'mmse' if MMSE else 'zf', phase.lower())
    elif phase == 'B':
        name = pre + 'l%d_%s_b' % (NL, 'mmse' if MMSE else 'zf')
    elif phase in ('A1', 'A2'):
        name = pre + '%dx%d_%s_a' % (NR, NL, 'mmse' if MMSE else 'zf')
    else:
        name = pre + '%dx%d_%s' % (NR, NL, 'mmse' if MMSE and NL > 1 else 'zf') + \
            ('_' + phase.lower() if phase else '')
    consts = ['CS2', 'CABS', 'CREL'] + (['CONE'] if MMSE and NL > 1 else [])
    if phase in ('A1', 'A2', 'GA', 'GAH'):
        consts = ['CS2'] if MMSE else []
    elif phase in ('GX', 'GS'):
        consts = []
    elif phase == 'GB' and NL == 1:
        consts = ['CS2', 'CABS']
    elif phase == 'GB2':
        consts = []
    elif phase == 'B1':
        consts = ['CABS', 'CREL']
    fixed = {'CNT': 'x1', 'nzcv': 'nzcv'}
    vfree = list(VALL)
    for c in consts:
        fixed[c] = vfree.pop()
    if piped:
        if len(keys) + len(consts) > 24:
            return None
        for k in keys:
            fixed[k] = vfree.pop()
    if phase == 'GAH':
        ptrs = ['B', 'P'] + ['H%d' % k for k in range(NR * NL)]
    elif phase == 'GS':
        ptrs = ['B', 'W', 'L', 'P'] + ['Y%d' % r for r in range(NR)] + ['X%d' % l for l in range(NL)] + \
            ['N%d' % l for l in range(NL)]
    elif phase == 'GA':
        ptrs = ['B'] + ['H%d' % k for k in range(NR * NL)]
    elif phase in ('GB', 'GAB'):
        ptrs = ['B', 'W'] + ['H%d' % k for k in range(NR * NL)]       # x2 Gram, x3 W
    elif phase == 'GB1':
        ptrs = ['B', 'W', 'L']
    elif phase == 'GB2':
        ptrs = ['B', 'W', 'L'] + ['H%d' % k for k in range(NR * NL)]
    elif phase == 'GX':
        ptrs = ['W'] + ['Y%d' % r for r in range(NR)] + ['X%d' % l for l in range(NL)] + \
            ['N%d' % l for l in range(NL)]                               # x2 W
    elif phase == 'A1':
        ptrs = ['B', 'P']                       # x2, x3: buffer and planar inputs
    elif phase in ('A', 'A2'):
        ptrs = ['B'] + ['Y%d' % r for r in range(NR)] + ['H%d' % k for k in range(NR * NL)]
    elif phase == 'B':
        ptrs = ['B'] + ['X%d' % l for l in range(NL)] + ['N%d' % l for l in range(NL)]
    elif phase == 'B1':
        ptrs = ['B', 'L']
    elif phase == 'B2':
        ptrs = ['B', 'L'] + ['X%d' % l for l in range(NL)] + ['N%d' % l for l in range(NL)]
    else:
        ptrs = ['Y%d' % r for r in range(NR)] + ['H%d' % k for k in range(NR * NL)] + \
            ['X%d' % l for l in range(NL)] + ['N%d' % l for l in range(NL)]
    if len(ptrs) > len(XPTR):
        return None
    xp = list(XPTR)
    for p in ptrs:
        fixed[p] = xp.pop(0)
    xfree = [r for r in xp if r != 'x0'] + ['x16']
    if st2 and not xfree:
        return None
    rng = random.Random(seed)

    def best_of(kind, tries, steady):
        b = block(kind)
        best = None
        for t in range(tries + 2):
            if t >= tries:
                # fallback: program order (the dataflow is written to stream, so
                # its register pressure is low); the annealer reorders after
                n = len(b.ops)
                saved = [o.prio for o in b.ops]
                for i, o in enumerate(b.ops):
                    o.prio = 10 * (n - i)
                r = schedule(b, fixed, vfree, xfree, rng, jitter=0.0, fpfirst=t % 2 == 0, res=0,
                             slack=10 ** 6)
                for o, p_ in zip(b.ops, saved):
                    o.prio = p_
                if r is not None:
                    out, m = r
                    cost = sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                                     for o, reg, _ in out], 3) if steady else m.t
                    if best is None or cost < best[0]:
                        best = (cost, out)
                continue
            # vary the load hold-back reserve and the pressure threshold: the
            # greedy list scheduler can deadlock on registers for one setting
            _es.PRESSURE = (3, 6, 10)[(t // 6) % 3]
            r = schedule(b, fixed, vfree, xfree, rng, jitter=0.0 if t < 4 else 3.0, fpfirst=t % 2 == 0,
                         res=(2, 4, 6, 8, 10, 12)[t % 6])
            if r is None:
                continue
            out, m = r
            cost = sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                             for o, reg, _ in out], 3) if steady else m.t
            if best is None or cost < best[0]:
                best = (cost, out)
        return best

    if piped:
        pro = best_of('pro', 6, False)
        body = best_of('body', 16, True)
        epi = best_of('epi', 6, False)
        if not (pro and body and epi):
            return None
        body = improve(body[1], 3, rng, SEARCH)
        pro = improve(pro[1], 1, rng, SEARCH // 8)
        epi = improve(epi[1], 1, rng, SEARCH // 8)
    else:
        body = best_of('flat', 24, True)
        if not body:
            return None
        if phase:
            assert fixed.get('B', fixed.get('W')) == 'x2', 'the buffer pointer arrives in x2'

        body = improve(body[1], 3, rng, SEARCH)
        pro = epi = (0, [])
    if do_polish and POLISH and not _es.HW:
        body = polish(body[1], rng, POLISH)
    allregs = set()
    for part in (pro[1], body[1], epi[1]):
        for o, reg, _ in part:
            allregs |= {reg[v] for v in o.src + o.dst if v in reg}
    allregs |= {fixed[p] for p in ptrs} | {fixed[c] for c in consts}
    saved_x = sorted((r for r in allregs if r[0] == 'x' and 19 <= int(r[1:]) <= 30), key=lambda r: int(r[1:]))
    saved_d = sorted((r for r in allregs if r[0] == 'v' and 8 <= int(r[1:]) <= 15), key=lambda r: int(r[1:]))
    L = ['', '\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name,
         '\t.type\t%s, %%function' % name,
         '%s:\t// %d RE vector(s) per iteration, %.1f cycles per RE (model), %s' %
         (name, U, body[0] / (4.0 * U), ('phase ' + phase) if phase else 'pipelined' if piped else 'not pipelined')]
    slots = ['d' + r[1:] for r in saved_d] + saved_x
    frame = (8 * len(slots) + 15) & ~15
    if slots:
        L.append('\tsub\tsp, sp, #%d' % frame)
        for k, r in enumerate(slots):
            L.append('\tstr\t%s, [sp, #%d]' % (r, 8 * k))
    sh = {1: 0, 2: 1, 4: 2}[U]
    if sh:
        L.append('\tlsr\tw1, w1, #%d' % sh)
    if 'CS2' in fixed:
        L.append('\tadd\tx16, x0, #%d' % OFF_S2)
        L.append('\tld1r\t{%s.4s}, [x16]' % fixed['CS2'])
    if 'CABS' in fixed:
        L.append('\tmov\tw16, #0x%x' % (D_ABS_BITS & 0xffff))
        L.append('\tmovk\tw16, #0x%x, lsl #16' % (D_ABS_BITS >> 16))
        L.append('\tdup\t%s.4s, w16' % fixed['CABS'])
    if 'CREL' in fixed:
        L.append('\tmov\tw16, #0x%x' % D_REL_BITS)
        L.append('\tdup\t%s.4s, w16' % fixed['CREL'])
    if 'CONE' in fixed:
        L.append('\tfmov\t%s.4s, #1.0' % fixed['CONE'])
    loads = [(fixed['Y%d' % r], OFF_Y + 8 * r) for r in range(NR) if 'Y%d' % r in fixed]
    loads += [(fixed['H%d' % k], OFF_H + 8 * k) for k in range(NR * NL) if 'H%d' % k in fixed]
    loads += [(fixed['X%d' % l], OFF_X + 8 * l) for l in range(NL) if 'X%d' % l in fixed]
    loads += [(fixed['N%d' % l], OFF_NV + 8 * l) for l in range(NL) if 'N%d' % l in fixed]
    loads.sort(key=lambda t: t[0] == 'x0')        # the struct pointer last
    if phase in ('GAH', 'GS', 'GB1', 'GB2'):
        # regions of the grouped buffer: Gram (x2), L after it, H planes after L
        nag, nll = len(gram_keys(NL)), len(gl_keys(NL, MMSE))
        def addr(reg, imm):   # ADD takes a 12-bit immediate (optionally << 12)
            if imm < 4096 or (imm % 4096 == 0 and imm >> 12 < 4096):
                L.append('\tadd\t%s, x2, #%d' % (reg, imm))
            else:
                L.append('\tmov\tx16, #%d' % imm)
                L.append('\tadd\t%s, x2, x16' % reg)
        if 'L' in fixed:
            addr(fixed['L'], 16 * CB * nag)
        if 'P' in fixed:
            addr(fixed['P'], 16 * CB * (nag + nll))
    elif 'L' in fixed:   # B1 -> B2 region after the chunk's inputs
        L.append('\tadd\t%s, x2, #%d' % (fixed['L'], 16 * CHV * len(phase_keys(NL))))
    for r, off in loads:
        L.append('\tldr\t%s, [x0, #%d]' % (r, off))
    if piped:
        L += [fmt(o, reg) for o, reg, _ in pro[1]]
        L += ['\tsubs\tx1, x1, #1', '\tb.eq\t2f', '1:']
        L += [fmt(o, reg) for o, reg, _ in body[1]]
        L.append('2:')
        L += [fmt(o, reg) for o, reg, _ in epi[1]]
    else:
        L.append('1:')
        L += [fmt(o, reg) for o, reg, _ in body[1]]
    for k, r in enumerate(slots):
        L.append('\tldr\t%s, [sp, #%d]' % (r, 8 * k))
    if slots:
        L.append('\tadd\tsp, sp, #%d' % frame)
    L += ['\tret', '\t.size\t%s, .-%s' % (name, name)]
    return name, U, body[0] / (4.0 * U), L


CONFIGS = [(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (8, 2)]   # 3-4 layers: two phases below


def variants(NR, NL):
    for U in ([1, 2, 4] if NR * NL <= 2 else [1, 2] if NR * NL <= 4 else [1]):
        for piped in (True, False):
            for st2 in (True, False):
                yield U, piped, st2


if __name__ == '__main__':
    only = [tuple(int(c) for c in a.split('x')) for a in sys.argv[1:]]
    model = 'the Cortex-A55 issue rules measured on silicon (HwMachine, cpu-dsp #9); loads as LDR D + LDR X + INS' \
        if _es.HW else "llvm-mca's Cortex-A55 rules, LDR Q loads: the set for out-of-order cores"
    print('// Generated by eq/tools/gen_eq_a55.py (EQ_MODEL=%s). Do not edit.' % ('hw' if _es.HW else 'mca'))
    print('// Scheduled with %s.' % model)
    print('// Regenerate: EQ_MODEL=%s eq/tools/gen_eq_a55.py > eq/src/eq_%s.S (writes eq_%s.h)' %
          ('hw' if _es.HW else 'mca', SET, SET))
    print('\t.text')
    tab = []
    for NR, NL in CONFIGS:
        if only and (NR, NL) not in only:
            continue
        for MMSE in ([0] if NL == 1 else [0, 1]):
            cand = []
            for U, piped, st2 in variants(NR, NL):
                if _es.HW and st2:
                    continue
                try:
                    r = gen(NR, NL, MMSE, U, piped, st2, 1)
                except RuntimeError as e:
                    sys.stderr.write('%dx%d: %s\n' % (NR, NL, e))
                    r = None
                if r is None:
                    continue
                sys.stderr.write('%dx%d mmse=%d U=%d piped=%d st2=%d: %.2f cycles/RE (model)\n' %
                                 (NR, NL, MMSE, U, piped, st2, r[2]))
                cand.append((r[2], (U, piped, st2), r))
            cand.sort(key=lambda c: c[0])
            best = None
            if _es.HW:
                best = cand[0][2] if cand else None
            else:
                for _, (U, piped, st2), _r in cand[:2]:
                    r = gen(NR, NL, MMSE, U, piped, st2, 1, do_polish=True)
                    if best is None or r[2] < best[2]:
                        best = r
            if best:
                print('\n'.join(best[3]))
                tab.append(('re', NR, NL, MMSE, best[0], best[1]))
    # two-phase kernels for 3 and 4 layers: Gram/matched filter (4 rx), solve
    for NR, NL in ((4, 3), (4, 4)):
        if only and (NR, NL) not in only:
            continue
        for MMSE in (0, 1):
            for ph in ('A2', 'B'):
                best = None
                for U in (1, 2):
                    try:
                        r = gen(NR, NL, MMSE, U, False, False, 1, do_polish=not _es.HW, phase=ph)
                    except RuntimeError:
                        r = None
                    if r is None:
                        continue
                    sys.stderr.write('%dx%d mmse=%d phase %s U=%d: %.2f cycles/RE\n' % (NR, NL, MMSE, ph, U, r[2]))
                    if best is None or r[2] < best[2]:
                        best = r
                if best:
                    print('\n'.join(best[3]))
                    tab.append(('a' if ph == 'A2' else 'b', NR, NL, MMSE, best[0], best[1]))
    if os.environ.get('EQ_GROUPED', '1') == '1':
        gen_grouped(only, tab)
    print('\t.section\t.note.GNU-stack,"",%progbits')
    sys.stderr.write('kernels: %s\n' % ' '.join('%s/U%d' % (t[4], t[5]) for t in tab))
    if not only:
        write_header(tab)


GCONFIGS = [(1, 1), (2, 1), (4, 1), (2, 2), (4, 2), (4, 4)]


def gen_grouped(only, tab):
    """Grouped-channel kernels: Gram (GA), W (GB, or GB1 + GB2 for 4 layers)
    per block of four groups, and the apply kernels (GX) for 4 and 12 REs
    per group. Printed to stdout; tab gets ('g', ...) entries."""
    for NR, NL in GCONFIGS:
        if only and (NR, NL) not in only:
            continue
        for MMSE in ([0] if NL == 1 else [0, 1]):
            if NL >= 3:
                gen_shared(NR, NL, MMSE, tab)
                continue
            phases = ['GB'] if NL == 1 else ['GAB']
            res = []
            for ph in phases:
                best = None
                for U in (1, 2):
                    try:
                        r = gen(NR, NL, MMSE, U, False, False, 1, phase=ph)
                    except RuntimeError:
                        r = None
                    if r and (best is None or r[2] < best[2]):
                        best = r
                res.append(best)
            if any(r is None for r in res):
                sys.stderr.write('grouped %dx%d mmse=%d: W kernels not schedulable, C path\n' % (NR, NL, MMSE))
                continue
            for ph, r in zip(phases, res):
                print('\n'.join(r[3]))
                tab.append(('g' + ph.lower(), NR, NL, MMSE, r[0], r[1]))
                sys.stderr.write('grouped %dx%d mmse=%d %s U=%d: %.0f cycles per block\n' %
                                 (NR, NL, MMSE, ph, r[1], r[2] * 4))
        for m in (1, 3):
            if NL >= 3:
                break
            try:
                r = gen(NR, NL, 1, 1, False, False, 1, phase='GX', m=m)
            except RuntimeError:
                r = None
            if r is None:
                sys.stderr.write('grouped %dx%d apply, %d REs per group: C path\n' % (NR, NL, 4 * m))
                continue
            print('\n'.join(r[3]))
            tab.append(('gx', NR, NL, m, r[0], r[1]))
            sys.stderr.write('grouped %dx%d apply %d REs per group: %.2f cycles per RE\n' %
                             (NR, NL, 4 * m, r[2] * 4 / (16 * m)))


def gen_shared(NR, NL, MMSE, tab):
    """Shared-factor grouped kernels (3-4 layers): GAH, GSB, GS for 4 and 12 REs."""
    for ph, m in (('GAH', 1), ('GSB', 1), ('GS', 1), ('GS', 3)):
        best = None
        for U in ((1, 2) if ph != 'GS' else (1,)):
            try:
                r = gen(NR, NL, MMSE, U, False, False, 1, phase=ph, m=m)
            except RuntimeError:
                r = None
            if r and (best is None or r[2] < best[2]):
                best = r
        if best is None:
            sys.stderr.write('shared %dx%d mmse=%d %s: C path\n' % (NR, NL, MMSE, ph))
            continue
        print('\n'.join(best[3]))
        sys.stderr.write('shared %dx%d mmse=%d %s m=%d U=%d: %.2f\n' % (NR, NL, MMSE, ph, m, best[1], best[2]))


def write_header(tab, path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'eq_%s.h' % SET)
    L = ['/* Generated by eq/tools/gen_eq_a55.py with eq_%s.S. Do not edit.' % SET,
         ' * EQ_KRE(n_rx, n_layers, mmse, U, fn): per-RE kernel; EQ_KA(n_rx, n_layers, mmse, U, fn):',
         ' * Gram/matched-filter phase; EQ_KB(n_layers, mmse, U, fn): solve phase. */']
    for m in ('EQ_KRE(a, b, c, d, f)', 'EQ_KA(a, b, c, d, f)', 'EQ_KB(a, b, c, f)'):
        n = m.split('(')[0]
        L += ['#ifndef %s' % n, '#define %s' % m, '#define %s_DEFAULT' % n, '#endif']
    for kind, NR, NL, MMSE, name, U in tab:
        if kind == 're':
            L.append('EQ_KRE(%d, %d, %d, %d, %s)' % (NR, NL, MMSE, U, name))
        elif kind == 'a':
            L.append('EQ_KA(%d, %d, %d, %d, %s)' % (NR, NL, MMSE, U, name))
        else:
            L.append('EQ_KB(%d, %d, %d, %s)' % (NL, MMSE, U, name))
    for n in ('EQ_KRE', 'EQ_KA', 'EQ_KB'):
        L += ['#ifdef %s_DEFAULT' % n, '#undef %s' % n, '#undef %s_DEFAULT' % n, '#endif']
    open(path, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    only = [tuple(int(c) for c in a.split('x')) for a in sys.argv[1:]]
    model = 'the Cortex-A55 issue rules measured on silicon (HwMachine, cpu-dsp #9); loads as LDR D + LDR X + INS' \
        if _es.HW else "llvm-mca's Cortex-A55 rules, LDR Q loads: the set for out-of-order cores"
    print('// Generated by eq/tools/gen_eq_a55.py (EQ_MODEL=%s). Do not edit.' % ('hw' if _es.HW else 'mca'))
    print('// Scheduled with %s.' % model)
    print('// Regenerate: EQ_MODEL=%s eq/tools/gen_eq_a55.py > eq/src/eq_%s.S (writes eq_%s.h)' %
          ('hw' if _es.HW else 'mca', SET, SET))
    print('\t.text')
    tab = []
    for NR, NL in CONFIGS:
        if only and (NR, NL) not in only:
            continue
        for MMSE in ([0] if NL == 1 else [0, 1]):
            cand = []
            for U, piped, st2 in variants(NR, NL):
                if _es.HW and st2:
                    continue
                try:
                    r = gen(NR, NL, MMSE, U, piped, st2, 1)
                except RuntimeError as e:
                    sys.stderr.write('%dx%d: %s\n' % (NR, NL, e))
                    r = None
                if r is None:
                    continue
                sys.stderr.write('%dx%d mmse=%d U=%d piped=%d st2=%d: %.2f cycles/RE (model)\n' %
                                 (NR, NL, MMSE, U, piped, st2, r[2]))
                cand.append((r[2], (U, piped, st2), r))
            cand.sort(key=lambda c: c[0])
            best = None
            if _es.HW:
                best = cand[0][2] if cand else None
            else:
                for _, (U, piped, st2), _r in cand[:2]:
                    r = gen(NR, NL, MMSE, U, piped, st2, 1, do_polish=True)
                    if best is None or r[2] < best[2]:
                        best = r
            if best:
                print('\n'.join(best[3]))
                tab.append(('re', NR, NL, MMSE, best[0], best[1]))
    # two-phase kernels for 3 and 4 layers: Gram/matched filter (4 rx), solve
    for NR, NL in ((4, 3), (4, 4)):
        if only and (NR, NL) not in only:
            continue
        for MMSE in (0, 1):
            for ph in ('A2', 'B'):
                best = None
                for U in (1, 2):
                    try:
                        r = gen(NR, NL, MMSE, U, False, False, 1, do_polish=not _es.HW, phase=ph)
                    except RuntimeError:
                        r = None
                    if r is None:
                        continue
                    sys.stderr.write('%dx%d mmse=%d phase %s U=%d: %.2f cycles/RE\n' % (NR, NL, MMSE, ph, U, r[2]))
                    if best is None or r[2] < best[2]:
                        best = r
                if best:
                    print('\n'.join(best[3]))
                    tab.append(('a' if ph == 'A2' else 'b', NR, NL, MMSE, best[0], best[1]))
    if os.environ.get('EQ_GROUPED', '1') == '1':
        gen_grouped(only, tab)
    print('\t.section\t.note.GNU-stack,"",%progbits')
    sys.stderr.write('kernels: %s\n' % ' '.join('%s/U%d' % (t[4], t[5]) for t in tab))
    if not only:
        write_header(tab)


GCONFIGS = [(1, 1), (2, 1), (4, 1), (2, 2), (4, 2), (4, 4)]


def gen_grouped(only, tab):
    """Grouped-channel kernels: Gram (GA), W (GB, or GB1 + GB2 for 4 layers)
    per block of four groups, and the apply kernels (GX) for 4 and 12 REs
    per group. Printed to stdout; tab gets ('g', ...) entries."""
    for NR, NL in GCONFIGS:
        if only and (NR, NL) not in only:
            continue
        for MMSE in ([0] if NL == 1 else [0, 1]):
            if NL >= 3:
                gen_shared(NR, NL, MMSE, tab)
                continue
            phases = ['GB'] if NL == 1 else ['GAB']
            res = []
            for ph in phases:
                best = None
                for U in (1, 2):
                    try:
                        r = gen(NR, NL, MMSE, U, False, False, 1, phase=ph)
                    except RuntimeError:
                        r = None
                    if r and (best is None or r[2] < best[2]):
                        best = r
                res.append(best)
            if any(r is None for r in res):
                sys.stderr.write('grouped %dx%d mmse=%d: W kernels not schedulable, C path\n' % (NR, NL, MMSE))
                continue
            for ph, r in zip(phases, res):
                print('\n'.join(r[3]))
                tab.append(('g' + ph.lower(), NR, NL, MMSE, r[0], r[1]))
                sys.stderr.write('grouped %dx%d mmse=%d %s U=%d: %.0f cycles per block\n' %
                                 (NR, NL, MMSE, ph, r[1], r[2] * 4))
        for m in (1, 3):
            if NL >= 3:
                break
            try:
                r = gen(NR, NL, 1, 1, False, False, 1, phase='GX', m=m)
            except RuntimeError:
                r = None
            if r is None:
                sys.stderr.write('grouped %dx%d apply, %d REs per group: C path\n' % (NR, NL, 4 * m))
                continue
            print('\n'.join(r[3]))
            tab.append(('gx', NR, NL, m, r[0], r[1]))
            sys.stderr.write('grouped %dx%d apply %d REs per group: %.2f cycles per RE\n' %
                             (NR, NL, 4 * m, r[2] * 4 / (16 * m)))


def gen_shared(NR, NL, MMSE, tab):
    """Shared-factor grouped kernels (3-4 layers): GAH, GSB, GS for 4 and 12 REs."""
    for ph, m in (('GAH', 1), ('GSB', 1), ('GS', 1), ('GS', 3)):
        best = None
        for U in ((1, 2) if ph != 'GS' else (1,)):
            try:
                r = gen(NR, NL, MMSE, U, False, False, 1, phase=ph, m=m)
            except RuntimeError:
                r = None
            if r and (best is None or r[2] < best[2]):
                best = r
        if best is None:
            sys.stderr.write('shared %dx%d mmse=%d %s: C path\n' % (NR, NL, MMSE, ph))
            continue
        print('\n'.join(best[3]))
        sys.stderr.write('shared %dx%d mmse=%d %s m=%d U=%d: %.2f\n' % (NR, NL, MMSE, ph, m, best[1], best[2]))


def write_header(tab, path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'eq_a55.h')
    with open(path, 'w') as f:
        f.write('/* Generated by eq/tools/gen_eq_a55.py with eq_a55.S. Do not edit.\n'
                ' * EQ_A55(n_rx, n_layers, mmse, U, function) */\n')
        f.write('#ifndef EQ_A55B\n#define EQ_A55B(n_layers, mmse, U, function)\n#define EQ_A55B_DEFAULT\n#endif\n')
        for NR, NL, MMSE, name, U in tab:
            if NR == 0:
                f.write('EQ_A55B(%d, %d, %d, %s)\n' % (NL, MMSE, U, name))
            else:
                f.write('EQ_A55(%d, %d, %d, %d, %s)\n' % (NR, NL, MMSE, U, name))
        f.write('#ifdef EQ_A55B_DEFAULT\n#undef EQ_A55B\n#undef EQ_A55B_DEFAULT\n#endif\n')
