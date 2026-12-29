#!/usr/bin/env python3
"""Generate modem/src/qam_a55.S: the square-QAM soft demappers (cs16 ->
int8, block noise variance, scale exponent 0), exact max-log and the
approximate (slope-1) form, as AArch64 assembly scheduled for the
Cortex-A55 with fec/tools/a55sched.py against the issue rules measured on
silicon (HwMachine, cpu-dsp #9).

The arithmetic is that of qam_neon16() / approx_neon16() (demod_qam.c,
demod_qam_approx.c): the same instructions on the same values, so the
results are bit-identical to the C model (test_modem checks it). Each
function

    void dsp_qam_a55_<x|a><m>(const dsp_cs16_t *x, int8_t *llr, size_t nit, const int16x8_t *k)

processes nit >= 1 iterations of U blocks of 8 symbols (U per kernel, in
dsp_qam_a55_u[]); k holds the constant vectors in the order of
consts() below, built by qam_a55_consts() in demod_qam.c.

Usage: modem/tools/gen_qam_a55.py [tries] > modem/src/qam_a55.S
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'fec', 'tools'))
import a55sched  # noqa: E402
from a55sched import Block, Op, finalize, fmt, improve, schedule, sim_cost  # noqa: E402

a55sched.HW = True
SEARCH = int(os.environ.get('GEN_SEARCH', '400'))

LAT = {'sqdmulh': 4, 'sqrdmulh': 4, 'mls': 4, 'mla': 4, 'sshr': 2, 'cmlt': 2, 'cmgt': 2, 'bsl': 4,
       'sqxtn': 4, 'sqxtn2': 4, 'smax': 2, 'smin': 2, 'sqabs': 4, 'sqsub': 3, 'sqadd': 3, 'sub': 2, 'sabd': 3}


def qam_d(m):
    return 1 / math.sqrt({1: 2, 2: 10, 3: 42, 4: 170, 5: 682}[m])


def jshift(m):
    """s of dsp_qam_par[m] (gen_nr_const.py)."""
    one = 8192 >> (m != 1)
    d = qam_d(m)
    s = 0
    while round((1 << (s + 1)) * 16384.0 / (d * one)) <= 32767:
        s += 1
    return s


def consts(m, exact):
    """Names of the constant vectors, in table order."""
    T = [(1 << (m - k - 1)) - 1 for k in range(m)]
    c = []
    if exact and any(t >= 3 for t in T):
        c.append('K0')          # lanes: R, D
    c += ['M', 'MN'] + ['C%d' % k for k in range(1, m)]
    if exact and any(t == 1 for t in T):
        c += ['C2P', 'C2N']
    if exact:
        c += ['TT%d' % k for k in range(m) if T[k] >= 3] + ['WW%d' % k for k in range(m) if T[k] >= 3]
    if not exact:
        c.append('ZERO')
    c.append('N127')
    return c


def vop(b, mn, fmt_, d, src, tied=False, after=()):
    o = b.add(Op(mn, fmt_, [d], list(src), lat=LAT[mn], fp=2))
    o.tied = tied
    o.after |= set(after)
    return o


def build(m, U, exact, split):
    """One loop iteration: U blocks of 8 symbols."""
    b = Block()
    T = [(1 << (m - k - 1)) - 1 for k in range(m)]
    s = jshift(m)
    n = [0]

    def new(p='v'):
        n[0] += 1
        return '%s%d' % (p, n[0])
    loads = []
    for u in range(U):
        outs = [[None, None] for _ in range(m)]
        for h in range(2):
            off = 32 * u + 16 * h
            z0 = new()
            if split:
                lo, th = new(), new('t')
                l1 = b.add(Op('ldr', 'ldr\td{d0n}, [{s0}, #%d]' % off, [lo], ['px'], lat=3, ld=1))
                l2 = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #%d]' % (off + 8), [th], ['px'], lat=3, ld=1))
                ins = b.add(Op('ins', 'ins\t{d0}.d[1], {s1}', [z0], [lo, th], lat=2, alu=1))
                ins.tied = True
                loads += [len(b.ops) - 3, len(b.ops) - 2]
            else:
                b.add(Op('ldr', 'ldr\tq{d0n}, [{s0}, #%d]' % off, [z0], ['px'], lat=3, ld=1))
                loads.append(len(b.ops) - 1)
            z = z0
            if exact and m > 1:
                z = new()
                vop(b, 'sshr', 'sshr\t{d0}.8h, {s0}.8h, #1', z, [z0])
            for pl in range(m):
                t = T[pl] if exact else 0
                last = pl + 1 == m
                if not exact:
                    if pl:      # |z| - C modulo 2^16 (the C model's SABA)
                        a = new()
                        vop(b, 'sabd', 'sabd\t{d0}.8h, {s0}.8h, {s1}.8h', a, [z, 'ZERO'])
                        z = new()
                        vop(b, 'sub', 'sub\t{d0}.8h, {s0}.8h, {s1}.8h', z, [a, 'C%d' % pl])
                    o = new()
                    vop(b, 'sqrdmulh', 'sqrdmulh\t{d0}.8h, {s0}.8h, {s1}.8h', o, [z, 'MN' if pl else 'M'])
                    outs[pl][h] = o
                    continue
                zn = None
                if t == 0:
                    o = new()
                    vop(b, 'sqrdmulh', 'sqrdmulh\t{d0}.8h, {s0}.8h, {s1}.8h', o, [z, 'M'])
                elif t == 1:
                    c1, c, z2, g, o = new(), new(), new(), new(), new()
                    vop(b, 'smax', 'smax\t{d0}.8h, {s0}.8h, {s1}.8h', c1, [z, 'C2N'])
                    vop(b, 'smin', 'smin\t{d0}.8h, {s0}.8h, {s1}.8h', c, [c1, 'C2P'])
                    vop(b, 'sqadd', 'sqadd\t{d0}.8h, {s0}.8h, {s1}.8h', z2, [z, z])
                    if pl:
                        vop(b, 'sqsub', 'sqsub\t{d0}.8h, {s0}.8h, {s1}.8h', g, [c, z2])
                    else:
                        vop(b, 'sqsub', 'sqsub\t{d0}.8h, {s0}.8h, {s1}.8h', g, [z2, c])
                    vop(b, 'sqrdmulh', 'sqrdmulh\t{d0}.8h, {s0}.8h, {s1}.8h', o, [g, 'M'])
                    if not last:
                        a, zn = new(), new()
                        vop(b, 'sqabs', 'sqabs\t{d0}.8h, {s0}.8h', a, [z])
                        if pl + 2 == m:
                            vop(b, 'sqsub', 'sqsub\t{d0}.8h, {s0}.8h, {s1}.8h', zn, ['C%d' % (pl + 1), a])
                        else:
                            vop(b, 'sqsub', 'sqsub\t{d0}.8h, {s0}.8h, {s1}.8h', zn, [a, 'C%d' % (pl + 1)])
                else:
                    uu, q, J0, J, w0, g, ng, Mh, o = (new() for _ in range(9))
                    vop(b, 'sqabs', 'sqabs\t{d0}.8h, {s0}.8h', uu, [z])
                    fold = None
                    if not last:     # the fold reads |z| before MLS overwrites it
                        zn = new()
                        if pl + 2 == m:
                            fold = vop(b, 'sqsub', 'sqsub\t{d0}.8h, {s0}.8h, {s1}.8h', zn, ['C%d' % (pl + 1), uu])
                        else:
                            fold = vop(b, 'sqsub', 'sqsub\t{d0}.8h, {s0}.8h, {s1}.8h', zn, [uu, 'C%d' % (pl + 1)])
                    vop(b, 'sqdmulh', 'sqdmulh\t{d0}.8h, {s0}.8h, {s1}.h[0]', q, [uu, 'K0'])
                    vop(b, 'sshr', 'sshr\t{d0}.8h, {s0}.8h, #%d' % s, J0, [q])
                    vop(b, 'smin', 'smin\t{d0}.8h, {s0}.8h, {s1}.8h', J, [J0, 'TT%d' % pl])
                    after = [b.ops.index(fold)] if fold is not None else []
                    after.append(len(b.ops) - 3)   # the SQDMULH reads |z| too
                    mls = vop(b, 'mls', 'mls\t{d0}.8h, {s1}.8h, {s2}.h[1]', w0, [uu, J, 'K0'], tied=True,
                              after=after)
                    w = new()
                    vop(b, 'smin', 'smin\t{d0}.8h, {s0}.8h, {s1}.8h', w, [w0, 'WW%d' % pl])
                    vop(b, 'mla', 'mla\t{d0}.8h, {s1}.8h, {s2}.8h', g, [w, w, J], tied=True)
                    if pl:
                        vop(b, 'cmgt', 'cmgt\t{d0}.8h, {s0}.8h, #0', ng, [z])
                    else:
                        vop(b, 'cmlt', 'cmlt\t{d0}.8h, {s0}.8h, #0', ng, [z])
                    vop(b, 'bsl', 'bsl\t{d0}.16b, {s1}.16b, {s2}.16b', Mh, [ng, 'MN', 'M'], tied=True)
                    vop(b, 'sqrdmulh', 'sqrdmulh\t{d0}.8h, {s0}.8h, {s1}.8h', o, [g, Mh])
                outs[pl][h] = o
                if zn is not None:
                    z = zn
        # narrow, clamp, store
        ps = []
        for pl in range(m):
            lo, hi = new(), new()
            vop(b, 'sqxtn', 'sqxtn\t{d0}.8b, {s0}.8h', lo, [outs[pl][0]])
            vop(b, 'sqxtn2', 'sqxtn2\t{d0}.16b, {s1}.8h', hi, [lo, outs[pl][1]], tied=True)
            P = 'P%d_%d' % (u, pl)
            vop(b, 'smax', 'smax\t{d0}.16b, {s0}.16b, {s1}.16b', P, [hi, 'N127'])
            ps.append(P)
        if m == 1:
            st = b.add(Op('str', 'str\tq{s0n}, [{s1}], #16', ['pl'], [ps[0], 'pl'], lat=1, st=1))
        else:
            regs = ', '.join('{s%d}.8h' % i for i in range(m))
            st = b.add(Op('st%d' % m, 'st%d\t{{%s}}, [{s%d}], #%d' % (m, regs, m, 16 * m), ['pl'], ps + ['pl'],
                          lat=1, st=1))
        st.redef = 'pl'
        # STn of n q registers: n STR Q worth of store issue (unmeasured
        # rule, cpu-dsp #11); modelled by n-1 phantom store ops after it
        si = len(b.ops) - 1
        for j in range(m - 1):
            ph = b.add(Op('st', '', [], [], lat=1, st=1))
            ph.after |= {si}
            si = len(b.ops) - 1
    add = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % (32 * U), ['px'], ['px'], lat=1, alu=1))
    add.redef = 'px'
    add.after |= set(loads)
    b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['cnt', 'nzcv'], ['cnt'], lat=1, alu=1))
    br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
    br.after = set(range(len(b.ops) - 1))
    b.ops[-1].p1 = b.ops[-2].p1 = True
    finalize(b, {})
    return b


def gen(m, exact, tries):
    best = None
    for U in ((1, 2) if m >= 3 else (2, 4)):
        for split in (False, True):
            cn = consts(m, exact)
            fixed = {}
            nv = 0
            for c in cn:
                fixed[c] = 'v%d' % nv
                nv += 1
            for u in range(U):
                for pl in range(m):
                    fixed['P%d_%d' % (u, pl)] = 'v%d' % (32 - U * m + u * m + pl)
            vpool = ['v%d' % r for r in range(nv, 32 - U * m)]
            if len(vpool) < 6:
                continue
            fixed.update({'px': 'x0', 'pl': 'x1', 'cnt': 'x2', 'nzcv': 'nzcv'})
            xpool = ['x4', 'x5', 'x6', 'x7', 'x8', 'x9', 'x10', 'x11']
            b = build(m, U, exact, split)
            rng = random.Random(m * 10 + exact)
            cand = None
            for k in range(tries):
                r = schedule(b, fixed, vpool, xpool, rng, jitter=0.0 if k < 5 else 3.0, res=(2, 3, 4)[k % 3])
                if r is None:
                    continue
                out, mach = r
                c = steady(out)
                if cand is None or c < cand[0]:
                    cand = (c, out)
            if cand is None:
                continue
            c, out = improve(cand[1], 3, rng, SEARCH * len(cand[1]))
            c = steady(out)
            per = c / (8.0 * U)
            print('%s m=%d U=%d split=%d: %.1f cycles/iteration, %.2f per symbol' %
                  ('exact' if exact else 'approx', m, U, split, c, per), file=sys.stderr)
            if best is None or per < best[0]:
                best = (per, U, out, fixed, cn, split, c)
    return best


def steady(out):
    ins = []
    for o, reg, _ in out:
        sr = [reg[v] for v in o.src if v in reg]
        dr = [reg[v] for v in o.dst]
        ins.append((o, sr, dr))
    return sim_cost(ins, 3)


def emit(name, best):
    per, U, out, fixed, cn, split, c = best
    used = set()
    for o, reg, _ in out:
        for v in o.src + o.dst:
            r = reg.get(v)
            if r and r.startswith('v'):
                used.add(int(r[1:]))
    used |= {int(fixed[x][1:]) for x in fixed if fixed[x].startswith('v')}
    save = sorted(r for r in used if 8 <= r <= 15)
    L = ['\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name, '\t.type\t%s, %%function' % name,
         '%s:\t// U = %d, %.1f cycles per iteration (%.2f per symbol, A55 measured issue rules)' % (name, U, c, per)]
    pairs = [save[i:i + 2] for i in range(0, len(save), 2)]
    frame = 16 * len(pairs)
    if frame:
        L.append('\tsub\tsp, sp, #%d' % frame)
        for k, p in enumerate(pairs):
            if len(p) == 2:
                L.append('\tstp\td%d, d%d, [sp, #%d]' % (p[0], p[1], 16 * k))
            else:
                L.append('\tstr\td%d, [sp, #%d]' % (p[0], 16 * k))
    for i, cname in enumerate(cn):
        L.append('\tldr\tq%s, [x3, #%d]\t// %s' % (fixed[cname][1:], 16 * i, cname))
    L.append('1:')
    L += [fmt(o, reg) for o, reg, _ in out if o.fmt]
    if frame:
        for k, p in enumerate(pairs):
            if len(p) == 2:
                L.append('\tldp\td%d, d%d, [sp, #%d]' % (p[0], p[1], 16 * k))
            else:
                L.append('\tldr\td%d, [sp, #%d]' % (p[0], 16 * k))
        L.append('\tadd\tsp, sp, #%d' % frame)
    L.append('\tret')
    L.append('\t.size\t%s, .-%s' % (name, name))
    return L


def main():
    tries = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = ['// Generated by modem/tools/gen_qam_a55.py; do not edit.',
           '// Square-QAM soft demappers (cs16 -> int8, block scale, exponent 0),',
           '// scheduled for the Cortex-A55 (measured issue rules). See the generator.',
           '#if defined(__aarch64__) && !defined(DSP_MODEM_NO_SIMD)',
           '\t.text']
    us = []
    for exact in (1, 0):
        for m in (1, 2, 3, 4):
            if m == 1 and not exact:
                continue
            best = gen(m, exact, tries)
            name = 'dsp_qam_a55_%s%d' % ('x' if exact else 'a', m)
            out += emit(name, best) + ['']
            us.append((name, best[1]))
    out.append('\t.section\t.rodata')
    out.append('\t.p2align\t2')
    out.append('\t.globl\tdsp_qam_a55_u')
    out.append('\t.hidden\tdsp_qam_a55_u')
    out.append('dsp_qam_a55_u:\t// blocks of 8 symbols per iteration: x1..x4, a2..a4')
    out.append('\t.byte\t' + ', '.join(str(u) for _, u in us))
    out.append('#endif')
    out.append('#if defined(__linux__) && defined(__ELF__)')
    out.append('\t.section\t.note.GNU-stack,"",%progbits')
    out.append('#endif')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
