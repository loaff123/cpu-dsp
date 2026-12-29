#!/usr/bin/env python3
"""Generate src/fir_a55.S: the 16-output by-element FIR block, scheduled
for the Cortex-A55 with the repository's fec/tools/a55sched.py under the issue
rules measured on silicon (HwMachine, fec/docs/design.md; GEN_MODEL=mca for
llvm-mca's rules).

  void filt_fir16_a55(const float *x, const float *r, long np, float *y,
                      const float *acc);

Sixteen complex outputs: y[j] = acc[j] + sum_{u < 8 np} r[u] x[j + u],
j = 0..15 (cf32, interleaved), np >= 1 passes of eight taps. The eight
accumulators (two outputs each) take one FMLA by element per tap, so a
pass is 64 FMLAs over 22 windows [x(s), x(s+1)], s = 0..21, and two tap
vectors.

Measured A55 rules this schedule relies on: LDR Q blocks ASIMD issue for
two cycles, so every 16-byte load (windows, taps) is LDR D + LDR X + INS,
each part of which pairs with an FMLA (the windows are 8-byte aligned:
complex float); FMLA by element is a q-form op, one per cycle in the first
slot; no in-order write-back stall. The loop is software pipelined: while
a pass's FMLAs run, the next pass's windows and taps load into the
registers their last readers have released (all 32 vector registers are
in use: 8 accumulators, 22 windows, 2 tap vectors).

Usage: tools/gen_fir_a55.py > src/fir_a55.S
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fec', 'tools'))
import a55sched  # noqa: E402
from a55sched import Block, Op, finalize, fmt, improve, schedule, sim_cost  # noqa: E402

HW = a55sched.HW = os.environ.get('GEN_MODEL', 'hw') == 'hw'
SEARCH = 300
NW = 22         # windows per pass


def build(b, kind, listed=False):
    """pro: load pass 0. body: FMLAs of pass i, loads of pass i + 1.
    epi: FMLAs of the last pass."""
    uses_old = {}

    def use(op, *vals):
        for v in vals:
            uses_old.setdefault(v, []).append(op)

    def load16(d, base, off, tag):
        if not HW:
            f = 'ldr\tq{d0n}, [{s0}, #%d]' % off if off % 16 == 0 else 'ldur\tq{d0n}, [{s0}, #%d]' % off
            o = b.add(Op('ldr', f, [d], [base], lat=3, ld=1))
            o.redef = d
            use(o, base)
            return
        lo = b.add(Op('ldr', 'ldr\td{d0n}, [{s0}, #%d]' % off, [d], [base], lat=4, ld=1))
        lo.redef = d
        use(lo, base)
        hi = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #%d]' % (off + 8), ['t' + tag], [base], lat=3, ld=1))
        use(hi, base)
        o = b.add(Op('ins', 'ins\t{d0}.d[1], {s1}', [d], [d, 't' + tag], lat=2, alu=1))
        o.redef = d

    if kind != 'pro':
        for k in range(8):
            h = 'H%d' % (k // 4)
            for p in range(8):
                w = 'W%d' % (2 * p + k)
                o = b.add(Op('fmla', 'fmla\t{d0}.4s, {s1}.4s, {s2}.s[%d]' % (k % 4), ['A%d' % p],
                             ['A%d' % p, w, h], lat=4, fp=2))
                o.redef = 'A%d' % p
                use(o, 'A%d' % p, w, h)
    if kind != 'epi' and listed:
        # pass-list variant: X, R point at the next pass; then fetch the
        # pointers of the pass after it from the list P
        for s in range(NW):
            load16('W%d' % s, 'X', 8 * s, 'w%d' % s)
        load16('H0', 'R', 0, 'h0')
        load16('H1', 'R', 16, 'h1')
        o = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #0]', ['tx'], ['P'], lat=3, ld=1))
        use(o, 'P')
        o = b.add(Op('add', 'add\t{d0}, {s0}, {s1}', ['X'], ['tx', 'XOFF'], lat=1, alu=1))
        o.redef = 'X'
        o = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #8]', ['R'], ['P'], lat=3, ld=1))
        o.redef = 'R'
        use(o, 'P')
        o = b.add(Op('add', 'add\t{d0}, {s0}, #16', ['P'], ['P'], lat=1, alu=1))
        o.redef = 'P'
    elif kind != 'epi':
        base = 0 if kind == 'pro' else 64
        for s in range(NW):
            load16('W%d' % s, 'X', base + 8 * s, 'w%d' % s)
        tb = 0 if kind == 'pro' else 32
        load16('H0', 'R', tb, 'h0')
        load16('H1', 'R', tb + 16, 'h1')
        if kind == 'body':
            o = b.add(Op('add', 'add\t{d0}, {s0}, #64', ['X'], ['X'], lat=1, alu=1))
            o.redef = 'X'
            o = b.add(Op('add', 'add\t{d0}, {s0}, #32', ['R'], ['R'], lat=1, alu=1))
            o.redef = 'R'
    return uses_old


def gen_loop(name, fixed, vpool, xpool, pre, post, comment, seed, nreg='x2', listed=False):
    def block(kind):
        b = Block()
        u = build(b, kind, listed)
        if kind == 'body':
            b.add(Op('subs', 'subs\t{d0}, {s0}, #1', ['N', 'nzcv'], ['N'], lat=1, alu=1))
            br = b.add(Op('b.ne', 'b.ne\t1b', [], ['nzcv'], lat=1, br=1, ooo=True))
            br.after = set(range(len(b.ops) - 1))
        finalize(b, u)
        return b

    fixed = dict(fixed, N=nreg, nzcv='nzcv')
    rng = random.Random(seed)

    def best_of(kind, tries, steady):
        b = block(kind)
        best = None
        for t in range(tries):
            r = schedule(b, fixed, vpool, xpool, rng, jitter=0.0 if t < 10 else 3.0,
                         fpfirst=t % 2 == 0)
            if r is None:
                continue
            out, m = r
            cost = sim_cost([(o, [reg[v] for v in o.src if v in reg], [reg[v] for v in o.dst])
                             for o, reg, _ in out], 3) if steady else m.t
            if best is None or cost < best[0]:
                best = (cost, out)
        if best is None:
            raise RuntimeError('schedule failed: ' + name)
        return best

    pro = best_of('pro', 40, False)
    body = best_of('body', 200, True)
    epi = best_of('epi', 40, False)
    for _ in range(2):
        body = improve(body[1], 3, rng, SEARCH * len(body[1]))
    epi = improve(epi[1], 1, rng, SEARCH * len(epi[1]) // 4)
    model = 'measured A55 rules' if HW else 'llvm-mca rules'
    L = ['\t.p2align\t4', '\t.globl\t%s' % name, '\t.hidden\t%s' % name,
         '\t.type\t%s, %%function' % name,
         '%s:\t// %.1f cycles per %s (%s)' % (name, body[0], comment, model)]
    L += pre
    L += [fmt(o, reg) for o, reg, _ in pro[1]]
    L += ['\tsubs\t%s, %s, #1' % (nreg, nreg), '\tb.eq\t2f', '1:']
    L += [fmt(o, reg) for o, reg, _ in body[1]]
    L.append('2:')
    L += [fmt(o, reg) for o, reg, _ in epi[1]]
    L += post
    L += ['\tret', '\t.size\t%s, .-%s' % (name, name)]
    return L, body[0]


def main():
    fixed = {'X': 'x0', 'R': 'x1'}
    for p in range(8):
        fixed['A%d' % p] = 'v%d' % p
    for s in range(NW):
        fixed['W%d' % s] = 'v%d' % (8 + s)
    fixed['H0'] = 'v30'
    fixed['H1'] = 'v31'
    # d8-d15 are callee-saved (AAPCS64): the windows use v8-v29
    pre = ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
           '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    pre += ['\tldr\tq%d, [x4, #%d]' % (p, 16 * p) for p in range(8)]
    post = ['\tstr\tq%d, [x3, #%d]' % (p, 16 * p) for p in range(8)]
    post += ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
             '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #64']
    L, c = gen_loop('filt_fir16_a55', fixed, [], ['x%d' % r for r in range(5, 18)], pre, post,
                    '8 taps x 16 outputs', 1)
    # pass-list variant for the polyphase resamplers:
    #   void filt_firms_a55(const float *const *list, long np, float *y, const float *acc,
    #                       long xoff)
    # list = {x_0, r_0, x_1, r_1, ...}: pass i applies taps r_i[0..7] to the
    # windows at x_i + xoff bytes; one entry past the last is read (not used).
    fixed2 = dict(fixed)
    fixed2.update({'X': 'x6', 'R': 'x7', 'P': 'x0', 'XOFF': 'x4'})
    pre2 = pre[:4] + ['\tldr\tq%d, [x3, #%d]' % (p, 16 * p) for p in range(8)]
    pre2 += ['\tldp\tx6, x7, [x0], #16', '\tadd\tx6, x6, x4']
    post2 = ['\tstr\tq%d, [x2, #%d]' % (p, 16 * p) for p in range(8)] + post[8:]
    L2, c2 = gen_loop('filt_firms_a55', fixed2, [], ['x%d' % r for r in range(8, 18)], pre2, post2,
                      'pass of 8 taps x 16 outputs', 2, nreg='x1', listed=True)
    print('/* Generated by tools/gen_fir_a55.py. Do not edit. */')
    print('\t.text')
    print('\n'.join(L))
    print('\n'.join(L2))
    sys.stderr.write('filt_firms_a55: %.1f cycles per pass (64 FMLA)\n' % c2)
    print('\t.section\t.note.GNU-stack,"",%progbits')
    sys.stderr.write('filt_fir16_a55: %.1f cycles per 8 taps (64 FMLA)\n' % c)


if __name__ == '__main__':
    main()
