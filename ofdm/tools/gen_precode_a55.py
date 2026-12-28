#!/usr/bin/env python3
"""Generate ofdm/src/precode_a55_asm.S: cf32 precoding of 1-4 layers onto a
group of 4 ports, scheduled for the Cortex-A55 with tools/a55sched.py's
HwMachine (the issue rules measured on silicon, cpu-dsp issue #9).

  void ofdm_pc4_l<L>_a55(const float *const *x, float *const *y,
                          const float *w, long n2);

x[0..L-1] layer buffers, y[0..3] port buffers (interleaved cf32), w the 4
weight rows with stride Lp = L rounded up to even (complex), n2 >= 1 steps
of 2 REs. Same arithmetic, in the same order, as PK(group) in
precode_kern.h: w x = a x + b xs, xs = REV64(x) with lanes 0 and 2
negated; t = FMUL(x0, a0), then FMLA in layer order.

The loop is software pipelined over two stages: one iteration computes
step i and loads step i + 1. Loads are LDR D + LDR X + INS (each pairs
behind an ASIMD op under the measured rules; LDR Q would hold the load
pipe and block ASIMD issue for two cycles); stores are STR Q.

Unmeasured rules this depends on (issue #11): FMUL/FMLA by element,
REV64 and EOR q-form issue like the measured EOR (one per cycle, first
slot); FMLA latency 4 (llvm-mca); load-to-use 4 for LDR D/X, INS 2;
buffers 8-byte aligned.

Usage: python3 ofdm/tools/gen_precode_a55.py > ofdm/src/precode_a55_asm.S
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import a55sched  # noqa: E402
a55sched.HW = os.environ.get('GEN_MODEL', 'hw') == 'hw'
from a55sched import Op  # noqa: E402
from gen_enc_a55 import gen_loop  # noqa: E402

XR = ['v0', 'v1', 'v2', 'v3']            # loaded layer vectors (loop-carried)
WL = ['v16', 'v17', 'v18', 'v19']        # (a0, b0, a1, b1) per port
WH = ['v20', 'v21', 'v22', 'v23']        # (a2, b2, a3, b3) per port
SG = 'v24'
VTEMP = ['v%d' % r for r in list(range(4, 16)) + list(range(25, 32))]


def vop(mn, f, d, s, lat):
    return Op(mn, f, d, s, lat=lat, fp=2)


def build(b, kind, L):
    uses = {}

    def use(op, *vals):
        for v in vals:
            uses.setdefault(v, []).append(op)
    if kind != 'pro':
        # compute the step loaded last iteration
        xs = []
        for l in range(L):
            r = 'r%dv' % l
            b.add(vop('rev64', 'rev64\t{d0}.4s, {s0}.4s', [r], ['X%d' % l], 4))
            s = 's%dv' % l
            b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [s], [r, 'SG'], 1))
            xs.append(s)
        for q in range(4):
            t = 'a%d_0v' % q
            b.add(vop('fmul', 'fmul\t{d0}.4s, {s0}.4s, {s1}.s[0]', [t], ['X0', 'WL%d' % q], 4))
            terms = [('X0', None, 0)] + [(xs[0], 'WL', 1)]
            for l in range(1, L):
                wreg = 'WL' if l < 2 else 'WH'
                lane = 2 * (l % 2)
                terms += [('X%d' % l, wreg, lane), (xs[l], wreg, lane + 1)]
            terms = [(xs[0], 'WL', 1)] + terms[2:]
            k = 0
            for src, wreg, lane in terms:
                k += 1
                t2 = 'a%d_%dv' % (q, k)
                o = vop('fmla', 'fmla\t{d0}.4s, {s1}.4s, {s2}.s[%d]' % lane, [t2],
                        [t, src, '%s%d' % (wreg, q)], 4)
                o.tied = True
                b.add(o)
                t = t2
            o = b.add(Op('str', 'str\tq{s0n}, [{s1}], #16', ['Y%d' % q], [t, 'Y%d' % q], lat=1, st=1, ooo=True))
            o.redef = 'Y%d' % q
            use(o, 'Y%d' % q)
    if kind != 'epi':
        # load the next step
        for l in range(L):
            hi = 't%d' % l
            # the low half goes straight into the loop-carried register
            o = b.add(Op('ldr', 'ldr\td{d0n}, [{s0}]', ['X%d' % l], ['P%d' % l], lat=4, ld=1))
            o.redef = 'X%d' % l
            use(o, 'P%d' % l)
            o = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #8]', [hi], ['P%d' % l], lat=4, ld=1))
            use(o, 'P%d' % l)
            o = b.add(Op('ins', 'ins\t{d0}.d[1], {s1}', ['X%d' % l], ['X%d' % l, hi], lat=2))
            o.tied = True
            o.redef = 'X%d' % l
            use(o, 'X%d' % l)
            o = b.add(Op('add', 'add\t{d0}, {s0}, #16', ['P%d' % l], ['P%d' % l], lat=3, alu=1))
            o.redef = 'P%d' % l
    return uses


def gen(L):
    fixed = {'SG': SG, 'N': 'x3'}
    for l in range(L):
        fixed['X%d' % l] = XR[l]
        fixed['P%d' % l] = 'x%d' % (4 + l)
    for q in range(4):
        fixed['WL%d' % q] = WL[q]
        fixed['WH%d' % q] = WH[q]
        fixed['Y%d' % q] = 'x%d' % (8 + q)
    lp = (L + 1) & ~1
    pre = ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
           '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    for l in range(L):
        pre.append('\tldr\tx%d, [x0, #%d]' % (4 + l, 8 * l))
    pre += ['\tldp\tx8, x9, [x1]', '\tldp\tx10, x11, [x1, #16]']
    for q in range(4):
        pre.append('\tldr\tq%d, [x2, #%d]' % (16 + q, 8 * lp * q))
        if L > 2:
            pre.append('\tldr\tq%d, [x2, #%d]' % (20 + q, 8 * lp * q + 16))
    pre += ['\tmovi\tv24.2d, #0', '\tmov\tw12, #0x80000000', '\tins\tv24.s[0], w12',
            '\tins\tv24.s[2], w12']
    L_, cost = gen_loop('ofdm_pc4_l%d_a55' % L, lambda b, kind: build(b, kind, L), fixed, VTEMP,
                        ['x%d' % r for r in range(12, 16)], pre, '2 REs x 4 ports', 40 + L, nreg='x3')
    # restore callee-saved d8-d15 before the final ret
    k = len(L_) - 1 - L_[::-1].index('\tret')
    L_[k:k] = ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
               '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #64']
    return L_, cost


def main():
    out = ['// Generated by ofdm/tools/gen_precode_a55.py (%s). Do not edit.' % (
        'HwMachine: A55 issue rules measured on silicon' if a55sched.HW else 'llvm-mca A55 rules'),
        '#if defined(__aarch64__)', '\t.text']
    costs = []
    for L in (1, 2, 3, 4):
        lines, c = gen(L)
        out += lines
        costs.append('L=%d %.1f' % (L, c))
    out += ['#endif', '#if defined(__linux__) && defined(__ELF__)',
            '\t.section\t.note.GNU-stack,"",%progbits', '#endif']
    print('\n'.join(out))
    sys.stderr.write('cycles per 2 REs x 4 ports: ' + ', '.join(costs) + '\n')


if __name__ == '__main__':
    main()
