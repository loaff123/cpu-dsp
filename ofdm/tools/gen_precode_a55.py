#!/usr/bin/env python3
"""Generate ofdm/src/precode_a55_asm.S: cf32 and cs16 precoding of 1-4
layers onto a group of 4 or 2 ports, scheduled for the Cortex-A55 with fec/tools/a55sched.py's
HwMachine (the issue rules measured on silicon, cpu-dsp issue #9).

  void ofdm_pc<NP>_l<L>_a55(const float *const *x, float *const *y,
                            const float *w, long n2);
  void ofdm_pc16_<NP>_l<L>_a55(const int16_t *const *x, int16_t *const *y,
                               const int16x8_t *w, long n4);   (see gen16)

x[0..L-1] layer buffers, y[0..NP-1] port buffers (interleaved cf32), w the NP
weight rows with stride Lp = L rounded up to even (complex), n2 >= 1
iterations of 2 REs (4-port kernels) or 4 REs (2-port kernels, two steps
unrolled for more independent FMLA chains). Same arithmetic, in the same order, as PK(group) in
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fec', 'tools'))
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


XR2 = ['v25', 'v26', 'v27', 'v28']       # second step's layer vectors (U = 2)


def build(b, kind, L, NP=4, U=1):
    """U steps of 2 REs per iteration (U = 2 gives the 2-port groups twice
    the independent FMLA chains)."""
    uses = {}

    def use(op, *vals):
        for v in vals:
            uses.setdefault(v, []).append(op)
    X = lambda l, u: 'X%d_%d' % (l, u)
    if kind != 'pro':
        for u in range(U):
            xs = []
            for l in range(L):
                r = 'r%d_%dv' % (l, u)
                b.add(vop('rev64', 'rev64\t{d0}.4s, {s0}.4s', [r], [X(l, u)], 4))
                sv = 's%d_%dv' % (l, u)
                b.add(vop('eor', 'eor\t{d0}.16b, {s0}.16b, {s1}.16b', [sv], [r, 'SG'], 1))
                xs.append(sv)
            for q in range(NP):
                t = 'a%d_%d_0v' % (q, u)
                b.add(vop('fmul', 'fmul\t{d0}.4s, {s0}.4s, {s1}.s[0]', [t], [X(0, u), 'WL%d' % q], 4))
                terms = [(xs[0], 'WL', 1)]
                for l in range(1, L):
                    wreg = 'WL' if l < 2 else 'WH'
                    lane = 2 * (l % 2)
                    terms += [(X(l, u), wreg, lane), (xs[l], wreg, lane + 1)]
                for k, (src, wreg, lane) in enumerate(terms):
                    t2 = 'a%d_%d_%dv' % (q, u, k + 1)
                    o = vop('fmla', 'fmla\t{d0}.4s, {s1}.4s, {s2}.s[%d]' % lane, [t2],
                            [t, src, '%s%d' % (wreg, q)], 4)
                    o.tied = True
                    b.add(o)
                    t = t2
                if U == 1:
                    o = b.add(Op('str', 'str\tq{s0n}, [{s1}], #16', ['Y%d' % q], [t, 'Y%d' % q],
                                 lat=1, st=1, ooo=True))
                    o.redef = 'Y%d' % q
                else:
                    o = b.add(Op('str', 'str\tq{s0n}, [{s1}, #%d]' % (16 * u), [], [t, 'Y%d' % q],
                                 lat=1, st=1, ooo=True))
                use(o, 'Y%d' % q)
        if U > 1:
            for q in range(NP):
                o = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % (16 * U), ['Y%d' % q], ['Y%d' % q], lat=3, alu=1))
                o.redef = 'Y%d' % q
    if kind != 'epi':
        for l in range(L):
            for u in range(U):
                hi = 't%d_%d' % (l, u)
                o = b.add(Op('ldr', 'ldr\td{d0n}, [{s0}, #%d]' % (16 * u), [X(l, u)], ['P%d' % l], lat=4, ld=1))
                o.redef = X(l, u)
                use(o, 'P%d' % l)
                o = b.add(Op('ldr', 'ldr\t{d0}, [{s0}, #%d]' % (16 * u + 8), [hi], ['P%d' % l], lat=4, ld=1))
                use(o, 'P%d' % l)
                o = b.add(Op('ins', 'ins\t{d0}.d[1], {s1}', [X(l, u)], [X(l, u), hi], lat=2))
                o.tied = True
                o.redef = X(l, u)
                use(o, X(l, u))
            o = b.add(Op('add', 'add\t{d0}, {s0}, #%d' % (16 * U), ['P%d' % l], ['P%d' % l], lat=3, alu=1))
            o.redef = 'P%d' % l
    return uses


# by-element .h operands must be v0-v15
WA = ['v4', 'v5', 'v6', 'v7']                            # (a0, b0, a1, b1, ...) per port
WB = ['v%d' % (8 + k) for k in range(16)]                # (-b, b, ...) per (port, layer)
VTEMP16 = ['v%d' % r for r in range(24, 32)]


def build16(b, kind, L, NP):
    """cs16: x interleaved int16 (4 REs per vector); w x = a x + B rev32(x)
    with SQRDMULH/SQRDMLAH (first term SQRDMULH = SQRDMLAH onto zero)."""
    uses = {}

    def use(op, *vals):
        for v in vals:
            uses.setdefault(v, []).append(op)
    if kind != 'pro':
        xr = []
        for l in range(L):
            r = 'r%dv' % l
            b.add(vop('rev32', 'rev32\t{d0}.8h, {s0}.8h', [r], ['X%d' % l], 4))
            xr.append(r)
        for q in range(NP):
            t = 'a%d_0v' % q
            b.add(vop('sqrdmulh', 'sqrdmulh\t{d0}.8h, {s0}.8h, {s1}.h[0]', [t], ['X0', 'WA%d' % q], 4))
            terms = [('B', xr[0], 'WB%d_0' % q)]
            for l in range(1, L):
                terms += [('A', 'X%d' % l, 2 * l), ('B', xr[l], 'WB%d_%d' % (q, l))]
            for k, (tp, src, w) in enumerate(terms):
                t2 = 'a%d_%dv' % (q, k + 1)
                if tp == 'A':
                    o = vop('sqrdmlah', 'sqrdmlah\t{d0}.8h, {s1}.8h, {s2}.h[%d]' % w, [t2], [t, src, 'WA%d' % q], 4)
                else:
                    o = vop('sqrdmlah', 'sqrdmlah\t{d0}.8h, {s1}.8h, {s2}.8h', [t2], [t, src, w], 4)
                o.tied = True
                b.add(o)
                t = t2
            o = b.add(Op('str', 'str\tq{s0n}, [{s1}], #16', ['Y%d' % q], [t, 'Y%d' % q], lat=1, st=1, ooo=True))
            o.redef = 'Y%d' % q
            use(o, 'Y%d' % q)
    if kind != 'epi':
        for l in range(L):
            hi = 't%d' % l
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


def gen16(L, NP):
    """void ofdm_pc16_<NP>_l<L>_a55(const int16_t *const *x, int16_t *const *y,
    const int16x8_t *w, long n4): w = WA[NP] then WB[NP][L] (16 bytes each),
    n4 >= 1 steps of 4 REs."""
    fixed = {'N': 'x3'}
    for l in range(L):
        fixed['X%d' % l] = XR[l]
        fixed['P%d' % l] = 'x%d' % (4 + l)
    for q in range(NP):
        fixed['WA%d' % q] = WA[q]
        fixed['Y%d' % q] = 'x%d' % (8 + q)
        for l in range(L):
            fixed['WB%d_%d' % (q, l)] = WB[q * L + l]
    pre = ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
           '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    pre += ['\tldr\tx%d, [x0, #%d]' % (4 + l, 8 * l) for l in range(L)]
    pre += ['\tldr\tx%d, [x1, #%d]' % (8 + q, 8 * q) for q in range(NP)]
    pre += ['\tldr\tq%s, [x2, #%d]' % (WA[q][1:], 16 * q) for q in range(NP)]
    pre += ['\tldr\tq%s, [x2, #%d]' % (WB[q * L + l][1:], 16 * (NP + q * L + l))
            for q in range(NP) for l in range(L)]
    L_, cost = gen_loop('ofdm_pc16_%d_l%d_a55' % (NP, L), lambda b, kind: build16(b, kind, L, NP), fixed,
                        VTEMP16, ['x%d' % r for r in range(12, 16)], pre, '4 REs x %d ports' % NP,
                        60 + L + NP, nreg='x3')
    k = len(L_) - 1 - L_[::-1].index('\tret')
    L_[k:k] = ['\tldp\td10, d11, [sp, #16]', '\tldp\td12, d13, [sp, #32]',
               '\tldp\td14, d15, [sp, #48]', '\tldp\td8, d9, [sp], #64']
    return L_, cost


def gen(L, NP=4, U=1):
    fixed = {'SG': SG, 'N': 'x3'}
    for l in range(L):
        fixed['X%d_0' % l] = XR[l]
        if U > 1:
            fixed['X%d_1' % l] = XR2[l]
        fixed['P%d' % l] = 'x%d' % (4 + l)
    for q in range(NP):
        fixed['WL%d' % q] = WL[q]
        fixed['WH%d' % q] = WH[q]
        fixed['Y%d' % q] = 'x%d' % (8 + q)
    lp = (L + 1) & ~1
    pre = ['\tstp\td8, d9, [sp, #-64]!', '\tstp\td10, d11, [sp, #16]',
           '\tstp\td12, d13, [sp, #32]', '\tstp\td14, d15, [sp, #48]']
    for l in range(L):
        pre.append('\tldr\tx%d, [x0, #%d]' % (4 + l, 8 * l))
    pre += ['\tldr\tx%d, [x1, #%d]' % (8 + q, 8 * q) for q in range(NP)]
    for q in range(NP):
        pre.append('\tldr\tq%d, [x2, #%d]' % (16 + q, 8 * lp * q))
        if L > 2:
            pre.append('\tldr\tq%d, [x2, #%d]' % (20 + q, 8 * lp * q + 16))
    pre += ['\tmovi\tv24.2d, #0', '\tmov\tw12, #0x80000000', '\tins\tv24.s[0], w12',
            '\tins\tv24.s[2], w12']
    vt = [v for v in VTEMP if v not in XR2] if U > 1 else VTEMP
    L_, cost = gen_loop('ofdm_pc%d_l%d_a55' % (NP, L), lambda b, kind: build(b, kind, L, NP, U), fixed, vt,
                        ['x%d' % r for r in range(12, 16)], pre, '%d REs x %d ports' % (2 * U, NP),
                        40 + L + NP, nreg='x3')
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
    for NP in (4, 2):
        for L in (1, 2, 3, 4):
            U = 2 if NP == 2 else 1         # n2 is even for the 2-port kernels
            lines, c = gen(L, NP, U)
            out += lines
            costs.append('cf32 %dp L=%d %.0f/%dRE' % (NP, L, c, 2 * U))
    for NP in (4, 2):
        for L in (1, 2, 3, 4):
            lines, c = gen16(L, NP)
            out += lines
            costs.append('cs16 %dp L=%d %.0f/4RE' % (NP, L, c))
    out += ['#endif', '#if defined(__linux__) && defined(__ELF__)',
            '\t.section\t.note.GNU-stack,"",%progbits', '#endif']
    print('\n'.join(out))
    sys.stderr.write('cycles: ' + ', '.join(costs) + '\n')


if __name__ == '__main__':
    main()
