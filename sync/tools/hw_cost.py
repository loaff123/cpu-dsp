#!/usr/bin/env python3
"""Cycles per iteration of a straight-line AArch64 loop body under the
Cortex-A55 issue rules measured on silicon (fec/tools/a55sched.py HwMachine),
for comparing schedules: hw_cost.py file.s [iters]

Latencies (only dependences matter to HwMachine; most are not measured on
silicon yet, see sync/docs/design.md): SDOT/MUL/MLA 4, other q-form ASIMD 2
(conversions, FP multiplies 4), LDR Q 5, LDR D 4, LDR X/W 3, INS from GPR 2,
ALU 1 (3 when feeding an address, as gen_ldpc_a55.py), MADD 3.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fec', 'tools'))
import a55sched  # noqa: E402

a55sched.HW = True
VLAT = {'sdot': 4, 'udot': 4, 'mul': 4, 'mla': 4, 'mls': 4, 'fmla': 4, 'fmul': 4, 'fmls': 4, 'scvtf': 4,
        'fcvtzs': 4, 'smull': 4, 'smlal': 4, 'umull': 4, 'sqrdmulh': 4, 'sqrdmlah': 4, 'sqrdmlsh': 4}


def regs(ops):
    return re.findall(r'\b([qvdsxwb])(\d+)\b', ops)


def norm(kind, n):
    return ('v' if kind in 'qvdsb' else 'x') + n


def parse(lines, unaligned=None):
    """unaligned: regex; a load or store whose operands match it is not
    8-byte aligned (16 for STR Q) and gets HwMachine's issue block."""
    ins = []
    for ln in lines:
        ln = ln.split('//')[0].strip()
        if not ln or ln.endswith(':') or ln.startswith('.'):
            continue
        parts = ln.split(None, 1)
        mn = parts[0]
        ops = parts[1] if len(parts) > 1 else ''
        if mn == 'mov' and re.match(r'v\d+\.[bhsd]\[\d+\], [wx]', ops):
            mn = 'ins'      # objdump prints INS from a GPR as MOV
        rs = [norm(k, n) for k, n in regs(ops.replace('xzr', '').replace('wzr', ''))]
        o = a55sched.Op(mn, ln, [], [])
        src, dst = [], []
        if mn in ('ldr', 'ldur', 'ldp', 'ld1', 'ld2', 'ldrb', 'ldrh', 'ldrsb', 'ldrsh', 'ldrsw'):
            o.ld = 1
            m = re.match(r'([qdxwsb])', ops.strip().lstrip('{'))
            w = m.group(1) if m else 'x'
            o.fmt = ('q{' if w == 'q' else '') + ln
            o.lat = 5 if w == 'q' else 4 if w == 'd' else 3
            nd = 2 if mn == 'ldp' else 1
            dst, src = rs[:nd], rs[nd:]
            if re.search(r'\]!|\], #', ops):
                dst = dst + [src[0]]
            if unaligned and re.search(unaligned, ops):
                o.blk = 2 if w == 'q' else 1
        elif mn in ('str', 'stur', 'stp', 'st1', 'st2', 'st4'):
            o.st, o.lat, src = 1, 1, rs
            if re.search(r'\]!|\], #', ops):
                dst = [rs[-1]]
        elif mn.startswith('b') and (mn == 'b' or mn.startswith('b.')) or mn in ('cbz', 'cbnz', 'ret'):
            o.br, o.lat, src = 1, 1, rs
        elif mn == 'ins' and 'x' in [k for k, _ in regs(ops)][1:]:
            o.alu, o.lat, dst, src = 1, 2, rs[:1], rs
        elif rs and rs[0][0] == 'v':
            o.fp = 1
            o.lat = VLAT.get(mn, 2)
            dst, src = rs[:1], (rs if mn in ('sdot', 'udot', 'mla', 'mls', 'fmla', 'fmls', 'smlal', 'ins', 'bsl',
                                             'sqrdmlah', 'sqrdmlsh') else rs[1:])
        elif mn in ('madd', 'msub', 'mul'):
            o.mac, o.lat, dst, src = 1, 3, rs[:1], rs[1:]
        else:
            o.alu, o.lat = 1, 3 if mn in ('add', 'sub') else 1
            if mn in ('cmp', 'tst', 'cmn'):
                src = rs
            else:
                dst, src = rs[:1], rs[1:]
            if mn in ('subs', 'adds', 'cmp', 'tst', 'cmn'):
                dst = dst + ['nzcv']
        if o.br and mn.startswith('b.'):
            src = src + ['nzcv']
        ins.append((o, src, dst))
    return ins


def cost(lines, iters=20, unaligned=None):
    return a55sched.sim_cost(parse(lines, unaligned), iters)


if __name__ == '__main__':
    a = sys.argv[1:]
    ua = None
    if a and a[0] == '--unaligned':
        ua, a = a[1], a[2:]
    lines = open(a[0]).read().splitlines()
    print('%.1f' % cost(lines, int(a[1]) if len(a) > 1 else 20, ua))
