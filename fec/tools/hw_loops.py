#!/usr/bin/env python3
"""Steady-state cycles of the loops in AArch64 assembly files under
a55sched.HwMachine, the Cortex-A55 issue rules measured on silicon
(companion of fec/tools/mca_loops.py, which asks llvm-mca).

  fec/tools/hw_loops.py [-f regex] [-u x8,x6] file.S ...

-u lists base registers whose accesses are not naturally aligned (they
block issue on the A55); all others are taken as aligned.
"""
import argparse
import re

import a55sched
from a55sched import VEC, HwMachine, Op
from mca_loops import loops

LAT = dict((k, v[0]) for k, v in VEC.items())
LAT.update({'ushl': 2, 'orr': 1, 'addp': 3, 'tbl': 4, 'cmtst': 3, 'ushr': 2, 'pmull': 4,
            'pmull2': 4, 'ext': 4, 'cmlt': 2, 'umin': 2, 'umax': 2, 'bif': 4, 'bit': 4,
            'zip1': 2, 'zip2': 2, 'uzp1': 2, 'uzp2': 2, 'not': 1, 'neg': 2})


def regs(s):
    out = []
    for m in re.finditer(r'\b([vqdsbhxw])(\d+)\b', s):
        out.append(('v' if m.group(1) in 'vqdsbh' else 'x') + m.group(2))
    return out


def parse(ln, unaligned):
    t = ln.split('//')[0].strip()
    mn, _, ops = t.partition('\t') if '\t' in t else t.partition(' ')
    ops = ops.strip()
    args = [a.strip() for a in re.split(r',(?![^\[]*\])(?![^{]*})', ops)] if ops else []
    base = re.search(r'\[(x\d+)', ops)
    blk = 1 if base and base.group(1) in unaligned else 0
    wb = re.search(r'\[(x\d+)[^\]]*\](!|,\s*(#|x))', ops)
    res = []
    if mn.startswith('b') or mn in ('cbz', 'cbnz', 'tbz', 'tbnz', 'ret'):
        o = Op(mn, t, [], regs(ops), lat=1, br=1)
        res.append(o)
    elif mn in ('ldr', 'ldur', 'ldp'):
        q = args[0].startswith('q')
        dst = regs(args[0]) + (regs(args[1]) if mn == 'ldp' else [])
        src = regs(','.join(a for a in args if a.startswith('[')))
        n = 2 if mn == 'ldp' else 1
        for k in range(n):
            o = Op('ldr', ('ldr\tq{d0n}' if q else 'ldr\td{d0n}'), [dst[k]], src,
                   lat=5 if q else 4, ld=1)
            o.blk = (2 if q else 1) * blk
            res.append(o)
    elif mn in ('str', 'stur', 'stp', 'st1'):
        q = args[0].startswith('q') or '16b' in args[0]
        n = 2 if mn == 'stp' else 1
        for k in range(n):
            o = Op('str', t, [], regs(ops), lat=1, st=1 if q else 0)
            if not q:
                o.st = 1
            o.blk = blk
            res.append(o)
    elif mn == 'ins' or mn == 'mov' and '.d[' in ops:
        res.append(Op('ins', t, regs(args[0]), regs(ops), lat=2, alu=1))
    elif re.search(r'\bv\d+\.', ops) or (args and args[0][:1] in 'qd' and mn not in ('fmov',)):
        o = Op(mn, t, regs(args[0]), regs(','.join(args[1:])) + (regs(args[0]) if mn in ('bsl', 'bif', 'bit', 'ins') else []),
               lat=LAT.get(mn, 3), fp=2)
        res.append(o)
    elif mn in ('madd', 'msub', 'mul', 'smaddl', 'umaddl'):
        res.append(Op(mn, t, regs(args[0]), regs(','.join(args[1:])), lat=3, mac=1))
    else:
        dst = regs(args[0]) if args and mn not in ('cmp', 'cmn', 'tst') else []
        src = regs(','.join(args[1:] if dst else args))
        o = Op(mn, t, dst + (['nzcv'] if mn.endswith('s') or mn in ('cmp', 'cmn', 'tst') else []),
               src, lat=3 if mn != 'mov' else 1, alu=1)
        res.append(o)
    if wb and not mn.startswith('b'):
        res[-1].dst = list(res[-1].dst) + ['x' + wb.group(1)[1:]]
    return res


def hw_cycles(blk_lines, unaligned, iters=4):
    ins = []
    for ln in blk_lines:
        for o in parse(ln, unaligned):
            ins.append((o, [r for r in o.src], [r for r in o.dst]))
    m = HwMachine()
    start = 0
    for it in range(iters):
        if it == iters - 1:
            start = m.t
        for o, sr, dr in ins:
            t = m.earliest(o, sr)
            m.issue(o, t, sr, dr)
    end = m.t
    return end - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-f', '--filter', default='')
    ap.add_argument('-u', '--unaligned', default='')
    ap.add_argument('files', nargs='+')
    a = ap.parse_args()
    un = set(x for x in a.unaligned.split(',') if x)
    print('%-28s %4s %5s %8s' % ('function', 'loop', 'insns', 'hw'))
    for f in a.files:
        for fn, lab, blk in loops(f):
            if a.filter and not re.search(a.filter, fn):
                continue
            print('%-28s %4s %5d %8d' % (fn, lab, len(blk), hw_cycles(blk, un)))


if __name__ == '__main__':
    main()
