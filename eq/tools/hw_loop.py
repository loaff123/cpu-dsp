#!/usr/bin/env python3
"""Cycles per iteration of a loop of an assembly file under two Cortex-A55
models: the issue rules measured on silicon (fec/tools/a55sched.py HwMachine,
cpu-dsp issue #9) and llvm-mca -mcpu=cortex-a55 (plus cortex-a78 and
neoverse-n1).

  eq/tools/hw_loop.py file.S function [REs per iteration]

The loop is the one between the label "1:" after `function:` and its
"b.ne 1b". Latencies the probes have not measured (FP arithmetic, LD1R,
LD2/ST2, STR D; issue #11) are llvm-mca's.
"""
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fec', 'tools'))
import a55sched  # noqa: E402

FPV = ('fmul', 'fmla', 'fmls', 'fadd', 'fsub', 'fmax', 'fmin', 'frecpe', 'frecps', 'frsqrte',
       'frsqrts', 'fneg', 'uzp1', 'uzp2', 'zip1', 'zip2', 'dup', 'mov', 'trn1', 'trn2', 'ext')
LAT = {'uzp1': 2, 'uzp2': 2, 'zip1': 2, 'zip2': 2, 'trn1': 2, 'trn2': 2, 'mov': 1, 'dup': 3, 'ext': 2}


def regs(ops):
    out = []
    for tok in re.findall(r'\b([vqdsxw])(\d+)\b', ops):
        out.append(('v' if tok[0] in 'vqds' else 'x') + tok[1])
    return out


def parse_all(line):
    """One assembly line -> list of a55sched.Op (LDP/STP Q and multi-register
    LD1/ST1 become one op per q register)."""
    line = line.strip()
    mn, _, ops = line.partition('\t') if '\t' in line else line.partition(' ')
    ops = ops.strip()
    r = regs(ops.replace('1b', ''))
    simd = bool(re.search(r'\bv\d+\.(16b|8h|4s|2d|8b|4h|2s|1d|b|h|s|d)\b', ops))
    if mn.startswith('b.') or mn in ('b', 'br', 'blr', 'bl', 'ret', 'cbnz', 'cbz', 'tbz', 'tbnz'):
        return [a55sched.Op(mn, line, [], r, lat=1, br=1, ooo=True)]
    if not r:
        return [a55sched.Op(mn, line, [], [], lat=1, alu=1)]
    if mn in ('ldp', 'stp') and ops.startswith('q'):
        k = [a55sched.Op(mn, ('q{' if mn == 'ldp' else '') + line, [r[i]] if mn == 'ldp' else [],
                         r[2:] if mn == 'ldp' else [r[i]] + r[2:], lat=4, ld=mn == 'ldp', st=mn == 'stp',
                         ooo=mn == 'stp') for i in (0, 1)]
        return k
    if mn.startswith('ld'):
        nq = len(re.findall(r'v\d+\.(?:16b|8h|4s|2d)', ops.split(']')[0])) if '{' in ops else 0
        q = (mn in ('ldr', 'ldur') and ops.startswith('q')) or (mn in ('ld1', 'ld2', 'ld3', 'ld4') and nq > 0)
        dsts = r[:max(nq, 1)] if '{' in ops else r[:1 if mn not in ('ldp',) else 2]
        srcs = [x for x in r if x not in dsts]
        if q and nq > 1:
            return [a55sched.Op(mn, 'q{' + line, [d], srcs, lat=4, ld=1) for d in dsts]
        return [a55sched.Op(mn, ('q{' if q else '') + line, dsts, srcs, lat=3, ld=1)]
    if mn.startswith('st'):
        nq = len(re.findall(r'v\d+\.(?:16b|8h|4s|2d)', ops.split(']')[0])) if '{' in ops else 0
        n = max(1, nq) if mn != 'stp' else 2
        return [a55sched.Op(mn, line, [], r, lat=1, st=1, ooo=True) for _ in range(n)]
    if mn in ('ins', 'mov') and re.match(r'v\d+\.[bhsd]\[\d\], [wx]\d+$', ops):
        return [a55sched.Op('ins', line, [r[0]], r, lat=2)]   # INS from a GPR (objdump: mov)
    if mn == 'ins' and 'v' in r[0] and r[-1].startswith('x'):
        return [a55sched.Op('ins', line, [r[0]], r, lat=2)]
    if simd or mn in FPV and r[0].startswith('v'):
        acc = mn in ('fmla', 'fmls', 'mla', 'mls', 'sqrdmlah', 'bsl', 'bit', 'bif', 'ins', 'mov') and \
            ('[' in ops or mn in ('fmla', 'fmls', 'mla', 'mls', 'sqrdmlah', 'bsl', 'bit', 'bif'))
        src = r[1:] + ([r[0]] if acc else [])
        return [a55sched.Op(mn, line, [r[0]], src, lat=LAT.get(mn, 4), fp=2)]
    if mn.startswith('f') or mn in ('scvtf', 'ucvtf', 'fcvtzs', 'fcvtzu'):
        return [a55sched.Op(mn, line, [r[0]], r[1:], lat=4, fp=1)]
    if mn in ('madd', 'msub', 'mul', 'smaddl', 'umaddl', 'smull', 'umull'):
        return [a55sched.Op(mn, line, [r[0]], r[1:], lat=3, mac=1)]
    dst = [r[0]]
    if mn in ('subs', 'adds', 'ands', 'cmp', 'cmn', 'tst', 'ccmp'):
        dst = (dst if mn not in ('cmp', 'cmn', 'tst', 'ccmp') else []) + ['nzcv']
    src = r[1:] if mn not in ('cmp', 'cmn', 'tst', 'ccmp') else r
    if mn in ('csel', 'csinc', 'cset', 'adc', 'sbc'):
        src = src + ['nzcv']
    return [a55sched.Op(mn, line, dst, src, lat=1, alu=1)]


def parse(line):
    return parse_all(line)[0]


def loop_lines(path, fn):
    L = open(path).read().split('\n')
    i = [k for k, l in enumerate(L) if l.startswith(fn + ':')][0]
    j = L.index('1:', i)
    k = j + 1
    while not L[k].startswith('\tb.ne\t1b'):
        k += 1
    return [l for l in L[j + 1:k + 1] if l.startswith('\t') and not l.startswith('\t.')]


def hw_cycles(lines, iters=4):
    ops = [o for l in lines if l.strip() and not l.strip().endswith(':') for o in parse_all(l)]
    for o in ops:
        if o.mn.startswith('b.'):
            o.src = ['nzcv']
    ins = [(o, list(o.src), list(o.dst)) for o in ops]
    old = a55sched.HW
    a55sched.HW = True
    try:
        return a55sched.sim_cost(ins, iters)
    finally:
        a55sched.HW = old


def mca_cycles(lines, mcpu):
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False) as f:
        f.write('.Lt:\n' + '\n'.join(l.replace('1b', '.Lt') for l in lines) + '\n')
        fn = f.name
    try:
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + mcpu, '-iterations=200', fn],
                           capture_output=True, text=True)
    finally:
        os.unlink(fn)
    return int(re.search(r'Total Cycles:\s+(\d+)', r.stdout).group(1)) / 200


def main():
    path, fn = sys.argv[1], sys.argv[2]
    per = float(sys.argv[3]) if len(sys.argv) > 3 else 1
    lines = loop_lines(path, fn)
    hw = hw_cycles(lines)
    out = ['A55-hw %.2f' % (hw / per)]
    for m in ('cortex-a55', 'cortex-a78', 'neoverse-n1'):
        out.append('%s %.2f' % (m, mca_cycles(lines, m) / per))
    print('%s: %d insns, cycles per RE: %s' % (fn, len(lines), '  '.join(out)))


if __name__ == '__main__':
    main()
