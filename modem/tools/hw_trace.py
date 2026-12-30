#!/usr/bin/env python3
"""Cortex-A55 cycles of one library call under the issue rules measured on
silicon (fec/tools/a55sched.py HwMachine, cpu-dsp issue #9), from the same
qemu trace as trace_mca.py.

    hw_trace.py binary args...

The executed instruction stream between the two marker() calls is
classified into HwMachine's kinds and issued in order; latencies are
llvm-mca's A55 latencies (HwMachine measured issue rules, not latencies).
Rules this relies on that are NOT measured yet (cpu-dsp #11) are applied as
assumptions and listed with -v:
  - LD2/LD1 of two q registers: two LDR Q (2 x 2 load cycles);
  - ST1/ST2/ST3/ST4 of k q registers: k STR Q; of k d registers: k/2;
  - ST1 of one d register, STR D, STR B/H/S: one STR Q;
  - TBL/TBX with 1-4 table registers, d-form ASIMD ops (8b/4h/2s),
    SQXTN/SQXTN2: one q-form ASIMD op each;
  - ASIMD latencies: llvm-mca's A55 numbers.
Prints instructions and cycles.
"""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fec', 'tools'))
import trace_mca  # noqa: E402
from a55sched import HwMachine  # noqa: E402

REG = re.compile(r'\b([vqdsbhxw])(\d+)\b|\bsp\b')
LIST = re.compile(r'\{\s*v(\d+)\.(\w+)\s*(?:-\s*v(\d+)\.\w+)?((?:\s*,\s*v\d+\.\w+)*)\s*\}')
ACC = {'mla', 'mls', 'saba', 'uaba', 'sqrdmlah', 'sqrdmlsh', 'bsl', 'bit', 'bif', 'sqxtn2', 'uqxtn2',
       'sqxtun2', 'xtn2', 'fmla', 'fmls', 'tbx', 'ins', 'sqshrn2', 'sqrshrn2', 'shrn2', 'rshrn2',
       'smlal', 'smlal2', 'umlal', 'umlal2', 'sdot', 'udot', 'sadalp', 'uadalp', 'ssra', 'usra', 'sli', 'sri'}


class HOp:
    def __init__(s, k, lat, blk=0):
        s.k, s.lat, s.blk = k, lat, blk

    def kind(s):
        return s.k


def regname(m):
    if m.group(0) == 'sp':
        return 'sp'
    c, n = m.group(1), int(m.group(2))
    return ('v%d' if c in 'vqdsbh' else 'x%d') % n


def parse(ins):
    """(mnemonic, [dst regs], [src regs], nregs in list, list is d-form)."""
    ins = ins.strip()
    mn, _, ops = ins.partition('\t')
    mn = mn.strip()
    ops = ops.strip()
    lst, nlist, dform = [], 0, False
    m = LIST.search(ops)
    if m:
        a = int(m.group(1))
        dform = m.group(2) in ('8b', '4h', '2s', '1d')
        if m.group(3):
            lst = ['v%d' % i for i in range(a, int(m.group(3)) + 1)]
        else:
            lst = ['v%d' % a] + ['v%d' % int(x) for x in re.findall(r'v(\d+)', m.group(4) or '')]
        nlist = len(lst)
        ops = ops[:m.start()] + ops[m.end():]
    regs = [regname(x) for x in REG.finditer(ops)]
    wb = bool(re.search(r'\],\s*#?-?\w+$', ops) or ops.endswith('!'))
    base = None
    mem = re.search(r'\[\s*(x\d+|sp)', ops)
    if mem:
        base = mem.group(1)
    if mn.startswith(('st', 'stp', 'str', 'stur')) and not mn.startswith(('stxr',)):
        src = lst + [r for r in regs]
        dst = [base] if wb and base else []
    elif mn.startswith(('ld', 'ldr', 'ldp', 'ldur')):
        if lst:
            dst = lst
            src = [base] if base else []
        else:
            dst = [r for r in regs if r != base][:2 if mn.startswith('ldp') else 1]
            src = [base] if base else []
        if wb and base:
            dst = dst + [base]
    elif mn in ('cmp', 'cmn', 'tst') or mn.startswith('b') or mn in ('ret', 'br'):
        dst, src = (['nzcv'] if mn in ('cmp', 'cmn', 'tst') else []), regs + (['nzcv'] if mn.startswith('b.') or mn in ('bne', 'beq', 'bcc', 'bcs', 'bls', 'bhi') else [])
    else:
        dst = regs[:1]
        src = regs[1:] + (regs[:1] if mn in ACC or (mn == 'mov' and '[' in ins) else [])
    return mn, dst, src, nlist, dform, ins


def classify(mn, ins, nlist, dform, lat):
    """HwMachine op(s) for one instruction."""
    q = bool(re.search(r'\bq\d+\b', ins)) or (nlist and not dform)
    if mn.startswith(('ld1', 'ld2', 'ld3', 'ld4', 'ldr', 'ldp', 'ldur')):
        if nlist:
            n = nlist if not dform else max(1, nlist // 2)
            return [HOp('L', lat)] * n
        if mn == 'ldp' and q:
            return [HOp('L', lat)] * 2
        return [HOp('L' if q else 'l', lat)]
    if mn.startswith(('st1', 'st2', 'st3', 'st4', 'str', 'stp', 'stur')):
        if nlist:
            n = nlist if not dform else max(1, nlist // 2)
            return [HOp('S', 0)] * n
        if mn == 'stp' and q:
            return [HOp('S', 0)] * 2
        return [HOp('S', 0)]
    if re.search(r'\bv\d+\.', ins) or mn in ('sqxtn', 'sqxtn2', 'fmov') and 'v' in ins:
        if mn in ('ins',) or (mn == 'mov' and re.search(r'v\d+\.\w\[\d+\],\s*[wx]', ins)):
            return [HOp('i', lat)]
        if mn in ('umov', 'smov', 'fmov') or (mn == 'mov' and re.match(r'mov\s+[wx]', ins)):
            return [HOp('v', lat)]
        return [HOp('v', lat)]
    if mn in ('madd', 'msub', 'mul'):
        return [HOp('m', lat), HOp('m', 0)]   # ~2 cycles (measured)
    if mn in ('smaddl', 'umaddl', 'smull', 'umull'):
        return [HOp('m', lat)]
    if mn.startswith('b') or mn in ('ret', 'br', 'cbz', 'cbnz', 'tbz', 'tbnz'):
        return [HOp('b', 1)]
    return [HOp('a', lat)]


def latencies(lines):
    """llvm-mca A55 latency of each distinct instruction text."""
    uniq = list(dict.fromkeys(lines))
    src = '\n'.join(uniq) + '\n'
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=cortex-a55', '-iterations=1',
                        '-resource-pressure=false', '-timeline=false', '-mattr=+aes'],
                       input=src, capture_output=True, text=True)
    lat = {}
    rows = [l for l in r.stdout.split('\n') if re.match(r'\s*\d+\s+\d+\s+[\d.]+', l)]
    for u, row in zip(uniq, rows):
        lat[u] = int(row.split()[1])
    return lat


def hw_cycles(body):
    lines = [b.strip() for b in body]
    lat = latencies(lines)
    m = HwMachine()
    for l in lines:
        mn, dst, src, nlist, dform, ins = parse(l)
        ops = classify(mn, ins, nlist, dform, lat.get(l, 1))
        for j, o in enumerate(ops):
            sr = src if j == 0 else []
            dr = dst if j == len(ops) - 1 else []
            t = m.earliest(o, sr)
            m.issue(o, t, sr, dr)
    return m.t + 1


def main():
    argv = sys.argv[1:]
    ins, marker = trace_mca.disasm(argv[0])
    seq = trace_mca.trace(argv, marker)
    body = [ins[pc] for pc in seq if pc in ins]
    print('instructions %d hw-a55 %d' % (len(body), hw_cycles(body)))


if __name__ == '__main__':
    main()
