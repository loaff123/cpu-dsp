#!/usr/bin/env python3
"""llvm-mca cycle estimates of cpu-dsp vs ArmRAL per bench case.

Runs `compat_bench trace <index>` under qemu-aarch64 (-cpu cortex-a55 for
the A55 model, -cpu neoverse-n1 for the big-core models, so run-time
kernel selection picks the matching code), with one instruction per
translation block and exec logging streamed through a FIFO, cuts the
executed PC stream at the calls of marker() into [cpu-dsp, ArmRAL], maps
PCs to instructions (objdump) and feeds each dynamic instruction stream to
llvm-mca as one straight-line block (as fec/tools/a55_trace.py in cpu-fec).
Caches and branch prediction are not modelled.

  mca_trace.py compat_bench [index ...]     (default: all cases)

Prints one line per case: instructions and cycles for both libraries on
cortex-a55, cortex-a78 and neoverse-n1. LLVM 21's cortex-a78 uses the
Cortex-A57 scheduling model; neoverse-n1 is printed as a cross-check.
A second Cortex-A55 estimate ("A55hw") runs the same A55 instruction
stream through fec/tools/a55sched.py's HwMachine, the issue rules measured on
real A55 silicon (no in-order write-back; LDR Q / STR Q next to ASIMD),
with instruction kinds and latencies from a coarse classifier below and
all accesses assumed aligned.
"""
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'fec', 'tools'))
try:
    import a55sched
except ImportError:                      # older checkouts: no HwMachine
    a55sched = None

_Q = re.compile(r'\bv\d+\.(16b|8h|4s|2d)|\bq\d+\b')
_VREG = re.compile(r'\b[vqdsbh](\d+)\b|\bv(\d+)\.')
_XREG = re.compile(r'\b[xw](\d+|zr)\b|\bsp\b')


_ACC = ('fmla', 'fmls', 'mla', 'mls', 'smlal', 'umlal', 'smlsl', 'umlsl', 'sqdmlal', 'sqdmlsl',
        'sqrdmlah', 'sqrdmlsh', 'bsl', 'bit', 'bif', 'ins', 'ssra', 'usra', 'srsra', 'ursra', 'sadalp',
        'uadalp', 'saba', 'uaba', 'sabal', 'uabal', 'sdot', 'udot', 'tbx', 'sli', 'sri', 'fcmla',
        'sqshrn2', 'sqrshrn2', 'xtn2', 'sqxtn2', 'shrn2', 'rshrn2', 'movk')


class _Op:
    __slots__ = ('k', 'lat', 'blk')

    def __init__(s, k, lat):
        s.k, s.lat, s.blk = k, lat, 0

    def kind(s):
        return s.k


def classify(text):
    """(ops, sources, destinations) of one instruction for HwMachine."""
    parts = text.strip().split(None, 1)
    mn = parts[0]
    ops = parts[1] if len(parts) > 1 else ''
    regs = []
    for m in re.finditer(r'\b([vqdsbhxw])(\d+)\b|\bsp\b|\b[xw]zr\b', ops):
        if m.group(1) is None:
            continue
        c = m.group(1)
        regs.append(('v' if c in 'vqdsbh' else 'x') + m.group(2))
    q = bool(_Q.search(ops))
    first, rest = (regs[:1], regs[1:])
    if mn.startswith(_ACC):                  # destination is also read
        rest = regs
    if mn.startswith('ld'):
        nq = len(re.findall(r'\bq\d+|\bv\d+\.(?:16b|8h|4s|2d)', ops.split('[')[0]))
        if q:
            return [_Op('L', 4) for _ in range(max(nq, 1))], [r for r in regs if r[0] == 'x'], \
                [r for r in regs if r[0] == 'v']
        dst = regs[:2] if mn.startswith('ldp') else regs[:1]
        return [_Op('l', 3)], [r for r in regs if r not in dst], dst
    if mn.startswith('st'):
        nq = len(re.findall(r'\bq\d+|\bv\d+\.(?:16b|8h|4s|2d)', ops.split('[')[0]))
        if q:
            return [_Op('S', 1) for _ in range(max(nq, 1))], regs, []
        return [_Op('a', 1)], regs, []
    if mn in ('b', 'br', 'blr', 'bl', 'ret', 'cbz', 'cbnz', 'tbz', 'tbnz') or mn.startswith('b.'):
        return [_Op('b', 1)], regs, []
    if mn in ('ins', 'dup', 'mov', 'fmov') and regs and regs[0][0] == 'v' and any(r[0] == 'x' for r in regs[1:]):
        return [_Op('i', 3)], rest, first
    if mn in ('fdiv', 'fsqrt'):              # iterative divider (Cortex-A55 TRM)
        dbl = bool(re.search(r'\bd\d+|\.2d', ops))
        return [_Op('v' if q else 'a', (22 if dbl else 13) * (2 if q else 1))], rest, first
    if q:
        lat = 4 if mn.startswith(('f', 'scvtf', 'ucvtf', 'sqdm', 'sqrdm', 'mul', 'mla', 'mls', 'smull',
                                  'umull', 'smlal', 'umlal', 'smlsl', 'pmull', 'tbl')) else 3
        if mn.startswith(('st', 'ld')):
            lat = 4
        return [_Op('v', lat)], rest, first
    if mn in ('mul', 'madd', 'msub', 'smull', 'umull', 'smaddl', 'umaddl', 'smsubl', 'umulh', 'smulh',
              'mneg', 'sdiv', 'udiv'):
        return [_Op('m', 12 if 'div' in mn else 3)], rest, first
    if regs and regs[0][0] == 'v':            # 64-bit ASIMD / scalar FP
        return [_Op('a', 4 if mn.startswith('f') else 3)], rest, first
    if mn in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn'):
        return [_Op('a', 1)], regs, ['nzcv']
    if mn.startswith(('csel', 'csinc', 'csinv', 'csneg', 'cset', 'adc', 'sbc')):
        return [_Op('a', 1)], rest + ['nzcv'], first
    if mn.endswith('s') and mn[:-1] in ('add', 'sub', 'and', 'bic'):
        return [_Op('a', 1)], rest, first + ['nzcv']
    return [_Op('a', 1)], rest, first


def hw_cycles(texts):
    if a55sched is None or not hasattr(a55sched, 'HwMachine'):
        return -1
    m = a55sched.HwMachine()
    cache = {}
    last = 0
    for t in texts:
        c = cache.get(t)
        if c is None:
            c = cache[t] = classify(t)
        ops, src, dst = c
        for o in ops:
            u = m.earliest(o, src)
            m.issue(o, u, src, dst)
            last = max(last, u + 1)
    return max(last, max(m.ready.values(), default=0))

MODELS = [('cortex-a55', 'cortex-a55', ['cortex-a55']),
          ('neoverse-n1', 'neoverse-n1', ['cortex-a78', 'neoverse-n1'])]


def disasm(binary):
    dis = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    ins, marker, cur = {}, None, None
    for line in dis.splitlines():
        m = re.match(r'^([0-9a-f]+) <(.*)>:$', line)
        if m:
            cur = m.group(2)
            if cur == 'marker':
                marker = int(m.group(1), 16)
            continue
        m = re.match(r'^\s+([0-9a-f]+):\t(\S+)\s*(.*)$', line)
        if not m:
            continue
        pc, mn, ops = int(m.group(1), 16), m.group(2), m.group(3)
        ops = re.sub(r'\s*//.*$', '', ops)
        ops = re.sub(r'\s*<[^>]*>', '', ops)
        if mn in ('b', 'bl', 'adr', 'adrp') or mn.startswith('b.'):
            ops = re.sub(r'(^|, )[0-9a-f]+$', r'\1.Lt', ops)
        elif mn in ('cbz', 'cbnz', 'tbz', 'tbnz'):
            ops = re.sub(r', [0-9a-f]+$', ', .Lt', ops)
        elif mn.startswith('ldr') and re.search(r', [0-9a-f]+$', ops):
            ops = re.sub(r', [0-9a-f]+$', ', .Lt', ops)
        if mn == 'bl':
            mn = 'b'
        elif mn == 'blr':
            mn = 'br'
        elif mn == 'ret':
            mn, ops = 'br', 'x30'
        elif mn in ('ldapr', 'ldar', 'ldaxr', 'ldxr'):
            mn = 'ldr'
        elif mn in ('stlr', 'stlxr', 'stxr'):
            continue
        ins[pc] = '\t%s\t%s' % (mn, ops) if ops else '\t' + mn
    return ins, marker


def trace(binary, case, qcpu, marker, td):
    fifo = os.path.join(td, 'q.fifo')
    if os.path.exists(fifo):
        os.unlink(fifo)
    os.mkfifo(fifo)
    p = subprocess.Popen(['qemu-aarch64', '-cpu', qcpu, '-one-insn-per-tb', '-d', 'exec,nochain',
                          '-D', fifo, binary, 'trace', str(case)], stdout=subprocess.DEVNULL)
    segs, cur, seen = [], None, 0
    with open(fifo) as f:
        for line in f:
            if not line.startswith('Trace'):
                continue
            pc = int(line.split('[')[1].split('/')[1], 16)
            if pc == marker:
                seen += 1
                if cur is not None:
                    segs.append(cur)
                cur = [] if seen < 3 else None
                continue
            if cur is not None:
                cur.append(pc)
    p.wait()
    return segs                          # [cpu-dsp, ArmRAL]


def mca(seq, ins, cpu, td):
    body = [ins[pc] for pc in seq if pc in ins]
    src = os.path.join(td, 't.s')
    with open(src, 'w') as f:
        f.write('.Lt:\n' + '\n'.join(body) + '\n')
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=1',
                        '-mattr=+aes,+fullfp16,+rdm,+dotprod', src], capture_output=True, text=True)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    return len(body), int(m.group(1)) if m else -1


def hw(seq, ins):
    return hw_cycles([ins[pc] for pc in seq if pc in ins])


def main():
    binary = sys.argv[1]
    names = subprocess.run([binary, 'list'], capture_output=True, text=True).stdout.splitlines()
    idx = [int(a) for a in sys.argv[2:]] or list(range(len(names)))
    ins, marker = disasm(binary)
    print('%-12s %-44s %9s | %22s | %22s | %22s | %22s' % ('family', 'case', 'insns c/A', 'A55 cyc cpu-dsp/ArmRAL',
                                                  'A78 cyc cpu-dsp/ArmRAL', 'N1 cyc cpu-dsp/ArmRAL',
                                                  'A55hw cyc cpu-dsp/ArmRAL'))
    with tempfile.TemporaryDirectory() as td:
        for i in idx:
            _, fam, name = names[i].split('\t')
            res = {}
            ninsn = None
            for qcpu, _, cpus in MODELS:
                segs = trace(binary, i, qcpu, marker, td)
                if len(segs) != 2:
                    print('%-12s %-44s trace failed' % (fam, name))
                    break
                for cpu in cpus:
                    a = mca(segs[0], ins, cpu, td)
                    b = mca(segs[1], ins, cpu, td)
                    res[cpu] = (a[1], b[1])
                    if cpu == 'cortex-a55':
                        ninsn = (a[0], b[0])
                        res['hw'] = (hw(segs[0], ins), hw(segs[1], ins))
            if len(res) < 4:
                continue
            cells = ['%9d/%-9d %4.2fx' % (res[c][0], res[c][1], res[c][1] / max(res[c][0], 1))
                     for c in ('cortex-a55', 'cortex-a78', 'neoverse-n1', 'hw')]
            print('%-12s %-44s %5.2f | %s | %s | %s | %s' % (fam, name, ninsn[0] / max(ninsn[1], 1), *cells))
            sys.stdout.flush()


if __name__ == '__main__':
    main()
