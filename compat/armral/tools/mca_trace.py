#!/usr/bin/env python3
"""llvm-mca cycle estimates of cpu-dsp vs ArmRAL per bench case.

Runs `compat_bench trace <index>` under qemu-aarch64 (-cpu cortex-a55 for
the A55 model, -cpu neoverse-n1 for the big-core models, so run-time
kernel selection picks the matching code), with one instruction per
translation block and exec logging streamed through a FIFO, cuts the
executed PC stream at the calls of marker() into [cpu-dsp, ArmRAL], maps
PCs to instructions (objdump) and feeds each dynamic instruction stream to
llvm-mca as one straight-line block (as tools/a55_trace.py in cpu-fec).
Caches and branch prediction are not modelled.

  mca_trace.py compat_bench [index ...]     (default: all cases)

Prints one line per case: instructions and cycles for both libraries on
cortex-a55, cortex-a78 and neoverse-n1. LLVM 21's cortex-a78 uses the
Cortex-A57 scheduling model; neoverse-n1 is printed as a cross-check.
"""
import os
import re
import subprocess
import sys
import tempfile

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


def main():
    binary = sys.argv[1]
    names = subprocess.run([binary, 'list'], capture_output=True, text=True).stdout.splitlines()
    idx = [int(a) for a in sys.argv[2:]] or list(range(len(names)))
    ins, marker = disasm(binary)
    print('%-12s %-44s %9s | %22s | %22s | %22s' % ('family', 'case', 'insns c/A', 'A55 cyc cpu-dsp/ArmRAL',
                                                  'A78 cyc cpu-dsp/ArmRAL', 'N1 cyc cpu-dsp/ArmRAL'))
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
            if len(res) < 3:
                continue
            cells = ['%9d/%-9d %4.2fx' % (res[c][0], res[c][1], res[c][1] / max(res[c][0], 1))
                     for c in ('cortex-a55', 'cortex-a78', 'neoverse-n1')]
            print('%-12s %-44s %5.2f | %s | %s | %s' % (fam, name, ninsn[0] / max(ninsn[1], 1), *cells))
            sys.stdout.flush()


if __name__ == '__main__':
    main()
