#!/usr/bin/env python3
"""End-to-end cycle estimate of one library call with llvm-mca.

Runs a static AArch64 binary (tools/filt_trace.c, or bench/armral_filt.c
for ArmRAL) under qemu-aarch64 with one instruction per translation block
and exec logging through a FIFO, keeps the PCs executed between the two
calls of `marker`, maps them to instructions (objdump) and feeds that
dynamic instruction stream to llvm-mca as one straight-line block, once per
-mcpu. Branches become branches to one label, calls and returns plain
branches. Caches and branch prediction are not modelled. (The method of
the cpu-fec fec/tools/a55_trace.py.)

  filt_mca.py [--cpus a55-hw,cortex-a55,cortex-a78] [--div N] [--funcs] binary args...

a55-hw: the same stream under the Cortex-A55 issue rules measured on
silicon (fec/tools/a55sched.py HwMachine through the sort library's
tools/hw_a55.py; latencies from llvm-mca's cortex-a55 table where
a55sched has none; accesses assumed naturally aligned).
a55-hw-addr: a55-hw with the measured penalties of unaligned accesses
(issue #9: LDR Q not 8-byte aligned +2 cycles, 64-bit loads not 8-byte
aligned +1, STR Q not 16-byte aligned +1; smaller and other accesses +1
when not naturally aligned, an assumption). The addresses come from a
second qemu run with register logging (-d cpu), so this column is slower.

Prints the dynamic instruction count and the cycles per CPU model, and,
with --div N, cycles / N (per sample, per PRB, ...).
"""
import collections
import os
import re
import subprocess
import sys
import tempfile


def disasm(binary):
    dis = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    ins, marker, owner, cur = {}, None, {}, None
    for line in dis.splitlines():
        m = re.match(r'^([0-9a-f]+) <(.*)>:$', line)
        if m:
            cur = m.group(2)
            if m.group(2) == 'marker':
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
        elif mn in ('ldapr', 'ldar'):
            mn = 'ldr'
        ins[pc] = '\t%s\t%s' % (mn, ops) if ops else '\t' + mn
        owner[pc] = cur
    if marker is None:
        sys.exit('no marker function')
    return ins, marker, owner


def trace(binary, args):
    ins, marker, owner = disasm(binary)
    seq = []
    with tempfile.TemporaryDirectory(dir=os.environ.get('MCA_TMP')) as td:
        fifo = os.path.join(td, 'q.fifo')
        os.mkfifo(fifo)
        q = subprocess.Popen(['qemu-aarch64', '-cpu', os.environ.get('FILT_QEMU_CPU', 'cortex-a55'), '-one-insn-per-tb',
                              '-d', 'exec,nochain', '-D', fifo, binary] + args,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        state, seen = 0, 0
        with open(fifo) as f:
            for line in f:
                if not line.startswith('Trace'):
                    continue
                pc = int(line.split('[')[1].split('/')[1], 16)
                if pc == marker:
                    seen += 1
                    if seen == 1:
                        state = 1
                        continue
                    break
                if state:
                    seq.append(pc)
        q.kill()
        q.wait()
    global FUNCS
    FUNCS = collections.Counter(owner[pc] for pc in seq if pc in owner)
    global BYFUNC
    BYFUNC = collections.defaultdict(list)
    for pc in seq:
        if pc in ins:
            BYFUNC[owner[pc]].append(ins[pc])
    return [ins[pc] for pc in seq if pc in ins]


def trace_addr(binary, args):
    """PCs and effective data addresses (None for non-memory instructions)
    between the two marker calls, from qemu's per-instruction register log."""
    ins, marker, owner = disasm(binary)
    seq = []
    memre = re.compile(r'\[\s*(x\d+|sp)\s*(?:,\s*#(-?\w+))?\s*(?:,\s*([xw])(\d+)(?:,\s*(lsl|sxtw|uxtw)(?:\s*#(\d+))?)?)?\s*\](!?)')
    with tempfile.TemporaryDirectory(dir=os.environ.get('MCA_TMP')) as td:
        fifo = os.path.join(td, 'q.fifo')
        os.mkfifo(fifo)
        q = subprocess.Popen(['qemu-aarch64', '-cpu', os.environ.get('FILT_QEMU_CPU', 'cortex-a55'), '-one-insn-per-tb',
                              '-d', 'cpu,nochain', '-D', fifo, binary] + args,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        state, seen, regs, pc = 0, 0, {}, None

        def flush():
            if pc is None or pc not in ins:
                return
            m = memre.search(ins[pc])
            addr = None
            if m:
                b = m.group(1)
                base = regs.get('SP' if b == 'sp' else 'X%02d' % int(b[1:]), 0)
                addr = base
                if m.group(2) and m.group(7) == '!' or m.group(2) and '], #' not in ins[pc]:
                    addr = base + int(m.group(2), 0)
                if m.group(3):
                    v = regs.get('X%02d' % int(m.group(4)), 0)
                    if m.group(3) == 'w':
                        v &= 0xffffffff
                        if m.group(5) == 'sxtw' and v & 0x80000000:
                            v -= 1 << 32
                    addr = base + (v << int(m.group(6) or 0))
            seq.append((pc, addr))

        with open(fifo, errors='replace') as f:
            for line in f:
                if line.startswith(' PC='):
                    if state:
                        flush()
                    pc = int(line[4:20], 16)
                    if pc == marker:
                        seen += 1
                        if seen == 1:
                            state = 1
                            pc = None
                            continue
                        pc = None
                        break
                    if not state:
                        continue
                    regs = {}
                if state:
                    for tok in re.findall(r'(X\d\d|SP)=([0-9a-f]+)', line):
                        regs[tok[0]] = int(tok[1], 16)
        q.kill()
        q.wait()
    return [(ins[p], a) for p, a in seq if p in ins]


def hw_addr(pairs):
    """HwMachine cycles with the measured unaligned-access penalties."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, '..', '..', 'sort', 'tools'))
    import hw_a55   # puts fec/tools (a55sched) on the path
    import a55sched
    body = [b for b, _ in pairs]
    lats = mca_lat(body)
    if not lats:
        return None
    m = a55sched.HwMachine()
    for (ln, addr), lat in zip(pairs, lats):
        parts = ln.strip().split(None, 1)
        if not parts:
            continue
        mn, ops = parts[0], parts[1] if len(parts) > 1 else ''
        k, dst, src = hw_a55.classify(mn, ops)
        if mn in a55sched.VEC:
            lat = a55sched.VEC[mn][0]
        nq = 1
        mm = re.search(r'\[\s*(x\d+|sp)\b', ops)
        head = ops[:mm.start()] if mm else ''
        if k in 'LS' and mm and re.search(r'\bq\d+\b|\.(16b|8h|4s|2d)', head):
            nq = max(1, len(hw_a55.regs(head)) if k == 'L' else len([r for r in hw_a55.regs(head) if r.startswith('v')]))
        size = 16 if re.search(r'\bq\d+\b|\.(16b|8h|4s|2d)', head) else \
            8 if re.search(r'\b[dx]\d+\b|\.(8b|4h|2s|1d)', head) else \
            4 if re.search(r'\b[sw]\d+\b', head) else 2 if re.search(r'\bh\d+\b', head) else 1
        if mn.startswith(('ld1', 'st1')) and '[' in head:
            size = 1           # single-lane access
        for j in range(nq):
            d = dst if j == nq - 1 else []
            o = hw_a55.HwOp(k, max(1, lat), d, src)
            if addr is not None and k in 'LlS':
                a = addr + (16 * j if size == 16 else 0)
                if k == 'L':
                    o.blk = 2 if a % 8 else 0
                elif k == 'S' and size == 16:
                    o.blk = 1 if a % 16 else 0
                else:
                    o.blk = 1 if a % min(size, 8) else 0
            m.issue(o, m.earliest(o, src), src, d)
    return m.t + 1


def mca_lat(lines):
    """llvm-mca cortex-a55 latency of each line (for a55-hw)."""
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False, dir=os.environ.get('MCA_TMP')) as f:
        f.write('.Lt:\n' + '\n'.join(lines) + '\n')
        path = f.name
    try:
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=cortex-a55', '-iterations=1',
                            '-mattr=+rdm,+dotprod', '-all-views=false', '-instruction-info', path],
                           capture_output=True, text=True)
    finally:
        os.unlink(path)
    lat, on = [], False
    for ln in r.stdout.splitlines():
        if 'Instructions:' in ln:
            on = True
            continue
        p = ln.split()
        if on and len(p) >= 3 and p[0].isdigit():
            lat.append(int(p[1]))
    return lat if len(lat) == len(lines) else None


def hw(body):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, '..', '..', 'sort', 'tools'))
    import hw_a55
    lat = mca_lat(body)
    return hw_a55.cycles(body, lat) if lat else None


def mca(body, cpu):
    if cpu == 'a55-hw':
        return hw(body)
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False, dir=os.environ.get('MCA_TMP')) as f:
        f.write('.Lt:\n' + '\n'.join(body) + '\n')
        src = f.name
    try:
        r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=1',
                            '-mattr=+rdm,+dotprod', src], capture_output=True, text=True)
    finally:
        os.unlink(src)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        sys.stderr.write(r.stderr[:2000])
        return None
    return int(m.group(1))


def main():
    argv = sys.argv[1:]
    cpus, div, funcs = ['a55-hw', 'cortex-a55', 'cortex-a78'], None, False
    while argv and argv[0].startswith('--'):
        if argv[0] == '--cpus':
            cpus = argv[1].split(',')
            argv = argv[2:]
        elif argv[0] == '--funcs':
            funcs = True
            argv = argv[1:]
        elif argv[0] == '--div':
            div = float(argv[1])
            argv = argv[2:]
        else:
            sys.exit('unknown option ' + argv[0])
    body = trace(argv[0], argv[1:])
    out = ['instructions %d' % len(body)]
    for c in cpus:
        if c == 'a55-hw-addr':
            cy = hw_addr(trace_addr(argv[0], argv[1:]))
            out.append('%s %s' % (c, cy) + (' (%.3f)' % (cy / div) if div and cy else ''))
            continue
        cy = mca(body, c)
        out.append('%s %s' % (c, cy) + (' (%.3f)' % (cy / div) if div and cy else ''))
    print(' '.join(out))
    if funcs:
        for k, v in FUNCS.most_common(12):
            print('  %-36s %7d instructions, %s cycles alone' % (k, v, mca(BYFUNC[k], cpus[0])))


if __name__ == '__main__':
    main()
