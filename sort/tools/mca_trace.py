#!/usr/bin/env python3
"""Cortex-A55 / Cortex-A78 cycle estimate of a code region from its
dynamic instruction trace.

Runs a static AArch64 binary under qemu-aarch64 with one instruction per
translation block and exec logging into a FIFO; tools/trace_filter.c (built
on the host) keeps the instructions between trace_begin() and trace_end(),
simulates a gshare branch predictor and samples chunks of the stream. Each
sampled chunk is fed to llvm-mca (-mcpu=cortex-a55 and -mcpu=cortex-a78) as
straight-line code (branch targets replaced by a label, calls by their
link-register write, as in cpu-fec's fec/tools/a55_trace.py). Cycles are
extrapolated from the sample to the whole stream; mispredictions are added
at a fixed penalty (A55: 8, A78: 11 cycles). Caches are not modelled: data
is assumed in L1, which favours large inputs.

  mca_trace.py [--json] binary args...
"""
import json, os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_a55  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PEN = {'cortex-a55': 8, 'cortex-a78': 11, 'neoverse-n1': 11}
# LLVM 21 maps -mcpu=cortex-a78 to its Cortex-A57 scheduling model; the
# Neoverse N1 model (an A76-derived core) is reported as an A78-class
# cross-check.


def filter_bin():
    exe = os.path.join(tempfile.gettempdir(), 'dsp_sort_trace_filter')
    src = os.path.join(HERE, 'trace_filter.c')
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        tmp = '%s.%d' % (exe, os.getpid())
        subprocess.run(['cc', '-O2', '-o', tmp, src], check=True)
        os.replace(tmp, exe)
    return exe


def disasm(binary):
    out = subprocess.run(['aarch64-linux-gnu-objdump', '-d', '--no-show-raw-insn', binary],
                         capture_output=True, text=True, check=True).stdout
    ins, cond, syms = {}, [], {}
    global SYMLIST
    SYMLIST = []
    for ln in out.splitlines():
        m = re.match(r'^([0-9a-f]+) <(.*)>:$', ln)
        if m:
            syms[m.group(2)] = int(m.group(1), 16)
            SYMLIST.append((int(m.group(1), 16), m.group(2)))
            continue
        m = re.match(r'^\s+([0-9a-f]+):\t(\S+)\s*(.*)$', ln)
        if not m:
            continue
        pc, mn, ops = int(m.group(1), 16), m.group(2), m.group(3)
        ops = re.sub(r'\s*//.*$', '', ops)
        ops = re.sub(r'\s*<[^>]*>', '', ops)
        if mn.startswith('b.') or mn in ('cbz', 'cbnz', 'tbz', 'tbnz'):
            cond.append(pc)
        if mn in ('b', 'bl', 'adr', 'adrp') or mn.startswith('b.'):
            ops = re.sub(r'(^|, )[0-9a-f]+$', r'\1.Lt', ops)
        elif mn in ('cbz', 'cbnz', 'tbz', 'tbnz'):
            ops = re.sub(r', [0-9a-f]+$', ', .Lt', ops)
        elif (mn.startswith('ldr') or mn == 'prfm') and re.search(r', [0-9a-f]+$', ops):
            ops = re.sub(r', [0-9a-f]+$', ', .Lt', ops)
        if mn in ('bl', 'blr'):
            mn, ops = 'adr', 'x30, .Lt'
        elif mn == 'ret':
            mn, ops = 'br', 'x30'
        elif mn in ('ldapr', 'ldar', 'ldaxr', 'ldxr'):
            mn = 'ldr'
        elif mn in ('stlr', 'stxr', 'stlxr'):
            mn, ops = 'str', re.sub(r'^w\d+, ', '', ops) if mn != 'stlr' else ops
        elif mn in ('svc', 'hint', 'nop', 'paciasp', 'autiasp', 'bti', 'dmb', 'isb'):
            mn, ops = 'nop', ''
        elif mn == 'mrs' or mn == 'msr':
            mn, ops = 'nop', ''
        ins[pc] = '\t%s\t%s' % (mn, ops) if ops else '\t' + mn
    return ins, cond, syms


def mca_lat(lines):
    """llvm-mca cortex-a55 latency of each line (for hw_a55)."""
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False) as f:
        f.write('.text\n.Lt:\n' + '\n'.join(lines) + '\n')
        path = f.name
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=cortex-a55', '-iterations=1',
                        '-mattr=+aes,+crc,+dotprod,+rcpc,+lse', '-skip-unsupported-instructions=any',
                        '-all-views=false', '-instruction-info', path], capture_output=True, text=True)
    os.unlink(path)
    lat = []
    on = False
    for ln in r.stdout.splitlines():
        if 'Instructions:' in ln:
            on = True
            continue
        if on:
            p = ln.split()
            if len(p) >= 3 and p[0].isdigit():
                lat.append(int(p[1]))
    return lat if len(lat) == len(lines) else None


def mca(lines, cpu):
    with tempfile.NamedTemporaryFile('w', suffix='.s', delete=False) as f:
        f.write('.text\n.Lt:\n' + '\n'.join(lines) + '\n')
        path = f.name
    r = subprocess.run(['llvm-mca', '-mtriple=aarch64', '-mcpu=' + cpu, '-iterations=1',
                        '-mattr=+aes,+crc,+dotprod,+rcpc,+lse', '-skip-unsupported-instructions=any', path], capture_output=True, text=True)
    os.unlink(path)
    m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
    if not m:
        sys.stderr.write(r.stderr[:1500])
        return None
    return int(m.group(1))


def run(argv):
    binary = argv[0]
    ins, cond, syms = disasm(binary)
    if 'trace_begin' not in syms or 'trace_end' not in syms:
        sys.exit('binary needs trace_begin/trace_end')
    with tempfile.TemporaryDirectory() as td:
        fifo = os.path.join(td, 'log')
        os.mkfifo(fifo)
        cf = os.path.join(td, 'cond')
        with open(cf, 'w') as f:
            f.write('\n'.join('%x' % c for c in cond) + '\n')
        out = os.path.join(td, 'out')
        flt = subprocess.Popen(['sh', '-c', '"$0" "$@" < "%s"' % fifo, filter_bin(),
                                '%x' % syms['trace_begin'], '%x' % syms['trace_end'], cf, out])
        subprocess.run(['qemu-aarch64', '-cpu', 'cortex-a55', '-one-insn-per-tb', '-d', 'exec,nochain',
                        '-D', fifo] + argv, stdout=subprocess.DEVNULL, env=dict(os.environ))
        flt.wait()
        with open(out) as f:
            hdr = f.readline().split()
            count, mis, nconds, stride = map(int, hdr[:4])
            base = int(hdr[4], 16)
            chunks, cur = [], None
            for ln in f:
                if ln.startswith('chunk'):
                    cur = []
                    chunks.append(cur)
                else:
                    cur.append(base + int(ln, 16))
    res = {'instructions': count, 'branches': nconds, 'mispredicts': mis, 'chunks': len(chunks)}
    if os.environ.get('MCA_FUNCS'):
        import bisect, collections
        starts = sorted(SYMLIST)
        keys = [a for a, _ in starts]
        cnt = collections.Counter()
        for ch in chunks:
            for pc in ch:
                cnt[starts[bisect.bisect_right(keys, pc) - 1][1]] += 1
        tot = sum(cnt.values()) or 1
        for nm, c in cnt.most_common(12):
            sys.stderr.write('  %-36s %5.1f%%\n' % (nm, 100.0 * c / tot))
    # A55 under the issue rules measured on silicon (HwMachine)
    hi = hc = 0
    for ch in chunks:
        body = [ins[pc] for pc in ch if pc in ins]
        lat = mca_lat(body)
        if lat is None:
            continue
        hi += len(body)
        hc += hw_a55.cycles(body, lat)
    est = hc * count / hi if hi else 0
    res['a55-hw'] = round(est)
    res['a55-hw+bp'] = round(est + mis * PEN['cortex-a55'])
    for cpu in ('cortex-a55', 'cortex-a78', 'neoverse-n1'):
        ci = cc = 0
        for ch in chunks:
            body = [ins[pc] for pc in ch if pc in ins]
            c = mca(body, cpu)
            if c is None:
                continue
            ci += len(body)
            cc += c
        est = cc * count / ci if ci else 0
        res[cpu] = round(est)
        res[cpu + '+bp'] = round(est + mis * PEN[cpu])
    return res


def main():
    argv = sys.argv[1:]
    js = False
    if argv and argv[0] == '--json':
        js, argv = True, argv[1:]
    r = run(argv)
    if js:
        print(json.dumps(r))
    else:
        print('instr %(instructions)d  mispredicts %(mispredicts)d  A55 %(cortex-a55)d (+bp %(cortex-a55+bp)d)'
              '  A55-hw %(a55-hw)d (+bp %(a55-hw+bp)d)'
              '  A78 %(cortex-a78)d (+bp %(cortex-a78+bp)d)  N1 %(neoverse-n1)d (+bp %(neoverse-n1+bp)d)' % r)


if __name__ == '__main__':
    main()
