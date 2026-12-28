#!/usr/bin/env python3
"""mca_table.py run.txt [override.txt ...]: merge mca_trace.py outputs (later
files override earlier ones per case) into Markdown tables: cycles and
speedup (ArmRAL cycles / cpu-dsp cycles) per core model, and per-family
geometric means."""
import math, re, sys
rows, order = {}, []
cell = r'\s+(\d+)/(\d+)\s+[\d.]+x\s*\|?'
for fn in sys.argv[1:]:
    for line in open(fn):
        m = re.match(r'^(\S+)\s+(.+?)\s+([\d.]+) \|' + cell * 4, line)
        if not m:
            continue
        fam, name = m.group(1), m.group(2)
        v = [int(m.group(i)) for i in range(4, 12)]
        if name not in rows:
            order.append(name)
        rows[name] = (fam, v)
# columns: A55 llvm-mca, A55 HwMachine, A78, N1
idx = [(0, 1), (6, 7), (2, 3), (4, 5)]
print('| Family | Case | A55 cycles cpu-dsp / ArmRAL (llvm-mca) | A55 (mca) | A55 (HwMachine) | A78 (mca) | N1 (mca) |')
print('|---|---|---:|---:|---:|---:|---:|')
fam_sp = {}
for name in order:
    fam, v = rows[name]
    sp = [v[b] / max(v[a], 1) for a, b in idx]
    fam_sp.setdefault(fam, []).append(sp)
    print('| %s | %s | %d / %d | %.2fx | %.2fx | %.2fx | %.2fx |' % (fam, name, v[0], v[1], *sp))
print('\n@@FAMILIES@@\n')
print('| Family | cases | A55 (mca) | A55 (HwMachine) | A78 (mca) | N1 (mca) |')
print('|---|---:|---:|---:|---:|---:|')
allsp = []
for fam, l in fam_sp.items():
    g = [math.exp(sum(math.log(x[i]) for x in l) / len(l)) for i in range(4)]
    allsp += l
    print('| %s | %d | %.2fx | %.2fx | %.2fx | %.2fx |' % (fam, len(l), *g))
g = [math.exp(sum(math.log(x[i]) for x in allsp) / len(allsp)) for i in range(4)]
print('| **all** | %d | **%.2fx** | **%.2fx** | **%.2fx** | **%.2fx** |' % (len(allsp), *g))
