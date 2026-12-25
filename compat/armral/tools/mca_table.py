#!/usr/bin/env python3
"""mca_table.py run1.txt [run2.txt ...]: merge mca_trace.py outputs (later
files override earlier ones per case) into a Markdown table with the
speedup (ArmRAL cycles / cpu-dsp cycles) per core model and per-family
geometric means."""
import math, re, sys
rows = {}
order = []
for fn in sys.argv[1:]:
    for line in open(fn):
        m = re.match(r'^(\S+)\s+(.+?)\s+([\d.]+) \|\s+(\d+)/(\d+)\s+[\d.]+x \|\s+(\d+)/(\d+)\s+[\d.]+x \|\s+(\d+)/(\d+)', line)
        if not m:
            continue
        fam, name = m.group(1), m.group(2)
        v = [int(m.group(i)) for i in range(4, 10)]
        if name not in rows:
            order.append(name)
        rows[name] = (fam, v)
print('| Family | Case | A55 cpu-dsp | A55 ArmRAL | A55 | A78 | N1 |')
print('|---|---|---:|---:|---:|---:|---:|')
fam_sp = {}
for name in order:
    fam, v = rows[name]
    sp = [v[1] / v[0], v[3] / v[2], v[5] / v[4]]
    fam_sp.setdefault(fam, []).append(sp)
    print('| %s | %s | %d | %d | %.2fx | %.2fx | %.2fx |' % (fam, name, v[0], v[1], *sp))
print()
print('| Family | cases | A55 | A78 | N1 |')
print('|---|---:|---:|---:|---:|')
allsp = []
for fam, l in fam_sp.items():
    g = [math.exp(sum(math.log(x[i]) for x in l) / len(l)) for i in range(3)]
    allsp += l
    print('| %s | %d | %.2fx | %.2fx | %.2fx |' % (fam, len(l), *g))
g = [math.exp(sum(math.log(x[i]) for x in allsp) / len(allsp)) for i in range(3)]
print('| all | %d | %.2fx | %.2fx | %.2fx |' % (len(allsp), *g))
