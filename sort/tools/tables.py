#!/usr/bin/env python3
"""Markdown tables from run_bench.py JSON lines.

  tables.py results.jsonl

Each table: rows = sizes, columns = implementations; cells = cycles per
call including the branch-misprediction estimate (+bp), for the A55
(cortex-a55 model) and A78-class (neoverse-n1 model) cores. The dsp
column uses the variant the library selects on that core (a55 on the
A55, a78 on the A78)."""
import collections, json, sys


def load(path):
    rows = []
    for ln in open(path):
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def fmt(v):
    if v is None:
        return '-'
    if v >= 1e6:
        return '%.2fM' % (v / 1e6)
    if v >= 1e4:
        return '%.0fk' % (v / 1e3)
    return '%.0f' % v


def main():
    rows = load(sys.argv[1])
    groups = collections.OrderedDict()
    for r in rows:
        groups.setdefault(r.get('group', r['op']), []).append(r)
    for g, rs in groups.items():
        impls = []
        for r in rs:
            if r['label'] not in impls:
                impls.append(r['label'])
        sizes = sorted({r['n'] for r in rs})
        for core, key, var in (('Cortex-A55, llvm-mca model', 'cortex-a55+bp', 'a55'),
                               ('Cortex-A55, issue rules measured on silicon (HwMachine)', 'a55-hw+bp', 'a55'),
                               ('A78-class (Neoverse N1 model)', 'neoverse-n1+bp', 'a78')):
            if not any(key in r for r in rs):
                continue
            print('\n%s, %s: cycles per call incl. mispredict estimate\n' % (g, core))
            print('| n | ' + ' | '.join(i.replace('__', '::') for i in impls) + ' |')
            print('|---' * (len(impls) + 1) + '|')
            for n in sizes:
                cells = []
                for im in impls:
                    c = [r for r in rs if r['label'] == im and r['n'] == n and r['variant'] in (var, '-')]
                    cells.append(fmt(c[-1].get(key)) if c else '-')
                print('| %d | ' % n + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
