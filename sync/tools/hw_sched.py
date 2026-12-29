#!/usr/bin/env python3
"""Greedy list scheduler for straight-line AArch64 code against the
Cortex-A55 issue rules measured on silicon (fec/tools/a55sched.py HwMachine).

schedule(lines) takes instructions in a semantically correct order and
returns a reordering that keeps every register dependence (RAW, WAR, WAW,
flags), keeps stores ordered against all other memory accesses, keeps
branches last, and at each step issues the ready instruction HwMachine can
start earliest (ties: longest dependent path first). Used by
gen_pss_a55.py for the code between loop bodies.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_cost  # noqa: E402
import a55sched  # noqa: E402  (path set up by hw_cost)


def deps(ins):
    n = len(ins)
    pred = [set() for _ in range(n)]
    last_w, readers = {}, {}
    last_store, mem_since_store = None, []
    for i, (o, src, dst) in enumerate(ins):
        for r in src:
            if r in last_w:
                pred[i].add(last_w[r])
        for r in dst:
            if r in last_w:
                pred[i].add(last_w[r])
            for j in readers.get(r, ()):
                if j != i:
                    pred[i].add(j)
        for r in src:
            readers.setdefault(r, []).append(i)
        for r in dst:
            last_w[r] = i
            readers[r] = []
        if o.ld or o.st:
            if last_store is not None:
                pred[i].add(last_store)
            if o.st:
                pred[i].update(mem_since_store)
                last_store, mem_since_store = i, []
            else:
                mem_since_store.append(i)
        if o.br:
            pred[i].update(range(i))
    return pred


def schedule(lines):
    lines = [l for l in lines if l.strip()]
    ins = hw_cost.parse(lines)
    pred = deps(ins)
    n = len(ins)
    succ = [[] for _ in range(n)]
    for i in range(n):
        for j in pred[i]:
            succ[j].append(i)
    height = [0] * n
    for i in reversed(range(n)):
        height[i] = ins[i][0].lat + max([height[j] for j in succ[i]] or [0])
    m = a55sched.HwMachine()
    done, out = set(), []
    while len(out) < n:
        best = None
        for i in range(n):
            if i in done or not pred[i] <= done:
                continue
            o, src, dst = ins[i]
            t = m.earliest(o, src)
            key = (t, -height[i], i)
            if best is None or key < best[0]:
                best = (key, i)
        i = best[1]
        o, src, dst = ins[i]
        m.issue(o, best[0][0], src, dst)
        done.add(i)
        out.append(lines[i])
    return out


if __name__ == '__main__':
    src = open(sys.argv[1]).read().splitlines()
    out = schedule(src)
    print('\n'.join(out))
    sys.stderr.write('before %.0f after %.0f cycles\n' % (hw_cost.cost(src, 1), hw_cost.cost(out, 1)))
