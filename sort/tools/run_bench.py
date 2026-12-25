#!/usr/bin/env python3
"""Runs mca_trace.py over a list of cases and appends JSON lines.

  run_bench.py out.jsonl case...
case: [group/]label:binary:variant:op:n[:reps[:dist[:ENV=V,...]]]   (variant a55|a78|-)
Per-call numbers are the region totals divided by reps.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = sys.argv[1]
    for case in sys.argv[2:]:
        f = case.split(':')
        label, binary, var, op, n = f[:5]
        reps = f[5] if len(f) > 5 else '1'
        dist = f[6] if len(f) > 6 else 'rand'
        env = dict(os.environ, QEMU_LD_PREFIX='/usr/aarch64-linux-gnu')
        if var != '-':
            env['DSP_SORT_VARIANT'] = var
        if len(f) > 7:
            for kv in f[7].split(','):
                k, v = kv.split('=')
                env[k] = v
        r = subprocess.run([sys.executable, os.path.join(HERE, 'mca_trace.py'), '--json', binary, op, n, reps, dist],
                           capture_output=True, text=True, env=env)
        try:
            d = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            sys.stderr.write('failed %s: %s\n' % (case, r.stderr[-500:]))
            continue
        group = None
        if '/' in label:
            group, label = label.split('/', 1)
        d.update(label=label, variant=var, op=op, n=int(n), reps=int(reps), dist=dist)
        if group:
            d['group'] = group
        for k in ('instructions', 'mispredicts', 'cortex-a55', 'cortex-a55+bp', 'cortex-a78', 'cortex-a78+bp', 'neoverse-n1', 'neoverse-n1+bp'):
            d[k] = d[k] / int(reps)
        with open(out, 'a') as fo:
            fo.write(json.dumps(d) + '\n')
        print('%-12s %-6s n=%-8s A55 %9.0f  A78 %9.0f  N1 %9.0f  (+bp: %9.0f %9.0f %9.0f) instr %9.0f' % (
            label, var, n, d['cortex-a55'], d['cortex-a78'], d['neoverse-n1'], d['cortex-a55+bp'], d['cortex-a78+bp'],
            d['neoverse-n1+bp'], d['instructions']), flush=True)


if __name__ == '__main__':
    main()
