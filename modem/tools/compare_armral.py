#!/usr/bin/env python3
"""Cycles per symbol against ArmRAL, 1024 symbols per call, traced:
HwMachine (A55 issue rules measured on silicon) and llvm-mca A55 / A78 /
Neoverse N1.

    compare_armral.py <trace_modem> <trace_modem built with -DWITH_ARMRAL>
"""
import subprocess
import sys

T = __file__.replace('compare_armral.py', '')


def run(binary, op, s, n=1024):
    hw = subprocess.run([sys.executable, T + 'hw_trace.py', binary, op, s, str(n)], capture_output=True,
                        text=True).stdout.split()
    mc = subprocess.run([sys.executable, T + 'trace_mca.py', binary, op, s, str(n)], capture_output=True,
                        text=True).stdout.split()
    return '%.2f | %.2f / %.2f / %.2f' % (int(hw[3]) / n, int(mc[3]) / n, int(mc[5]) / n, int(mc[7]) / n)


def main():
    ours, arm = sys.argv[1], sys.argv[2]
    print('| operation | scheme | this library: HW A55 | llvm-mca A55 / A78 / N1 | ArmRAL: HW A55 | llvm-mca A55 / A78 / N1 |')
    print('|---|---|---|---|---|---|')
    for s in ('qpsk', '16qam', '64qam', '256qam'):
        a = run(arm, 'armral_demod', s).split(' | ')
        for op, name in (('cs16_i8', 'demap exact'), ('cs16_i8_approx', 'demap approx')):
            o = run(ours, op, s).split(' | ')
            print('| %s | %s | %s | %s | %s | %s |' % (name, s, o[0], o[1], a[0], a[1]), flush=True)
    for s in ('qpsk', '16qam', '64qam', '256qam'):
        a = run(arm, 'armral_mod', s).split(' | ')
        o = run(ours, 'map_cs16', s).split(' | ')
        print('| map | %s | %s | %s | %s | %s |' % (s, o[0], o[1], a[0], a[1]), flush=True)


if __name__ == '__main__':
    main()
