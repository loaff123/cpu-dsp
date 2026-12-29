"""Cortex-A55 cycles of a straight-line AArch64 instruction stream under
the issue rules measured on silicon (fec/tools/a55sched.py HwMachine; see the
repository's fec/docs/design.md, "Measured on silicon"), as a second A55
estimate next to llvm-mca's model.

Per instruction: the kind HwMachine distinguishes (v q-form or 64-bit
ASIMD, i GPR->vector insert, L 128-bit load, l other load, S store,
m multiply, b branch, a other ALU), source and destination registers,
and the latency: a55sched's measured table where it has the mnemonic,
otherwise llvm-mca's cortex-a55 latency. Loads and stores are assumed
naturally aligned (the trace has no data addresses), so the unaligned
penalties of HwMachine are not applied.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fec', 'tools'))
import a55sched  # noqa: E402

REG = re.compile(r'\b([xwvqdshb])(\d+)\b|\b(sp|wsp|xzr|wzr)\b')
# instructions that also read their destination
RMW = {'bsl', 'bit', 'bif', 'sli', 'sri', 'ins', 'mla', 'mls', 'fmla', 'fmls', 'movk', 'bfi', 'bfxil',
       'bfm', 'sqdmlal', 'sqdmlal2', 'smlal', 'smlal2', 'umlal', 'umlal2', 'ssra', 'usra', 'xtn2',
       'sqxtn2', 'shrn2', 'tbx', 'mov.elem'}
FLAG_SET = {'cmp', 'cmn', 'tst', 'fcmp', 'fcmpe', 'ccmp', 'ccmn', 'adds', 'subs', 'ands', 'bics', 'negs'}
FLAG_USE = {'csel', 'csinc', 'csinv', 'csneg', 'cset', 'csetm', 'cinc', 'cinv', 'cneg', 'ccmp', 'ccmn',
            'adc', 'sbc', 'fcsel'}
MUL = {'mul', 'madd', 'msub', 'smull', 'umull', 'smaddl', 'umaddl', 'smulh', 'umulh', 'mneg'}


class HwOp(a55sched.Op):
    def __init__(s, k, lat, dst, src):
        a55sched.Op.__init__(s, k, '', dst, src, lat=lat)
        s.k = k

    def kind(s):
        return s.k


def regs(text):
    out = []
    for m in REG.finditer(text):
        if m.group(3):
            out.append('sp' if m.group(3) in ('sp', 'wsp') else None)
            continue
        c, n = m.group(1), m.group(2)
        out.append(('x' if c in 'xw' else 'v') + n)
    return [r for r in out if r]


def classify(mn, ops):
    """kind, destination registers, source registers"""
    mem = re.search(r'\[\s*(x\d+|sp)\b', ops) is not None
    is_vec = bool(re.search(r'\bv\d+\.|\b[qdshb]\d+\b', ops))
    if mn.startswith('b') and (mn == 'b' or mn.startswith('b.') or mn in ('br', 'blr', 'bl')) \
            or mn in ('cbz', 'cbnz', 'tbz', 'tbnz', 'ret'):
        src = regs(ops)
        if mn.startswith('b.'):
            src.append('nzcv')
        return 'b', [], src
    if mem:
        i = re.search(r'\[\s*(x\d+|sp)\b', ops).start()
        head, addr = ops[:i], ops[i + 1:]
        base = regs(addr)
        wb = addr.rstrip().endswith('!') or re.search(r'\],\s*#?-?\w', ops) is not None
        data = regs(head)
        if mn.startswith('st'):
            k = 'S'
            dst = base[:1] if wb else []
            return k, dst, data + base
        q = bool(re.search(r'\bq\d+\b|\.(16b|8h|4s|2d)', head)) or mn.startswith('ld') and mn[2:3].isdigit()
        k = 'L' if q else 'l'
        return k, data + (base[:1] if wb else []), base
    rs = regs(ops)
    if mn in ('nop', 'adr', 'adrp', 'mov') and not rs:
        return 'a', [], []
    if mn in FLAG_SET and mn not in ('adds', 'subs', 'ands', 'bics', 'negs'):
        src = rs + (['nzcv'] if mn in FLAG_USE else [])
        return ('v' if is_vec else 'a'), ['nzcv'], src
    dst, src = rs[:1], rs[1:]
    if mn in RMW or (mn == 'mov' and re.search(r'v\d+\.[bhsd]\[', ops.split(',')[0])):
        src = src + dst
    if mn in FLAG_USE:
        src = src + ['nzcv']
    if mn in ('adds', 'subs', 'ands', 'bics', 'negs'):
        dst = dst + ['nzcv']
    if mn in ('ins', 'dup') and rs[1:2] and rs[1].startswith('x') or \
            mn == 'mov' and re.search(r'v\d+\.[bhsd]\[\d+\],\s*[wx]', ops):
        return 'i', dst, src
    if is_vec or mn.startswith('f'):
        return 'v', dst, src
    if mn in MUL:
        return 'm', dst, src
    return 'a', dst, src


def cycles(lines, lats):
    """lines: '\\tmnemonic\\toperands' as fed to llvm-mca; lats: llvm-mca
    cortex-a55 latency per line. Returns HwMachine cycles for one pass."""
    m = a55sched.HwMachine()
    for ln, lat in zip(lines, lats):
        parts = ln.strip().split(None, 1)
        if not parts:
            continue
        mn = parts[0]
        ops = parts[1] if len(parts) > 1 else ''
        k, dst, src = classify(mn, ops)
        if mn in a55sched.VEC:
            lat = a55sched.VEC[mn][0]
        # multi-register q-form accesses (ldp/stp q, ld1-4/st1-4 lists) are
        # issued as one 128-bit access per register (stp q measured as two
        # str q)
        nq = 1
        mm = re.search(r'\[\s*(x\d+|sp)\b', ops)
        if k in 'LS' and mm:
            head = ops[:mm.start()]
            if re.search(r'\bq\d+\b|\.(16b|8h|4s|2d)', head):
                nq = max(1, len(regs(head)) if k == 'L' else len([r for r in regs(head) if r.startswith('v')]))
        for j in range(nq):
            d = dst if j == nq - 1 else []
            o = HwOp(k, max(1, lat), d, src)
            m.issue(o, m.earliest(o, src), src, d)
    return m.t + 1
