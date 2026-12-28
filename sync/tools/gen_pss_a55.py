#!/usr/bin/env python3
"""Generate src/pss_a55.S: the PSS correlation kernel scheduled for the
Cortex-A55 issue rules measured on silicon (tools/a55sched.py HwMachine,
docs/design.md of the root):

    void sync_pss_corr_s8_a55(const int8_t *xc, long cstride, const int8_t *rep,
                              int L, int nseg, long nlag, float *out, long ostride);

xc holds four copies of the int8 I/Q stream, copy s at xc + s * cstride
(8-byte aligned) holding x8 + 2s, so every 16-byte sample load the kernel
needs is 8-byte aligned (an unaligned access blocks issue on the A55).
Results are bit-identical to sync_pss_corr_s8_neon (same integer sums, same
float operation order); groups per segment (L / 8 / nseg) must be even.

Rules that shape it (measured): one q-form ASIMD op per cycle in the first
issue slot; LDR Q takes the load pipe two cycles and stops ASIMD issue, so
every 16-byte load is split into LDR D + LDR X + INS v.d[1], x, each of which
pairs behind an SDOT; no in-order write-back rule. With the replica double
buffered (two sets of six registers, alternate groups) every load of the
next group can go anywhere in the current one, and the 96 SDOTs of a
two-group body carry all 84 load ops, 7 pointer increments, the counter and
the branch in their second issue slots: 48 cycles per 8-tap group.

Unmeasured latencies assumed (requested in issue #11): SDOT 4, LDR D 4,
LDR X 3, INS from GPR 2; SDOT accumulator forwarding not used (an
accumulator is touched every 12 SDOTs, so any latency up to 12 is hidden).
"""
import os
import sys

ACC = lambda h, eo, ri: 4 * h + 2 * eo + ri          # v0..v11
XE = lambda q: 12 + q                                # v12..v15
XO = lambda q: 16 + q                                # v16..v19
REP = lambda st, h, ri: 20 + 6 * st + 2 * h + ri     # set A v20..v25, set B v26..v31
XP = ['x20', 'x21', 'x22', 'x23']                    # copy pointers
RP = ['x24', 'x25', 'x26']                           # replica pointers per hypothesis
TMP = ['x10', 'x11', 'x12', 'x13', 'x14', 'x15', 'x9']
LAT_D, LAT_X, LAT_INS = 4, 3, 2


def xload(q, eo):
    """copy index and byte offset (0 or 8) within the group for x_e/o[q]"""
    if eo == 0:
        return (0, 0) if q == 0 else (2, 0) if q == 1 else (0, 8) if q == 2 else (2, 8)
    return (1, 0) if q == 0 else (3, 0) if q == 1 else (1, 8) if q == 2 else (3, 8)


def sdots(q, st):
    out = []
    for h in (0, 1, 2):
        for eo in (0, 1):
            x = XE(q) if eo == 0 else XO(q)
            for ri in (0, 1):
                out.append(f"sdot\tv{ACC(h, eo, ri)}.4s, v{x}.16b, v{REP(st, h, ri)}.4b[{q}]")
    return out


class Job:
    """A 16-byte load split into ldr d / ldr x / ins, with the slot window
    [lo, ...) and a deadline (slot by which the INS must be done)."""

    def __init__(s, vreg, ptr, off, lo, dl):
        s.v, s.ptr, s.off, s.lo, s.dl = vreg, ptr, off, lo, dl


def body():
    """Two groups (g: replica set A, g+1: set B), 96 SDOT slots. Group-relative
    byte offsets: x copies advance 16 per group, replicas 32."""
    vec = []
    for half, st in ((0, 0), (1, 1)):
        for q in range(4):
            vec += sdots(q, st)
    jobs = []
    for half in (0, 1):
        g = half              # this half's group (0 or 1 relative to the body)
        base = 48 * half
        # x3 of this half's group: free since the previous group's block 3
        for eo in (0, 1):
            s_, o = xload(3, eo)
            jobs.append(Job(XE(3) if eo == 0 else XO(3), XP[s_], 16 * g + o, base + 0, base + 34))
        # x0..x2 of the next group: after this group's block q
        for q in range(3):
            for eo in (0, 1):
                s_, o = xload(q, eo)
                jobs.append(Job(XE(q) if eo == 0 else XO(q), XP[s_], 16 * (g + 1) + o, base + 12 * q + 12,
                                base + 48 + 12 * q - 2))
        # replica of the next group into the other set
        for h in range(3):
            for ri in range(2):
                jobs.append(Job(REP(1 - half, h, ri), RP[h], 32 * (g + 1) + 16 * ri, base, base + 48 - 2))
    # greedy: one side op per SDOT slot
    side = [None] * 96
    adv = {p: 0 for p in XP + RP}   # pointer advance already applied
    state = []                      # (job, phase, ready_slot, tmp)
    for j in jobs:
        state.append([j, 0, j.lo, None, 0])   # job, phase, ready slot, tmp, d ready
    tmpfree = {t: 0 for t in TMP}
    incs = [(p, 32) for p in XP] + [(p, 64) for p in RP]
    for t in range(96):
        best = None
        for e in state:
            j, ph, rd, tmp = e[:4]
            if ph == 3 or rd > t:
                continue
            if ph == 1 and not any(v <= t for v in tmpfree.values()):
                continue
            key = (j.dl, ph)
            if best is None or key < best[0]:
                best = (key, e)
        if best is None:
            # pointer increments in idle slots: later loads through that
            # pointer get offsets reduced by the increment (adv)
            if incs:
                p, n = incs.pop(0)
                side[t] = f"add\t{p}, {p}, #{n}"
                adv[p] += n
            continue
        e = best[1]
        j, ph = e[0], e[1]
        if ph == 0:
            off = j.off - adv[j.ptr]
            side[t] = (f"ldr\td{j.v}, [{j.ptr}, #{off}]" if off >= 0 else f"ldur\td{j.v}, [{j.ptr}, #{off}]")
            e[1], e[2] = 1, t + 1
            e[4] = t + LAT_D
        elif ph == 1:
            tmp = min((v, k) for k, v in tmpfree.items() if v <= t)[1]
            off = j.off + 8 - adv[j.ptr]
            side[t] = (f"ldr\t{tmp}, [{j.ptr}, #{off}]" if off >= 0 else f"ldur\t{tmp}, [{j.ptr}, #{off}]")
            e[1], e[3] = 2, tmp
            e[2] = max(t + LAT_X, e[4])
            tmpfree[tmp] = 10 ** 9
        else:
            side[t] = f"ins\tv{j.v}.d[1], {e[3]}"
            tmpfree[e[3]] = t + 1
            e[1] = 3
            if t + LAT_INS > j.dl + 2:
                sys.stderr.write(f"warning: load into v{j.v} late ({t} vs {j.dl})\n")
    left = [e for e in state if e[1] < 3]
    if left or incs:
        sys.exit(f"schedule failed: {len(left)} loads, {len(incs)} increments left")
    # the counter and the branch in the last free slots
    free = [t for t in range(96) if side[t] is None]
    if len(free) < 1:
        sys.exit("no slot for the loop counter")
    side[free[-1]] = "subs\tw17, w17, #2"
    lines = []
    for t in range(96):
        lines.append(vec[t])
        if side[t]:
            lines.append(side[t])
    lines.append("b.ne\t1b")
    return lines


def prologue_loads():
    """group 0 x loads and replica set A, before the first body"""
    L = []
    for q in range(4):
        for eo in (0, 1):
            s_, o = xload(q, eo)
            v = XE(q) if eo == 0 else XO(q)
            L.append(f"ldr\td{v}, [{XP[s_]}, #{o}]")
            L.append(f"ldr\tx10, [{XP[s_]}, #{o + 8}]")
            L.append(f"ins\tv{v}.d[1], x10")
    for h in range(3):
        for ri in range(2):
            v = REP(0, h, ri)
            L.append(f"ldr\td{v}, [{RP[h]}, #{16 * ri}]")
            L.append(f"ldr\tx10, [{RP[h]}, #{16 * ri + 8}]")
            L.append(f"ins\tv{v}.d[1], x10")
    return L


def seg_epilogue():
    """Running metrics in the stack scratch (de-zipped: me[h], mo[h] at
    sp + 32 h, sp + 32 h + 16); same operation order as the intrinsics
    kernel: m = fma(fma(m, er, er), ei, ei). w3 != first segment flag in
    x16: 0 on the first segment of a lag block."""
    L = []
    for a in range(12):
        L.append(f"scvtf\tv{a}.4s, v{a}.4s")
    # temps: replica set B (free between bodies)
    for h in range(3):
        te, to = REP(1, h, 0), REP(1, h, 1)
        L.append(f"ldp\tq{te}, q{to}, [sp, #{32 * h}]")
    for h in range(3):
        te, to = REP(1, h, 0), REP(1, h, 1)
        L.append(f"fmla\tv{te}.4s, v{ACC(h, 0, 0)}.4s, v{ACC(h, 0, 0)}.4s")
        L.append(f"fmla\tv{to}.4s, v{ACC(h, 1, 0)}.4s, v{ACC(h, 1, 0)}.4s")
    for h in range(3):
        te, to = REP(1, h, 0), REP(1, h, 1)
        L.append(f"fmla\tv{te}.4s, v{ACC(h, 0, 1)}.4s, v{ACC(h, 0, 1)}.4s")
        L.append(f"fmla\tv{to}.4s, v{ACC(h, 1, 1)}.4s, v{ACC(h, 1, 1)}.4s")
    for h in range(3):
        te, to = REP(1, h, 0), REP(1, h, 1)
        L.append(f"stp\tq{te}, q{to}, [sp, #{32 * h}]")
    for a in range(12):
        L.append(f"movi\tv{a}.4s, #0")
    return L


def gen():
    o = []
    e = o.append
    e("/* Generated by tools/gen_pss_a55.py. Do not edit. */")
    e("\t.text")
    e("\t.p2align 6")
    e("\t.globl\tsync_pss_corr_s8_a55")
    e("\t.hidden\tsync_pss_corr_s8_a55")
    e("\t.type\tsync_pss_corr_s8_a55, %function")
    e("sync_pss_corr_s8_a55:")
    # x0 xc, x1 cstride, x2 rep, w3 L, w4 nseg, x5 nlag, x6 out, x7 ostride (floats)
    e("\tcbz\tx5, 9f")
    e("\tstp\tx19, x20, [sp, #-176]!")
    e("\tstp\tx21, x22, [sp, #16]")
    e("\tstp\tx23, x24, [sp, #32]")
    e("\tstp\tx25, x26, [sp, #48]")
    e("\tstp\tx27, x28, [sp, #64]")
    e("\tstp\td8, d9, [sp, #80]")
    e("\tstp\td10, d11, [sp, #96]")
    e("\tstp\td12, d13, [sp, #112]")
    e("\tstp\td14, d15, [sp, #128]")
    e("\tsub\tsp, sp, #96")                 # metric scratch: me/mo per hypothesis
    e("\tlsr\tw3, w3, #3")                  # G
    e("\tudiv\tw19, w3, w4")                # groups per segment (even)
    e("\tlsl\tx7, x7, #2")                  # ostride bytes
    e("\tadd\tx27, x6, x7")                 # out row 1
    e("\tadd\tx28, x27, x7")                # out row 2
    e("\tmov\tx8, x0")                      # copy 0 at lag block start
    e("3:")                                 # lag-block loop
    e("\tmov\tx20, x8")
    e("\tadd\tx21, x8, x1")
    e("\tadd\tx22, x21, x1")
    e("\tadd\tx23, x22, x1")
    e("\tmov\tx24, x2")
    e("\tadd\tx25, x2, x3, lsl #5")
    e("\tadd\tx26, x25, x3, lsl #5")
    for l in prologue_loads():
        e("\t" + l)
    for a in range(12):
        e(f"\tmovi\tv{a}.4s, #0")
    e("\tmovi\tv26.4s, #0")                 # zero the metric scratch
    e("\tstp\tq26, q26, [sp]")
    e("\tstp\tq26, q26, [sp, #32]")
    e("\tstp\tq26, q26, [sp, #64]")
    e("\tmov\tw16, w4")                     # segments
    e("2:")
    e("\tmov\tw17, w19")
    e("1:")
    for l in body():
        e("\t" + l)
    for l in seg_epilogue():
        e("\t" + l)
    e("\tsubs\tw16, w16, #1")
    e("\tb.ne\t2b")
    # store lags n..n+7 = zip(me, mo)
    rows = ['x6', 'x27', 'x28']
    for h in range(3):
        e(f"\tldp\tq{REP(1, h, 0)}, q{REP(1, h, 1)}, [sp, #{32 * h}]")
    for h in range(3):
        te, to = REP(1, h, 0), REP(1, h, 1)
        e(f"\tzip1\tv{ACC(h, 0, 0)}.4s, v{te}.4s, v{to}.4s")
        e(f"\tzip2\tv{ACC(h, 0, 1)}.4s, v{te}.4s, v{to}.4s")
    for h in range(3):
        e(f"\tstp\tq{ACC(h, 0, 0)}, q{ACC(h, 0, 1)}, [{rows[h]}], #32")
    e("\tadd\tx8, x8, #16")                 # next 8 lags: 16 bytes in every copy
    e("\tsubs\tx5, x5, #8")
    e("\tb.gt\t3b")
    e("\tadd\tsp, sp, #96")
    e("\tldp\td14, d15, [sp, #128]")
    e("\tldp\td12, d13, [sp, #112]")
    e("\tldp\td10, d11, [sp, #96]")
    e("\tldp\td8, d9, [sp, #80]")
    e("\tldp\tx27, x28, [sp, #64]")
    e("\tldp\tx25, x26, [sp, #48]")
    e("\tldp\tx23, x24, [sp, #32]")
    e("\tldp\tx21, x22, [sp, #16]")
    e("\tldp\tx19, x20, [sp], #176")
    e("9:")
    e("\tret")
    e("\t.size\tsync_pss_corr_s8_a55, .-sync_pss_corr_s8_a55")
    e('\t.section\t.note.GNU-stack,"",%progbits')
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--loop":
        sys.stdout.write("\n".join(body()) + "\n")
    else:
        sys.stdout.write(gen())
