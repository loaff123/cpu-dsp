#!/usr/bin/env python3
"""Write docs/inventory.md: every function of include/armral.h with the
code behind it in cpu-dsp and how it is verified against ArmRAL."""
import pathlib, re
root = pathlib.Path(__file__).resolve().parent.parent
hdr = re.sub(r'/\*.*?\*/', '', (root / 'include/armral.h').read_text(), flags=re.S)
names = re.findall(r'\b(armral_[a-z0-9_]+)\(', hdr)
seen, funcs = set(), []
for n in names:
    if n not in seen:
        seen.add(n); funcs.append(n)

# (regex, family, backing, verification) - first match wins
RULES = [
    (r'_sme', 'FFT/vector (SME)', 'returns ARMRAL_SME_NOT_ENABLED (as ArmRAL without SME)', 'status'),
    (r'status_to_string', 'Common', 'new (src/common.c)', 'strings identical'),
    (r'crc', 'CRC', 'wrap cpu-fec (nr5g_crc_packed, PMULL)', 'bit-exact'),
    (r'ldpc_get_base_graph', 'LDPC', 'new, from cpu-fec tables', 'bit-exact'),
    (r'ldpc_encode', 'LDPC', 'wrap cpu-fec (nr5g_ldpc_encode_packed)', 'bit-exact'),
    (r'ldpc_rate_(matching|recovery)', 'LDPC', 'new (TS 38.212 5.4.2, packed)', 'bit-exact where ArmRAL follows TS 38.212; TS model 100%'),
    (r'ldpc_decode', 'LDPC', 'wrap cpu-fec (nr5g_ldpc_decode)', 'FER equal or better'),
    (r'polar_frozen_mask', 'Polar', 'new (cpu-fec construction)', 'bit-exact (n_pc_wm=1: TS 38.212, see compatibility.md)'),
    (r'polar_decode', 'Polar', 'wrap cpu-fec (nr5g_polar_decode, fast-SSCL)', 'FER equal; noiseless bit-exact'),
    (r'polar_', 'Polar', 'new (packed bits)', 'bit-exact'),
    (r'turbo_decode', 'Turbo', 'wrap cpu-fec (lte_turbo_decode)', 'FER equal or better'),
    (r'turbo_encode', 'Turbo', 'wrap cpu-fec (lte_turbo_encode)', 'bit-exact'),
    (r'turbo_', 'Turbo', 'new (TS 36.212 5.1.4.1, packed)', 'bit-exact'),
    (r'tail_biting_convolutional_decode', 'TBCC', 'new (NEON wrap-around Viterbi)', 'FER equal; noiseless bit-exact'),
    (r'tail_biting', 'TBCC', 'new', 'bit-exact'),
    (r'vecmul|vecdot', 'Vector', 'new (NEON)', 'int16 bit-exact; float numeric'),
    (r'mat_vec_mult|matmul|mat_mult', 'Matrix', 'new (NEON GEMM kernels; ofdm/ precoding uses another layout)', 'int16 bit-exact; float numeric'),
    (r'solve_', 'MIMO solve', 'new (NEON, ArmRAL FMA order)', 'numeric (298/300 bit-identical)'),
    (r'inverse', 'Inverse', 'new (closed forms, 4-lane batches, Gauss-Jordan)', 'numeric'),
    (r'svd', 'SVD', 'new (one-sided Jacobi, NEON)', 'numeric'),
    (r'seq_generator', 'Sequence', 'wrap sibling ofdm/ (dsp_seq_gold_packed)', 'bit-exact'),
    (r'scramble', 'Sequence', 'new (XOR with the caller\'s sequence; ofdm/ generates its own)', 'bit-exact'),
    (r'modulation|demodulation', 'Modem', 'new (ArmRAL arithmetic)', 'bit-exact'),
    (r'corr_coeff', 'Correlation', 'new (ArmRAL fixed point; sync/ has no equivalent)', 'bit-exact'),
    (r'fir_filter_cf32\(', 'FIR', 'wrap sibling filter/ (dsp_filt_fir, complex taps)', 'numeric'),
    (r'fir_filter_c[fs]', 'FIR', 'new (NEON; filter/ has real-tap cs16 and fixed resamplers only)', 'cs16 bit-exact; float numeric'),
    (r'block_float|mu_law', 'Fronthaul', 'wrap sibling filter/ (dsp_fh_*), scale in compat', 'bit-exact'),
    (r'block_scaling', 'Fronthaul', 'new (ArmRAL formulation)', 'bit-exact'),
    (r'fft_', 'FFT', 'wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise', 'numeric; status codes identical'),
    (r'dct_', 'DCT', 'new (Makhoul on the FFT engine)', 'numeric vs double (reference ArmRAL build lacks FP16)'),
]
rows = []
for f in funcs:
    key = f[len('armral_'):] + '('
    for rx, fam, back, ver in RULES:
        if re.search(rx, key):
            rows.append((fam, f, back, ver)); break
    else:
        rows.append(('?', f, '?', '?'))
out = ['# ArmRAL 26.10 function inventory', '',
       'Every function of ArmRAL\'s armral.h (%d), the cpu-dsp code behind it, and how' % len(funcs),
       'the harness (test/ref, `compat_ref`) verifies it against real ArmRAL. All are',
       'implemented; none returns ARMRAL_UNSUPPORTED except where ArmRAL itself does',
       '(SME entry points without SME, FFT type combinations it does not support).',
       '`docs/compatibility.md` lists every place where results can differ.', '',
       '| Family | Function | Backing in cpu-dsp | Verification against ArmRAL |',
       '|---|---|---|---|']
for fam, f, back, ver in sorted(rows, key=lambda r: (r[0], r[1])):
    out.append('| %s | `%s` | %s | %s |' % (fam, f, back, ver))
counts = {}
for fam, f, back, ver in rows:
    k = 'wrap cpu-fec' if 'cpu-fec' in back and back.startswith('wrap') else \
        'wrap sibling' if 'sibling' in back else 'status only' if 'SME' in back else 'new in compat'
    counts[k] = counts.get(k, 0) + 1
out += ['', 'Summary: ' + ', '.join('%s %d' % kv for kv in sorted(counts.items())) + '.', '']
(root / 'docs/inventory.md').write_text('\n'.join(out))
print(counts)
