/* CRC, LDPC, polar, turbo: bit-exact comparison against ArmRAL. */
#include "harness.h"

static const uint16_t lift[51] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20,
    22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120,
    128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384};

/* ---------------------------------------------------------------- CRC */
void t_crc(void)
{
    static const char *names[6] = {"6", "11", "16", "24A", "24B", "24C"};
    uint8_t buf[1100], a[1100], b[1100];
    for (int t = 0; t < 6; t++) {
        struct h_res rc, ra;
        char n1[64], n2[64];
        snprintf(n1, sizeof n1, "armral_crc_compute (CRC%s)", names[t]);
        snprintf(n2, sizeof n2, "armral_crc_attach (CRC%s)", names[t]);
        h_res_init(&rc, strdup(n1), "bit-exact");
        h_res_init(&ra, strdup(n2), "bit-exact");
        for (int it = 0; it < 300; it++) {
            uint32_t nbits = it < 20 ? (uint32_t)it : (uint32_t)(h_rnd() % 8000);
            h_bytes(buf, sizeof buf);
            uint64_t c1 = 1, c2 = 2;
            armral_status s1 = armral_crc_compute(t, nbits, buf, &c1);
            armral_status s2 = ref_armral_crc_compute(t, nbits, buf, &c2);
            if (h_status(&rc, s1, s2))
                h_same(&rc, &c1, &c2, 8);
            else
                rc.cases++;
            memcpy(a, buf, sizeof a);
            memcpy(b, buf, sizeof b);
            s1 = armral_crc_attach(t, nbits, a);
            s2 = ref_armral_crc_attach(t, nbits, b);
            if (h_status(&ra, s1, s2))
                h_same(&ra, a, b, sizeof a);
            else
                ra.cases++;
        }
        h_report(&rc);
        h_report(&ra);
    }
    typedef armral_status (*legacy_fn)(uint32_t, const uint64_t *, uint64_t *);
    static const struct { const char *n; legacy_fn mine, ref; } leg[] = {
#define L(x) {"armral_" #x, armral_##x, ref_armral_##x}
        L(crc24_a_le), L(crc24_a_be), L(crc24_b_le), L(crc24_b_be), L(crc24_c_le), L(crc24_c_be),
        L(crc16_le), L(crc16_be), L(crc11_le), L(crc11_be), L(crc6_le), L(crc6_be),
#undef L
    };
    uint64_t in[136];
    for (size_t f = 0; f < sizeof leg / sizeof leg[0]; f++) {
        struct h_res r;
        h_res_init(&r, leg[f].n, "bit-exact");
        for (int it = 0; it < 100; it++) {
            uint32_t size = it % 9 == 0 ? 8 : 16 * (1 + (uint32_t)(h_rnd() % 64));
            h_bytes(in, sizeof in);
            uint64_t c1 = 1, c2 = 2;
            leg[f].mine(size, in, &c1);
            leg[f].ref(size, in, &c2);
            h_same(&r, &c1, &c2, 8);
        }
        h_report(&r);
    }
}

/* ---------------------------------------------------------------- LDPC */
static uint32_t kb_of(int bg) { return bg ? 10 : 22; }
static uint32_t nb_of(int bg) { return bg ? 50 : 66; }

void t_ldpc(void)
{
    struct h_res r;
    /* base graph tables */
    h_res_init(&r, "armral_ldpc_get_base_graph", "bit-exact");
    for (int g = 0; g < 2; g++) {
        const armral_ldpc_base_graph_t *a = armral_ldpc_get_base_graph(g);
        const armral_ldpc_base_graph_t *b = ref_armral_ldpc_get_base_graph(g);
        int ok = a->nrows == b->nrows && a->nmessage_bits == b->nmessage_bits &&
                 a->ncodeword_bits == b->ncodeword_bits &&
                 !memcmp(a->row_start_inds, b->row_start_inds, 4 * (a->nrows + 1)) &&
                 !memcmp(a->col_inds, b->col_inds, 4 * a->row_start_inds[a->nrows]) &&
                 !memcmp(a->shifts, b->shifts, 32 * a->row_start_inds[a->nrows]);
        r.cases++;
        r.ok += ok;
    }
    h_report(&r);

    /* encoder: every lifting size, with and without filler */
    uint8_t in[1100], o1[68 * 384 / 8 + 8], o2[sizeof o1], buf[200000];
    struct h_res re, rn;
    h_res_init(&re, "armral_ldpc_encode_block", "bit-exact");
    h_res_init(&rn, "armral_ldpc_encode_block_noalloc", "bit-exact");
    for (int g = 0; g < 2; g++)
        for (int zi = 0; zi < 51; zi++)
            for (int f = 0; f < 3; f++) {
                uint32_t z = lift[zi], K = kb_of(g) * z, N = nb_of(g) * z;
                uint32_t F = f == 0 ? 0 : f == 1 ? (uint32_t)(h_rnd() % (K - 2 * z)) : (K - 2 * z) / 8 * 8 - 8;
                if (F >= K - 2 * z)
                    F = 0;
                h_bytes(in, sizeof in);
                memset(o1, 0, sizeof o1);
                memset(o2, 0, sizeof o2);
                armral_status s1 = armral_ldpc_encode_block(in, g, z, F, o1);
                armral_status s2 = ref_armral_ldpc_encode_block(in, g, z, F, o2);
                if (h_status(&re, s1, s2))
                    h_same(&re, o1, o2, (N + 7) / 8);
                else
                    re.cases++;
                memset(o1, 0, sizeof o1);
                s1 = armral_ldpc_encode_block_noalloc(in, g, z, F, o1, buf);
                h_same(&rn, o1, o2, (N + 7) / 8);
            }
    h_report(&re);
    h_report(&rn);

    /* rate matching / recovery: against a bit-by-bit TS 38.212 5.4.2 model,
     * and against ArmRAL wherever ArmRAL agrees with that model */
    struct h_res rms, rma, rrs, rra;
    h_res_init(&rms, "armral_ldpc_rate_matching vs TS 38.212 model", "bit-exact");
    h_res_init(&rma, "armral_ldpc_rate_matching vs ArmRAL", "bit-exact");
    h_res_init(&rrs, "armral_ldpc_rate_recovery vs TS 38.212 model", "bit-exact");
    h_res_init(&rra, "armral_ldpc_rate_recovery vs ArmRAL", "bit-exact");
    static uint8_t cw[68 * 384 / 8 + 8], e1[40000], e2[40000], e3[40000];
    static int8_t llr[320000], w1[68 * 384], w2[68 * 384], w3[68 * 384], de[320000];
    static uint32_t pos[320000];
    int dev_m = 0, dev_r = 0, dev_lim = 0;
    for (int it = 0; it < 1500; it++) {
        int g = (int)(h_rnd() & 1);
        uint32_t z = lift[h_rnd() % 51], K = kb_of(g) * z, N = nb_of(g) * z;
        uint32_t F = (h_rnd() & 1) ? (uint32_t)(h_rnd() % (K - 2 * z)) : 0;
        if (F >= K - 2 * z - 1)
            F = 0;
        if (it % 7 == 0)
            F &= ~7u;
        int mod = (int)(h_rnd() % 4), qm = 2 + 2 * mod;
        uint32_t rv = (uint32_t)(h_rnd() % 4);
        uint32_t nref = it % 4 == 3 ? N / 2 + (uint32_t)(h_rnd() % (N / 2)) : 0;
        if (nref && nref < K - 2 * z + 1)
            nref = 0;
        uint32_t e = (uint32_t)(1 + h_rnd() % (uint32_t)(1.6 * N)) / qm * qm;
        if (e < (uint32_t)qm)
            e = (uint32_t)qm;
        h_bytes(cw, sizeof cw);
        armral_ldpc_encode_block(cw, g, z, F, cw);
        /* model: positions of the e selected bits, then the Qm transpose */
        static const uint8_t num[2][4] = {{0, 17, 33, 56}, {0, 13, 25, 43}};
        uint32_t Ncb = nref && nref < N ? nref : N;
        uint32_t k0 = (uint32_t)((uint64_t)num[g][rv] * Ncb / ((uint64_t)nb_of(g) * z)) * z;
        uint32_t flo = K - 2 * z - F, fhi = K - 2 * z;
        for (uint32_t t = 0, j = k0; t < e; j++) {
            if (j >= Ncb) j = 0;
            if (j >= flo && j < fhi) continue;
            pos[t++] = j;
        }
        memset(e3, 0, sizeof e3);
        uint32_t R = e / qm;
        for (uint32_t t = 0; t < e; t++) {
            uint32_t o = (t % R) * qm + t / R;
            if (cw[pos[t] / 8] >> (7 - pos[t] % 8) & 1)
                e3[o / 8] |= 0x80 >> (o % 8);
        }
        memset(e1, 0, sizeof e1);
        memset(e2, 0, sizeof e2);
        if (getenv("H_TRACE")) fprintf(stderr, "it %d bg%d z=%u F=%u e=%u nref=%u rv=%u\n", it, g + 1, z, F, e, nref, rv);
        armral_status s1 = armral_ldpc_rate_matching(g, z, e, nref, F, K, rv, mod, cw, e1);
        armral_status s2 = ref_armral_ldpc_rate_matching(g, z, e, nref, F, K, rv, mod, cw, e2);
        rms.cases++;
        rms.ok += s1 == 0 && !memcmp(e1, e3, (e + 7) / 8);
        if (s2 == 0 && !memcmp(e2, e3, (e + 7) / 8))
            h_same(&rma, e1, e2, (e + 7) / 8);
        else
            dev_m++, dev_lim += nref != 0;
        for (uint32_t i = 0; i < e; i++)
            llr[i] = (int8_t)(h_rnd() % 255 - 127);
        h_bytes(w1, N);
        memcpy(w2, w1, N);
        memcpy(w3, w1, N);
        for (uint32_t t = 0; t < e; t++)
            de[t] = llr[(t % R) * qm + t / R];
        for (uint32_t t = 0; t < e; t++) {   /* first visit writes, repeats add */
            int first = t < Ncb - F;
            int v = (first ? 0 : w3[pos[t]]) + de[t];
            w3[pos[t]] = (int8_t)(v > 127 ? 127 : v < -128 ? -128 : v);
        }
        memset(w3 + flo, 127, F);
        s1 = armral_ldpc_rate_recovery(g, z, e, nref, F, K, rv, mod, llr, w1);
        s2 = ref_armral_ldpc_rate_recovery(g, z, e, nref, F, K, rv, mod, llr, w2);
        rrs.cases++;
        rrs.ok += s1 == 0 && !memcmp(w1, w3, N);
        if (s2 == 0 && !memcmp(w2, w3, N))
            h_same(&rra, w1, w2, N);
        else
            dev_r++;
    }
    snprintf(rma.note, sizeof rma.note, "ArmRAL deviates from TS 38.212 in %d of 1500 (%d with nref < N)",
             dev_m, dev_lim);
    snprintf(rra.note, sizeof rra.note, "ArmRAL deviates from TS 38.212 in %d of 1500", dev_r);
    h_report(&rms);
    h_report(&rma);
    h_report(&rrs);
    h_report(&rra);

    /* decoder, noiseless channel: both return the data */
    struct h_res rd;
    h_res_init(&rd, "armral_ldpc_decode_block (noiseless, CRC24B)", "bit-exact");
    for (int it = 0; it < 60; it++) {
        int g = it & 1;
        uint32_t z = lift[h_rnd() % 51], K = kb_of(g) * z, N = nb_of(g) * z;
        uint32_t F = (it & 2) ? (uint32_t)(h_rnd() % (K / 4)) : 0;
        uint32_t kp = K - F;
        if (kp < 48) {
            it--;
            continue;
        }
        uint8_t d[1100] = {0}, o_1[1100] = {0}, o_2[1100] = {0};
        h_bytes(d, (kp - 24 + 7) / 8);
        armral_crc_attach(ARMRAL_CRC_24B, kp - 24, d);
        armral_ldpc_encode_block(d, g, z, F, cw);
        uint32_t n = N - (uint32_t)(h_rnd() % (N - (kb_of(g) + 2) * z));
        for (uint32_t i = 0; i < n; i++)
            llr[i] = (cw[i / 8] >> (7 - i % 8) & 1) ? -20 : 20;
        for (uint32_t i = K - 2 * z - F; i < K - 2 * z; i++)
            llr[i] = 127;
        uint32_t i1 = 0, i2 = 0;
        armral_status s1 = armral_ldpc_decode_block(n, llr, g, z, F, o_1, 10, &i1, ARMRAL_LDPC_CRC_24B);
        armral_status s2 = ref_armral_ldpc_decode_block(n, llr, g, z, F, o_2, 10, &i2, ARMRAL_LDPC_CRC_24B);
        if (h_status(&rd, s1, s2) && !memcmp(o_1, d, (kp + 7) / 8))
            h_same(&rd, o_1, o_2, (kp + 7) / 8);
        else {
            rd.cases++;
            printf("  dec diff bg%d z=%u F=%u n=%u st %d/%d it %u/%u ok %d/%d\n", g + 1, z, F, n, s1, s2,
                   i1, i2, !memcmp(o_1, d, (kp + 7) / 8), !memcmp(o_2, d, (kp + 7) / 8));
        }
    }
    h_report(&rd);
}

/* ---------------------------------------------------------------- polar */
void t_polar(void)
{
    struct h_res rf, ri, rdi, re, rm, rmb, rr, rrb, rca, rcc, rd;
    h_res_init(&rf, "armral_polar_frozen_mask", "bit-exact");
    h_res_init(&ri, "armral_polar_subchannel_interleave", "bit-exact");
    h_res_init(&rdi, "armral_polar_subchannel_deinterleave", "bit-exact");
    h_res_init(&re, "armral_polar_encode_block", "bit-exact");
    h_res_init(&rm, "armral_polar_rate_matching", "bit-exact");
    h_res_init(&rmb, "armral_polar_rate_matching (i_bil)", "bit-exact");
    h_res_init(&rr, "armral_polar_rate_recovery", "bit-exact");
    h_res_init(&rrb, "armral_polar_rate_recovery (i_bil)", "bit-exact");
    h_res_init(&rca, "armral_polar_crc_attachment", "bit-exact");
    h_res_init(&rcc, "armral_polar_crc_check", "bit-exact");
    h_res_init(&rd, "armral_polar_decode_block (noiseless, L=1..8)", "bit-exact");
    int wm_diff = 0;
    uint8_t f1[1024], f2[1024], c[160], u1[128], u2[128], d1[128], d2[128];
    static uint8_t o1[1100], o2[1100];
    static int8_t llr[8192], l1[1024], l2[1024];
    for (int it = 0; it < 3000; it++) {
        uint32_t n = 32u << (h_rnd() % 6);
        int pc = (int)(h_rnd() % 3);     /* 0: none, 1: 3/0, 2: 3/1 */
        uint32_t npc = pc ? 3 : 0, nwm = pc == 2;
        uint32_t k = 1 + (uint32_t)(h_rnd() % (n - npc - 1));
        if (k > 1000 - npc) k = 1000 - npc;
        uint32_t e = k + npc + (uint32_t)(h_rnd() % (2 * n));
        if (e > 8192) e = 8192;
        armral_status s1 = armral_polar_frozen_mask(n, e, k, npc, nwm, f1);
        armral_status s2 = ref_armral_polar_frozen_mask(n, e, k, npc, nwm, f2);
        if (!h_status(&rf, s1, s2)) { rf.cases++; continue; }
        if (nwm && memcmp(f1, f2, n)) {
            wm_diff++;                   /* TS 38.212: wm bit among the K most reliable */
        } else {
            h_same(&rf, f1, f2, n);
        }
        h_bytes(c, sizeof c);
        memset(u1, 0, sizeof u1); memset(u2, 0, sizeof u2);
        armral_polar_subchannel_interleave(n, k + npc, f2, c, u1);
        ref_armral_polar_subchannel_interleave(n, k + npc, f2, c, u2);
        h_same(&ri, u1, u2, n / 8);
        uint8_t c1[160] = {0}, c2[160] = {0};
        armral_polar_subchannel_deinterleave(k, f2, u2, c1);
        ref_armral_polar_subchannel_deinterleave(k, f2, u2, c2);
        h_same(&rdi, c1, c2, (k + 7) / 8);
        armral_polar_encode_block(n, u2, d1);
        ref_armral_polar_encode_block(n, u2, d2);
        h_same(&re, d1, d2, n / 8);
        for (int b = 0; b < 2; b++) {
            memset(o1, 0, sizeof o1); memset(o2, 0, sizeof o2);
            armral_polar_rate_matching(n, e, k, b, d2, o1);
            ref_armral_polar_rate_matching(n, e, k, b, d2, o2);
            h_same(b ? &rmb : &rm, o1, o2, (e + 7) / 8);
            for (uint32_t i = 0; i < e; i++)
                llr[i] = (int8_t)(h_rnd() % 256 - 128);
            armral_polar_rate_recovery(n, e, k, b, llr, l1);
            ref_armral_polar_rate_recovery(n, e, k, b, llr, l2);
            h_same(b ? &rrb : &rr, l1, l2, n);
        }
        if (it % 10 == 0) {              /* noiseless decode */
            uint32_t L = 1u << (h_rnd() % 4);
            for (uint32_t i = 0; i < n; i++)
                l1[i] = (d2[i / 8] >> (7 - i % 8) & 1) ? -40 : 40;
            static uint8_t q1[8 * 128], q2[8 * 128];
            armral_polar_decode_block(n, f2, L, l1, q1);
            ref_armral_polar_decode_block(n, f2, L, l1, q2);
            h_same(&rd, q1, q2, n / 8);  /* best candidate */
        }
        uint32_t a = 1 + (uint32_t)(h_rnd() % 1000);
        h_bytes(o1, 130);
        memcpy(o2, o1, 130);
        uint8_t x1[140] = {0}, x2[140] = {0};
        armral_polar_crc_attachment(o1, a, x1);
        ref_armral_polar_crc_attachment(o1, a, x2);
        h_same(&rca, x1, x2, (a + 24 + 7) / 8);
        if (it & 1)
            x2[h_rnd() % ((a + 24) / 8)] ^= 1 << (h_rnd() % 8);
        bool b1 = armral_polar_crc_check(x2, a + 24), b2 = ref_armral_polar_crc_check(x2, a + 24);
        h_same(&rcc, &b1, &b2, sizeof b1);
    }
    if (wm_diff)
        snprintf(rf.note, sizeof rf.note, "+%d with n_pc_wm=1 where ArmRAL searches K+1 indices, TS 38.212 K", wm_diff);
    h_report(&rf); h_report(&ri); h_report(&rdi); h_report(&re); h_report(&rm); h_report(&rmb);
    h_report(&rr); h_report(&rrb); h_report(&rca); h_report(&rcc); h_report(&rd);
}

/* ---------------------------------------------------------------- turbo */
static uint32_t turbo_k(int i)
{
    return i < 60 ? 40 + 8 * i : i < 92 ? 512 + 16 * (i - 59) : i < 124 ? 1024 + 32 * (i - 91)
                                                                       : 2048 + 64 * (i - 123);
}

void t_turbo(void)
{
    struct h_res rp, re, rm, rr, rd;
    h_res_init(&rp, "armral_turbo_perm_idx_init", "bit-exact");
    uint16_t *p1 = calloc(1065744, 2), *p2 = calloc(1065744, 2);
    armral_turbo_perm_idx_init(p1);
    ref_armral_turbo_perm_idx_init(p2);
    h_same(&rp, p1, p2, 1065744 * 2);
    h_report(&rp);
    h_res_init(&re, "armral_turbo_encode_block", "bit-exact");
    h_res_init(&rm, "armral_turbo_rate_matching", "bit-exact");
    h_res_init(&rr, "armral_turbo_rate_recovery", "bit-exact");
    h_res_init(&rd, "armral_turbo_decode_block (noiseless)", "bit-exact");
    static uint8_t in[800], a[3][800], b[3][800], e1[4000], e2[4000];
    static int8_t llr[30000], w1[3][6200], w2[3][6200];
    for (int i = 0; i < 188; i++) {
        uint32_t k = turbo_k(i), d = k + 4;
        h_bytes(in, sizeof in);
        memset(a, 0, sizeof a); memset(b, 0, sizeof b);
        armral_turbo_encode_block(in, k, a[0], a[1], a[2]);
        ref_armral_turbo_encode_block(in, k, b[0], b[1], b[2]);
        int ok = !memcmp(a[0], b[0], (d + 7) / 8) && !memcmp(a[1], b[1], (d + 7) / 8) &&
                 !memcmp(a[2], b[2], (d + 7) / 8);
        re.cases++; re.ok += ok;
        for (int t = 0; t < 4; t++) {
            uint32_t e = 1 + (uint32_t)(h_rnd() % (4 * d)), rv = (uint32_t)(h_rnd() % 4);
            if (e > 30000) e = 30000;
            memset(e1, 0, sizeof e1); memset(e2, 0, sizeof e2);
            armral_turbo_rate_matching(d, e, rv, b[0], b[1], b[2], e1);
            ref_armral_turbo_rate_matching(d, e, rv, b[0], b[1], b[2], e2);
            h_same(&rm, e1, e2, (e + 7) / 8);
            for (uint32_t j = 0; j < e; j++)
                llr[j] = (int8_t)(h_rnd() % 256 - 128);
            h_bytes(w1, sizeof w1);
            memcpy(w2, w1, sizeof w1);
            armral_turbo_rate_recovery(d, e, rv, llr, w1[0], w1[1], w1[2]);
            ref_armral_turbo_rate_recovery(d, e, rv, llr, w2[0], w2[1], w2[2]);
            ok = !memcmp(w1[0], w2[0], d) && !memcmp(w1[1], w2[1], d) && !memcmp(w1[2], w2[2], d);
            rr.cases++; rr.ok += ok;
        }
        if (i % 6 == 0) {
            for (int s = 0; s < 3; s++)
                for (uint32_t j = 0; j < d; j++)
                    w1[s][j] = (b[s][j / 8] >> (7 - j % 8) & 1) ? -30 : 30;
            uint8_t o1[800] = {0}, o2[800] = {0};
            armral_turbo_decode_block(w1[0], w1[1], w1[2], k, o1, 4, NULL);
            ref_armral_turbo_decode_block(w1[0], w1[1], w1[2], k, o2, 4, NULL);
            if (!memcmp(o1, in, k / 8))
                h_same(&rd, o1, o2, k / 8);
            else
                rd.cases++;
        }
    }
    h_report(&re); h_report(&rm); h_report(&rr); h_report(&rd);
    free(p1); free(p2);
}
