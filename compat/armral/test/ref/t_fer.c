/* Decoder equivalence: frame error rate of ArmRAL and cpu-dsp, both
 * through the ArmRAL API, on identical frames, noise and LLRs (QPSK,
 * AWGN, LLR = 4 * 2y / sigma^2 saturated to +-127). */
#include "harness.h"

static int8_t llr_of(int bit, double sigma, double y_noise)
{
    double y = (bit ? -1 : 1) + sigma * y_noise;
    return h_sat8(4 * 2 * y / (sigma * sigma));
}
static int getb(const uint8_t *p, uint32_t i) { return p[i / 8] >> (7 - i % 8) & 1; }

static void report_fer(const char *name, double snr, int frames, int e_ours, int e_ref, struct h_res *r)
{
    printf("     %-44s Es/N0 %5.2f dB  FER cpu-dsp %.4f  ArmRAL %.4f  (%d frames)\n", name, snr,
           (double)e_ours / frames, (double)e_ref / frames, frames);
    r->cases++;
    /* equivalent or better: within two standard deviations of ArmRAL's count */
    r->ok += e_ours <= e_ref + 2 * sqrt((double)e_ref + 1) + 1;
}

static void fer_ldpc(int frames)
{
    static const struct { int bg; uint32_t z, e; double snr[3]; const char *n; } cs[] = {
        {0, 384, 25344, {-0.8, -0.5, -0.2}, "LDPC BG1 Z=384 R=1/3"},
        {0, 384, 9504, {7.0, 7.4, 7.8}, "LDPC BG1 Z=384 R=8/9"},
        {1, 384, 19200, {-3.6, -3.4, -3.2}, "LDPC BG2 Z=384 R=1/5"},
        {1, 104, 1560, {3.5, 4.0, 4.5}, "LDPC BG2 Z=104 R=2/3 (filler)"},
    };
    struct h_res r;
    h_res_init(&r, "armral_ldpc_decode_block (FER vs ArmRAL)", "FER");
    static uint8_t d[1100], cw[3400], e[5000], o1[1100], o2[1100];
    static int8_t ch[40000], w1[26000], w2[26000];
    for (unsigned c = 0; c < sizeof cs / sizeof cs[0]; c++) {
        uint32_t z = cs[c].z, K = (cs[c].bg ? 10 : 22) * z, N = (cs[c].bg ? 50 : 66) * z, E = cs[c].e;
        uint32_t F = cs[c].bg && z == 104 ? 40 : 0, kp = K - F;
        for (int s = 0; s < 3; s++) {
            double snr = cs[c].snr[s], sigma = sqrt(1 / pow(10, snr / 10));
            int e1 = 0, e2 = 0;
            for (int f = 0; f < frames; f++) {
                memset(d, 0, sizeof d);
                h_bytes(d, (kp - 24) / 8);
                armral_crc_attach(ARMRAL_CRC_24B, kp - 24, d);
                armral_ldpc_encode_block(d, cs[c].bg, z, F, cw);
                armral_ldpc_rate_matching(cs[c].bg, z, E, 0, F, K, 0, ARMRAL_MOD_QPSK, cw, e);
                for (uint32_t i = 0; i < E; i++)
                    ch[i] = llr_of(getb(e, i), sigma, h_gauss());
                memset(w1, 0, N); memset(w2, 0, N);
                armral_ldpc_rate_recovery(cs[c].bg, z, E, 0, F, K, 0, ARMRAL_MOD_QPSK, ch, w1);
                ref_armral_ldpc_rate_recovery(cs[c].bg, z, E, 0, F, K, 0, ARMRAL_MOD_QPSK, ch, w2);
                uint32_t n = E + F < N ? (E + F + z - 1) / z * z : N, i1, i2;
                if (n > N) n = N;
                armral_status s1 = armral_ldpc_decode_block(n, w1, cs[c].bg, z, F, o1, 10, &i1, ARMRAL_LDPC_CRC_24B);
                armral_status s2 = ref_armral_ldpc_decode_block(n, w2, cs[c].bg, z, F, o2, 10, &i2, ARMRAL_LDPC_CRC_24B);
                e1 += s1 != 0 || memcmp(o1, d, kp / 8);
                e2 += s2 != 0 || memcmp(o2, d, kp / 8);
            }
            report_fer(cs[c].n, snr, frames, e1, e2, &r);
        }
    }
    h_report(&r);
}

static void fer_polar(int frames)
{
    static const struct { uint32_t k, e; int l; double snr[3]; const char *n; } cs[] = {
        {56, 108, 8, {-1.0, 0.0, 1.0}, "polar K=56 (incl. CRC24) E=108 L=8"},
        {164, 432, 8, {-1.5, -0.75, 0.0}, "polar K=164 E=432 L=8"},
        {64, 864, 4, {-6.0, -5.0, -4.0}, "polar K=64 E=864 L=4 (repetition)"},
        {100, 300, 1, {0.0, 1.0, 2.0}, "polar K=100 E=300 L=1 (SC)"},
    };
    struct h_res r;
    h_res_init(&r, "armral_polar_decode_block (FER vs ArmRAL)", "FER");
    for (unsigned c = 0; c < sizeof cs / sizeof cs[0]; c++) {
        uint32_t k = cs[c].k, e = cs[c].e, n = 32;
        /* TS 38.212 5.3.1 code length, n_max = 10 */
        { int ce = 0; while ((1u << ce) < e) ce++;
          int n1 = (8 * e <= 9u * (1u << (ce - 1)) && 16 * k < 9 * e) ? ce - 1 : ce, n2 = 0;
          while ((1u << n2) < 8 * k) n2++;
          int ln = n1 < n2 ? n1 : n2; ln = ln < 10 ? ln : 10; ln = ln > 5 ? ln : 5; n = 1u << ln; }
        uint8_t frozen[1024], c_[32], u[128], dd[128], f_[1100], u1[8 * 128], u2[8 * 128], c1[32], c2[32];
        armral_polar_frozen_mask(n, e, k, 0, 0, frozen);
        for (int s = 0; s < 3; s++) {
            double snr = cs[c].snr[s], sigma = sqrt(1 / pow(10, snr / 10));
            int e1 = 0, e2 = 0;
            for (int f = 0; f < frames; f++) {
                memset(c_, 0, sizeof c_);
                h_bytes(c_, (k - 24) / 8);
                armral_crc_attach(ARMRAL_CRC_24B, k - 24, c_);
                armral_polar_subchannel_interleave(n, k, frozen, c_, u);
                armral_polar_encode_block(n, u, dd);
                armral_polar_rate_matching(n, e, k, ARMRAL_POLAR_IBIL_DISABLE, dd, f_);
                static int8_t ch[8192], r1[1024], r2[1024];
                for (uint32_t i = 0; i < e; i++)
                    ch[i] = llr_of(getb(f_, i), sigma, h_gauss());
                armral_polar_rate_recovery(n, e, k, ARMRAL_POLAR_IBIL_DISABLE, ch, r1);
                ref_armral_polar_rate_recovery(n, e, k, ARMRAL_POLAR_IBIL_DISABLE, ch, r2);
                armral_polar_decode_block(n, frozen, cs[c].l, r1, u1);
                ref_armral_polar_decode_block(n, frozen, cs[c].l, r2, u2);
                /* first candidate whose CRC passes, else the best one */
                int ok1 = 0, ok2 = 0;
                for (int pass = 0; pass < 2; pass++) {
                    const uint8_t *U = pass ? u2 : u1;
                    uint8_t *C = pass ? c2 : c1;
                    int pick = 0;
                    for (int l = 0; l < cs[c].l; l++) {
                        uint64_t crc = 1;
                        armral_polar_subchannel_deinterleave(k, frozen, U + l * n / 8, C);
                        armral_crc_compute(ARMRAL_CRC_24B, k, C, &crc);
                        if (crc == 0) { pick = l; break; }
                    }
                    armral_polar_subchannel_deinterleave(k, frozen, U + pick * n / 8, C);
                    int ok = !memcmp(C, c_, k / 8);
                    if (pass) ok2 = ok; else ok1 = ok;
                }
                e1 += !ok1;
                e2 += !ok2;
            }
            report_fer(cs[c].n, snr, frames, e1, e2, &r);
        }
    }
    h_report(&r);
}

static void fer_turbo(int frames)
{
    static const struct { uint32_t k, e; double snr[3]; const char *n; } cs[] = {
        {6144, 18444, {-1.4, -1.2, -1.0}, "turbo K=6144 R=1/3"},
        {1024, 1500, {3.5, 4.0, 4.5}, "turbo K=1024 R=2/3"},
        {40, 132, {-1.0, 0.0, 1.0}, "turbo K=40 R=0.3"},
    };
    struct h_res r;
    h_res_init(&r, "armral_turbo_decode_block (FER vs ArmRAL)", "FER");
    static uint8_t src[800], s0[800], s1_[800], s2_[800], e_[3000], o1[800], o2[800];
    static int8_t ch[20000], a[3][6200], b[3][6200];
    for (unsigned c = 0; c < sizeof cs / sizeof cs[0]; c++) {
        uint32_t k = cs[c].k, d = k + 4, e = cs[c].e;
        for (int s = 0; s < 3; s++) {
            double snr = cs[c].snr[s], sigma = sqrt(1 / pow(10, snr / 10));
            int e1 = 0, e2 = 0;
            for (int f = 0; f < frames; f++) {
                h_bytes(src, k / 8);
                armral_turbo_encode_block(src, k, s0, s1_, s2_);
                armral_turbo_rate_matching(d, e, 0, s0, s1_, s2_, e_);
                for (uint32_t i = 0; i < e; i++)
                    ch[i] = llr_of(getb(e_, i), sigma, h_gauss());
                memset(a, 0, sizeof a); memset(b, 0, sizeof b);
                armral_turbo_rate_recovery(d, e, 0, ch, a[0], a[1], a[2]);
                ref_armral_turbo_rate_recovery(d, e, 0, ch, b[0], b[1], b[2]);
                armral_turbo_decode_block(a[0], a[1], a[2], k, o1, 8, NULL);
                ref_armral_turbo_decode_block(b[0], b[1], b[2], k, o2, 8, NULL);
                e1 += memcmp(o1, src, k / 8) != 0;
                e2 += memcmp(o2, src, k / 8) != 0;
            }
            report_fer(cs[c].n, snr, frames, e1, e2, &r);
        }
    }
    h_report(&r);
}

static void fer_tbcc(int frames)
{
    static const struct { uint32_t k; double snr[3]; const char *n; } cs[] = {
        {40, {-2.0, -1.0, 0.0}, "TBCC K=40 (LTE DCI)"},
        {120, {-2.0, -1.0, 0.0}, "TBCC K=120"},
        {512, {-1.0, -0.5, 0.0}, "TBCC K=512"},
    };
    struct h_res r;
    h_res_init(&r, "armral_tail_biting_convolutional_decode_block (FER)", "FER");
    static uint8_t src[80], d0[80], d1[80], d2[80], o1[80], o2[80];
    static int8_t l0[600], l1[600], l2[600];
    for (unsigned c = 0; c < sizeof cs / sizeof cs[0]; c++) {
        uint32_t k = cs[c].k;
        for (int s = 0; s < 3; s++) {
            double snr = cs[c].snr[s], sigma = sqrt(1 / pow(10, snr / 10));
            int e1 = 0, e2 = 0;
            for (int f = 0; f < frames; f++) {
                h_bytes(src, k / 8);
                armral_tail_biting_convolutional_encode_block(src, k, d0, d1, d2);
                for (uint32_t i = 0; i < k; i++) {
                    l0[i] = llr_of(getb(d0, i), sigma, h_gauss());
                    l1[i] = llr_of(getb(d1, i), sigma, h_gauss());
                    l2[i] = llr_of(getb(d2, i), sigma, h_gauss());
                }
                armral_tail_biting_convolutional_decode_block(l0, l1, l2, k, 4, o1);
                ref_armral_tail_biting_convolutional_decode_block(l0, l1, l2, k, 4, o2);
                e1 += memcmp(o1, src, k / 8) != 0;
                e2 += memcmp(o2, src, k / 8) != 0;
            }
            report_fer(cs[c].n, snr, frames, e1, e2, &r);
        }
    }
    h_report(&r);
}

void t_fer(int frames)
{
    const char *only = getenv("H_FER");      /* ldpc, polar, turbo or tbcc */
    if (!only || !strcmp(only, "ldpc")) fer_ldpc(frames);
    if (!only || !strcmp(only, "polar")) fer_polar(frames);
    if (!only || !strcmp(only, "turbo")) fer_turbo(frames);
    if (!only || !strcmp(only, "tbcc")) fer_tbcc(frames);
}

/* bit-exact encoders of the TBCC (part of the "tbcc" family) */
void t_tbcc(void)
{
    struct h_res r, rd;
    h_res_init(&r, "armral_tail_biting_convolutional_encode_block", "bit-exact");
    h_res_init(&rd, "armral_tail_biting_convolutional_decode_block (noiseless)", "bit-exact");
    static uint8_t src[800], a[3][800], b[3][800], o1[800], o2[800];
    static int8_t l[3][6400];
    for (int it = 0; it < 300; it++) {
        uint32_t k = 8 + (uint32_t)(h_rnd() % 2000);
        h_bytes(src, sizeof src);
        memset(a, 0, sizeof a); memset(b, 0, sizeof b);
        armral_tail_biting_convolutional_encode_block(src, k, a[0], a[1], a[2]);
        ref_armral_tail_biting_convolutional_encode_block(src, k, b[0], b[1], b[2]);
        int ok = 1;
        for (int s = 0; s < 3; s++) {
            ok &= !memcmp(a[s], b[s], k / 8);
            if (k % 8)
                ok &= ((a[s][k / 8] ^ b[s][k / 8]) & (0xff00 >> (k % 8))) == 0;
        }
        r.cases++; r.ok += ok;
        if (it % 5 == 0 && k <= 1000) {
            for (int s = 0; s < 3; s++)
                for (uint32_t i = 0; i < k; i++) l[s][i] = getb(b[s], i) ? -60 : 60;
            memset(o1, 0, sizeof o1); memset(o2, 0, sizeof o2);
            armral_tail_biting_convolutional_decode_block(l[0], l[1], l[2], k, 4, o1);
            ref_armral_tail_biting_convolutional_decode_block(l[0], l[1], l[2], k, 4, o2);
            rd.cases++;
            rd.ok += !memcmp(o1, o2, (k + 7) / 8) && (k % 8 ? 1 : 1);
        }
    }
    h_report(&r);
    h_report(&rd);
}
