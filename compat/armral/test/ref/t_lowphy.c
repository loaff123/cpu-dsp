/* Sequence generator, scrambling, modulation, demodulation, correlation. */
#include "harness.h"

void t_lowphy(void)
{
    static uint8_t a[20000], b[20000], src[20000];
    static armral_cmplx_int16_t s1[80000], s2[80000];
    static int8_t l1[160000], l2[160000];
    struct h_res r;
    h_res_init(&r, "armral_seq_generator", "bit-exact");
    for (int it = 0; it < 300; it++) {
        uint32_t len = it < 70 ? (uint32_t)it : (uint32_t)(h_rnd() % 100000);
        uint32_t seed = (uint32_t)h_rnd();
        memset(a, 0x5a, (len + 7) / 8 + 8); memset(b, 0x5a, (len + 7) / 8 + 8);
        armral_seq_generator(len, seed, a);
        ref_armral_seq_generator(len, seed, b);
        h_same(&r, a, b, (len + 7) / 8 + 8);
    }
    h_report(&r);
    h_res_init(&r, "armral_scramble_code_block", "bit-exact");
    for (int it = 0; it < 200; it++) {
        uint32_t len = (uint32_t)(h_rnd() % 100000);
        h_bytes(src, sizeof src); h_bytes(b, sizeof b);
        memset(a, 0, sizeof a);
        static uint8_t c[20000];
        memset(c, 0, sizeof c);
        armral_scramble_code_block(src, b, len, a);
        ref_armral_scramble_code_block(src, b, len, c);
        h_same(&r, a, c, sizeof a);
    }
    h_report(&r);
    static const char *mn[4] = {"QPSK", "16QAM", "64QAM", "256QAM"};
    for (int m = 0; m < 4; m++) {
        struct h_res rm, rd;
        char n1[64], n2[64];
        snprintf(n1, sizeof n1, "armral_modulation (%s)", mn[m]);
        snprintf(n2, sizeof n2, "armral_demodulation (%s)", mn[m]);
        h_res_init(&rm, strdup(n1), "bit-exact");
        h_res_init(&rd, strdup(n2), "bit-exact");
        int qm = 2 + 2 * m;
        for (int it = 0; it < 200; it++) {
            uint32_t ns = (uint32_t)(h_rnd() % 2000) + (it < 20 ? 0 : 1), nbits = ns * qm;
            if (it == 5) nbits = 3;          /* invalid length */
            h_bytes(src, sizeof src);
            memset(s1, 0, sizeof(s1[0]) * (ns + 8)); memset(s2, 0, sizeof(s2[0]) * (ns + 8));
            armral_status st1 = armral_modulation(nbits, m, src, s1);
            armral_status st2 = ref_armral_modulation(nbits, m, src, s2);
            if (h_status(&rm, st1, st2)) h_same(&rm, s1, s2, 4 * (ns + 8)); else rm.cases++;
            /* demodulate noisy symbols at random scales */
            for (uint32_t i = 0; i < ns; i++) {
                double g = 0.5 + h_unif() * 1.5;
                s1[i].re = (int16_t)fmax(-32768, fmin(32767, s2[i].re * g + h_gauss() * 900));
                s1[i].im = (int16_t)fmax(-32768, fmin(32767, s2[i].im * g + h_gauss() * 900));
            }
            if (it % 7 == 0) { s1[0].re = -32768; s1[0].im = 32767; }
            uint16_t ulp = (uint16_t)(it % 5 == 0 ? h_rnd() % 4 : 1 + h_rnd() % 4000);
            memset(l1, 0, ns * qm + 16); memset(l2, 0, ns * qm + 16);
            st1 = armral_demodulation(ns, ulp, m, s1, l1);
            st2 = ref_armral_demodulation(ns, ulp, m, s1, l2);
            if (h_status(&rd, st1, st2)) h_same(&rd, l1, l2, ns * qm + 16); else rd.cases++;
        }
        h_report(&rm);
        h_report(&rd);
    }
    h_res_init(&r, "armral_corr_coeff_i16", "bit-exact");
    for (int it = 0; it < 300; it++) {
        uint32_t n = 1 + (uint32_t)(h_rnd() % 3000);
        double amp = it % 3 == 0 ? 20000 : it % 3 == 1 ? 3000 : 200;
        double rho = h_unif();
        for (uint32_t i = 0; i < n; i++) {
            double xr = h_gauss(), xi = h_gauss();
            s1[i].re = (int16_t)fmax(-32768, fmin(32767, amp * xr));
            s1[i].im = (int16_t)fmax(-32768, fmin(32767, amp * xi));
            s2[i].re = (int16_t)fmax(-32768, fmin(32767, amp * (rho * xr + (1 - rho) * h_gauss())));
            s2[i].im = (int16_t)fmax(-32768, fmin(32767, amp * (rho * xi + (1 - rho) * h_gauss())));
        }
        armral_cmplx_int16_t c1 = {0, 0}, c2 = {1, 1};
        armral_corr_coeff_i16(n, s1, s2, &c1);
        ref_armral_corr_coeff_i16(n, s1, s2, &c2);
        if (!h_same(&r, &c1, &c2, 4)) printf("  corr n=%u amp=%g rho=%g: %d,%d vs %d,%d\n", n, amp, rho, c1.re, c1.im, c2.re, c2.im);
    }
    h_report(&r);
}
