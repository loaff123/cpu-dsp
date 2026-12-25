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

/* ---- FIR ---- */
void t_fir(void)
{
    static armral_cmplx_f32_t x[9000], b[80], y1[9000], y2[9000];
    static armral_cmplx_f16_t hx[9000], hb[80], hy1[9000], hy2[9000];
    static armral_cmplx_int16_t ix[9000], ib[80], iy1[9000], iy2[9000];
    static double d1[18000], d2[18000], dx[18000];
    for (int dec = 0; dec < 2; dec++) {
        struct h_res rf, rh, ri;
        h_res_init(&rf, dec ? "armral_fir_filter_cf32_decimate_2" : "armral_fir_filter_cf32", "numeric");
        h_res_init(&rh, dec ? "armral_fir_filter_cf16_decimate_2" : "armral_fir_filter_cf16", "numeric");
        h_res_init(&ri, dec ? "armral_fir_filter_cs16_decimate_2" : "armral_fir_filter_cs16", "bit-exact");
        for (int it = 0; it < 100; it++) {
            uint32_t size = 8 * (1 + (uint32_t)(h_rnd() % 400)), taps = 1 + (uint32_t)(h_rnd() % 64);
            uint32_t nin = size + taps + 16, nout = dec ? size / 2 : size;
            memset(x, 0, sizeof x); memset(b, 0, sizeof b);
            memset(hx, 0, sizeof hx); memset(hb, 0, sizeof hb);
            memset(ix, 0, sizeof ix); memset(ib, 0, sizeof ib);
            for (uint32_t i = 0; i < size + taps; i++) {
                x[i].re = (float)h_gauss(); x[i].im = (float)h_gauss();
                hx[i].re = (armral_half)(h_gauss() * 0.5); hx[i].im = (armral_half)(h_gauss() * 0.5);
                ix[i].re = (int16_t)(h_gauss() * 6000); ix[i].im = (int16_t)(h_gauss() * 6000);
            }
            for (uint32_t i = 0; i < taps; i++) {
                b[i].re = (float)h_gauss() / taps; b[i].im = (float)h_gauss() / taps;
                hb[i].re = (armral_half)(h_gauss() / taps); hb[i].im = (armral_half)(h_gauss() / taps);
                ib[i].re = (int16_t)(h_gauss() * 30000 / taps); ib[i].im = (int16_t)(h_gauss() * 30000 / taps);
            }
            (void)nin;
            if (dec) {
                armral_fir_filter_cf32_decimate_2(size, taps, x, b, y1);
                ref_armral_fir_filter_cf32_decimate_2(size, taps, x, b, y2);
            } else {
                armral_fir_filter_cf32(size, taps, x, b, y1);
                ref_armral_fir_filter_cf32(size, taps, x, b, y2);
            }
            for (uint32_t n = 0; n < nout; n++) {
                double sr = 0, si = 0;
                for (uint32_t t = 0; t < taps; t++) {
                    armral_cmplx_f32_t v = x[(dec ? 2 : 1) * n + t];
                    sr += (double)v.re * b[t].re - (double)v.im * b[t].im;
                    si += (double)v.re * b[t].im + (double)v.im * b[t].re;
                }
                dx[2 * n] = sr; dx[2 * n + 1] = si;
                d1[2 * n] = y1[n].re; d1[2 * n + 1] = y1[n].im; d2[2 * n] = y2[n].re; d2[2 * n + 1] = y2[n].im;
            }
            h_numeric(&rf, d1, d2, dx, nout, 1e-6);
            if (dec) {
                armral_fir_filter_cf16_decimate_2(size, taps, hx, hb, hy1);
                ref_armral_fir_filter_cf16_decimate_2(size, taps, hx, hb, hy2);
            } else {
                armral_fir_filter_cf16(size, taps, hx, hb, hy1);
                ref_armral_fir_filter_cf16(size, taps, hx, hb, hy2);
            }
            for (uint32_t n = 0; n < nout; n++) {
                double sr = 0, si = 0;
                for (uint32_t t = 0; t < taps; t++) {
                    armral_cmplx_f16_t v = hx[(dec ? 2 : 1) * n + t];
                    sr += (double)v.re * (double)hb[t].re - (double)v.im * (double)hb[t].im;
                    si += (double)v.re * (double)hb[t].im + (double)v.im * (double)hb[t].re;
                }
                dx[2 * n] = sr; dx[2 * n + 1] = si;
                d1[2 * n] = (double)hy1[n].re; d1[2 * n + 1] = (double)hy1[n].im;
                d2[2 * n] = (double)hy2[n].re; d2[2 * n + 1] = (double)hy2[n].im;
            }
            h_numeric(&rh, d1, d2, dx, nout, 2e-3);
            memset(iy1, 0, sizeof iy1); memset(iy2, 0, sizeof iy2);
            if (dec) {
                armral_fir_filter_cs16_decimate_2(size, taps, ix, ib, iy1);
                ref_armral_fir_filter_cs16_decimate_2(size, taps, ix, ib, iy2);
            } else {
                armral_fir_filter_cs16(size, taps, ix, ib, iy1);
                ref_armral_fir_filter_cs16(size, taps, ix, ib, iy2);
            }
            if (!h_same(&ri, iy1, iy2, 4 * nout) && getenv("H_DEBUG")) {
                uint32_t q = 0;
                while (!memcmp(iy1 + q, iy2 + q, 4)) q++;
                printf("  fir16 dec=%d size=%u taps=%u at %u: %d,%d vs %d,%d\n", dec, size, taps, q, iy1[q].re, iy1[q].im, iy2[q].re, iy2[q].im);
            }
        }
        h_report(&rf); h_report(&rh); h_report(&ri);
    }
}

/* ---- compression ---- */
#define CMP_TEST(KIND, W)                                                                        \
    do {                                                                                         \
        struct h_res rc, rd;                                                                     \
        h_res_init(&rc, "armral_" #KIND "_compr_" #W "bit", "bit-exact");                        \
        h_res_init(&rd, "armral_" #KIND "_decompr_" #W "bit", "bit-exact");                      \
        static armral_compressed_data_##W##bit c1[300], c2[300];                                 \
        for (int it = 0; it < 200; it++) {                                                       \
            uint32_t np = 1 + (uint32_t)(h_rnd() % 270);                                         \
            double amp = it % 4 == 0 ? 30000 : it % 4 == 1 ? 3000 : it % 4 == 2 ? 300 : 20;      \
            for (uint32_t i = 0; i < 12 * np; i++) {                                             \
                x[i].re = (int16_t)fmax(-32768, fmin(32767, h_gauss() * amp));                   \
                x[i].im = (int16_t)fmax(-32768, fmin(32767, h_gauss() * amp));                   \
            }                                                                                    \
            if (it % 9 == 0) { x[0].re = -32768; x[1].im = 32767; }                              \
            armral_cmplx_int16_t sc = {(int16_t)(h_rnd() % 65536), (int16_t)(h_rnd() % 65536)};  \
            const armral_cmplx_int16_t *s = it % 3 == 0 ? &sc : NULL;                            \
            memset(c1, 0, sizeof c1); memset(c2, 0, sizeof c2);                                  \
            armral_##KIND##_compr_##W##bit(np, x, c1, s);                                        \
            ref_armral_##KIND##_compr_##W##bit(np, x, c2, s);                                    \
            h_same(&rc, c1, c2, sizeof(c1[0]) * np);                                             \
            memset(y1, 0, sizeof y1); memset(y2, 0, sizeof y2);                                  \
            armral_##KIND##_decompr_##W##bit(np, c2, y1, s);                                     \
            ref_armral_##KIND##_decompr_##W##bit(np, c2, y2, s);                                 \
            h_same(&rd, y1, y2, sizeof(y1[0]) * 12 * np);                                        \
        }                                                                                        \
        h_report(&rc);                                                                           \
        h_report(&rd);                                                                           \
    } while (0)

void t_compress(void)
{
    static armral_cmplx_int16_t x[12 * 300], y1[12 * 300], y2[12 * 300];
    CMP_TEST(block_float, 8);
    CMP_TEST(block_float, 9);
    CMP_TEST(block_float, 12);
    CMP_TEST(block_float, 14);
    CMP_TEST(block_scaling, 8);
    CMP_TEST(block_scaling, 9);
    CMP_TEST(block_scaling, 14);
    CMP_TEST(mu_law, 8);
    CMP_TEST(mu_law, 9);
    CMP_TEST(mu_law, 14);
}
