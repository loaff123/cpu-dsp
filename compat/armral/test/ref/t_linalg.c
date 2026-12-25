/* Matrix inversion, pseudo-inverse, MIMO solve: numeric against double. */
#include "harness.h"

typedef struct { double re, im; } cd;
static cd cm(cd a, cd b) { return (cd){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

/* double Gauss-Jordan inverse */
static void dinv(int n, const cd *a, cd *o)
{
    cd m[16][32];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 2 * n; j++)
            m[i][j] = j < n ? a[i * n + j] : (cd){j - n == i, 0};
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int i = c; i < n; i++)
            if (hypot(m[i][c].re, m[i][c].im) > hypot(m[p][c].re, m[p][c].im)) p = i;
        for (int j = 0; j < 2 * n; j++) { cd t = m[c][j]; m[c][j] = m[p][j]; m[p][j] = t; }
        double d = m[c][c].re * m[c][c].re + m[c][c].im * m[c][c].im;
        cd r = {m[c][c].re / d, -m[c][c].im / d};
        for (int j = 0; j < 2 * n; j++) m[c][j] = cm(m[c][j], r);
        for (int i = 0; i < n; i++) {
            if (i == c) continue;
            cd f = m[i][c];
            for (int j = 0; j < 2 * n; j++) {
                cd t = cm(f, m[c][j]);
                m[i][j].re -= t.re; m[i][j].im -= t.im;
            }
        }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) o[i * n + j] = m[i][n + j];
}

static void rnd_mat(int n, cd *a, int herm)
{
    cd b[256];
    for (int i = 0; i < n * n; i++) b[i] = (cd){h_gauss(), h_gauss()};
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (herm) {
                cd s = {i == j ? n : 0, 0};
                for (int t = 0; t < n; t++) {
                    cd p = cm(b[i * n + t], (cd){b[j * n + t].re, -b[j * n + t].im});
                    s.re += p.re; s.im += p.im;
                }
                a[i * n + j] = s;
            } else {
                a[i * n + j] = b[i * n + j];
                if (i == j) a[i * n + j].re += 2 * sqrt(n);
            }
        }
}

static void tof(const cd *a, armral_cmplx_f32_t *f, int n)
{
    for (int i = 0; i < n; i++) { f[i].re = (float)a[i].re; f[i].im = (float)a[i].im; }
}
static void back(const cd *f32in, armral_cmplx_f32_t *f, int n) { (void)f32in; (void)f; (void)n; }
static void fd(const armral_cmplx_f32_t *f, double *d, int n)
{
    for (int i = 0; i < n; i++) { d[2 * i] = f[i].re; d[2 * i + 1] = f[i].im; }
}

void t_linalg(void)
{
    static const int sizes[] = {2, 3, 4, 8, 16};
    static armral_cmplx_f32_t A[65536], O1[65536], O2[65536];
    static cd ad[65536], od[65536];
    static double d1[131072], d2[131072], dx[131072];
    (void)back;
    for (int herm = 0; herm < 2; herm++)
        for (int si = 0; si < 5; si++) {
            int n = sizes[si];
            char name[96];
            snprintf(name, sizeof name, "%s (%dx%d)", herm ? "armral_cmplx_hermitian_mat_inverse_f32" : "armral_cmplx_mat_inverse_f32", n, n);
            struct h_res r;
            h_res_init(&r, strdup(name), "numeric");
            for (int it = 0; it < 100; it++) {
                rnd_mat(n, ad, herm);
                tof(ad, A, n * n);
                for (int i = 0; i < n * n; i++) ad[i] = (cd){A[i].re, A[i].im};   /* exact = inverse of the float input */
                dinv(n, ad, od);
                if (herm) {
                    armral_cmplx_hermitian_mat_inverse_f32(n, A, O1);
                    ref_armral_cmplx_hermitian_mat_inverse_f32(n, A, O2);
                } else {
                    armral_cmplx_mat_inverse_f32(n, A, O1);
                    ref_armral_cmplx_mat_inverse_f32(n, A, O2);
                }
                fd(O1, d1, n * n); fd(O2, d2, n * n);
                for (int i = 0; i < n * n; i++) { dx[2 * i] = od[i].re; dx[2 * i + 1] = od[i].im; }
                h_numeric(&r, d1, d2, dx, n * n, 1e-5);
            }
            h_report(&r);
        }
    /* f16 Hermitian */
    for (int n = 2; n <= 4; n++) {
        char name[96];
        snprintf(name, sizeof name, "armral_cmplx_hermitian_mat_inverse_f16 (%dx%d)", n, n);
        struct h_res r;
        h_res_init(&r, strdup(name), "numeric");
        armral_cmplx_f16_t H[16], P1[16], P2[16];
        for (int it = 0; it < 100; it++) {
            rnd_mat(n, ad, 1);
            for (int i = 0; i < n * n; i++) {
                H[i].re = (armral_half)(ad[i].re / n); H[i].im = (armral_half)(ad[i].im / n);
                ad[i] = (cd){(double)H[i].re, (double)H[i].im};
            }
            dinv(n, ad, od);
            armral_cmplx_hermitian_mat_inverse_f16(n, H, P1);
            ref_armral_cmplx_hermitian_mat_inverse_f16(n, H, P2);
            for (int i = 0; i < n * n; i++) {
                d1[2 * i] = (double)P1[i].re; d1[2 * i + 1] = (double)P1[i].im;
                d2[2 * i] = (double)P2[i].re; d2[2 * i + 1] = (double)P2[i].im;
                dx[2 * i] = od[i].re; dx[2 * i + 1] = od[i].im;
            }
            h_numeric(&r, d1, d2, dx, n * n, 2e-3);
        }
        h_report(&r);
    }
    /* batches */
    const char *bn[4] = {"armral_cmplx_mat_inverse_batch_f32", "armral_cmplx_hermitian_mat_inverse_batch_f32",
                         "armral_cmplx_mat_inverse_batch_f32_pa", "armral_cmplx_hermitian_mat_inverse_batch_f32_pa"};
    for (int f = 0; f < 4; f++) {
        struct h_res r;
        h_res_init(&r, bn[f], "numeric");
        int herm = f & 1;
        for (int it = 0; it < 60; it++) {
            int n = 2 + it % 3, nm = (1 + (int)(h_rnd() % 6)) * 4 * (herm ? n : 1);
            for (int b = 0; b < nm; b++) {
                rnd_mat(n, ad, herm);
                for (int e = 0; e < n * n; e++) {
                    A[e * nm + b].re = (float)ad[e].re; A[e * nm + b].im = (float)ad[e].im;
                }
            }
            if (f < 2) {
                if (herm) {
                    armral_cmplx_hermitian_mat_inverse_batch_f32(nm, n, A, O1);
                    ref_armral_cmplx_hermitian_mat_inverse_batch_f32(nm, n, A, O2);
                } else {
                    armral_cmplx_mat_inverse_batch_f32(nm, n, A, O1);
                    ref_armral_cmplx_mat_inverse_batch_f32(nm, n, A, O2);
                }
            } else {
                const armral_cmplx_f32_t *ps[16];
                armral_cmplx_f32_t *p1[16], *p2[16];
                for (int e = 0; e < n * n; e++) { ps[e] = A + e * nm; p1[e] = O1 + e * nm; p2[e] = O2 + e * nm; }
                if (herm) {
                    armral_cmplx_hermitian_mat_inverse_batch_f32_pa(nm, n, ps, p1);
                    ref_armral_cmplx_hermitian_mat_inverse_batch_f32_pa(nm, n, ps, p2);
                } else {
                    armral_cmplx_mat_inverse_batch_f32_pa(nm, n, ps, p1);
                    ref_armral_cmplx_mat_inverse_batch_f32_pa(nm, n, ps, p2);
                }
            }
            for (int b = 0; b < nm; b++) {
                cd x[16], y[16];
                for (int e = 0; e < n * n; e++) x[e] = (cd){A[e * nm + b].re, A[e * nm + b].im};
                dinv(n, x, y);
                for (int e = 0; e < n * n; e++) { dx[2 * (e * nm + b)] = y[e].re; dx[2 * (e * nm + b) + 1] = y[e].im; }
            }
            fd(O1, d1, n * n * nm); fd(O2, d2, n * n * nm);
            h_numeric(&r, d1, d2, dx, n * n * nm, 1e-5);
        }
        h_report(&r);
    }
    /* pseudo-inverse */
    struct h_res rp, rpn;
    h_res_init(&rp, "armral_cmplx_pseudo_inverse_direct_f32", "numeric");
    h_res_init(&rpn, "armral_cmplx_pseudo_inverse_direct_f32_noalloc", "numeric");
    static const int ps_[6] = {1, 2, 3, 4, 8, 16};
    for (int it = 0; it < 120; it++) {
        int s = ps_[it % 6], o = s + (int)(h_rnd() % 24);
        int m = it & 1 ? s : o, n = it & 1 ? o : s;
        float lambda = (float)(0.01 + h_unif());
        for (int i = 0; i < m * n; i++) { A[i].re = (float)h_gauss(); A[i].im = (float)h_gauss(); }
        armral_cmplx_pseudo_inverse_direct_f32(m, n, lambda, A, O1);
        ref_armral_cmplx_pseudo_inverse_direct_f32(m, n, lambda, A, O2);
        /* exact: m <= n: A^H (A A^H + l I)^-1 ; else (A^H A + l I)^-1 A^H */
        cd G[256], Gi[256];
        for (int i = 0; i < s; i++)
            for (int j = 0; j < s; j++) {
                cd acc = {i == j ? lambda : 0, 0};
                int K = m <= n ? n : m;
                for (int t = 0; t < K; t++) {
                    cd x = m <= n ? (cd){A[i * n + t].re, A[i * n + t].im} : (cd){A[t * n + i].re, -A[t * n + i].im};
                    cd y = m <= n ? (cd){A[j * n + t].re, -A[j * n + t].im} : (cd){A[t * n + j].re, A[t * n + j].im};
                    cd p = cm(x, y);
                    acc.re += p.re; acc.im += p.im;
                }
                G[i * s + j] = acc;
            }
        dinv(s, G, Gi);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++) {
                cd acc = {0, 0};
                for (int t = 0; t < s; t++) {
                    cd p = m <= n ? cm((cd){A[t * n + i].re, -A[t * n + i].im}, Gi[t * s + j])
                                  : cm(Gi[i * s + t], (cd){A[j * n + t].re, -A[j * n + t].im});
                    acc.re += p.re; acc.im += p.im;
                }
                dx[2 * (i * m + j)] = acc.re; dx[2 * (i * m + j) + 1] = acc.im;
            }
        fd(O1, d1, m * n); fd(O2, d2, m * n);
        h_numeric(&rp, d1, d2, dx, m * n, 1e-5);
        static uint8_t buf[16 * 16 * 8 + 3];
        armral_cmplx_pseudo_inverse_direct_f32_noalloc(m, n, lambda, A, O1, buf);
        fd(O1, d1, m * n);
        h_numeric(&rpn, d1, d2, dx, m * n, 1e-5);
    }
    h_report(&rp); h_report(&rpn);

    /* solve */
    static const struct { const char *n; int nl, na; } sv[5] = {
        {"armral_solve_2x2_f32", 2, 2}, {"armral_solve_2x4_f32", 2, 4}, {"armral_solve_4x4_f32", 4, 4},
        {"armral_solve_1x2_f32", 1, 2}, {"armral_solve_1x4_f32", 1, 4}};
    static armral_cmplx_int16_t Y[4 * 4096], X1[4 * 4096], X2[4 * 4096];
    static float GR[16 * 4096], GI[16 * 4096];
    for (int f = 0; f < 5; f++) {
        struct h_res r, rb;
        char nb[96];
        h_res_init(&r, sv[f].n, "numeric");
        snprintf(nb, sizeof nb, "%s (bit-exact share)", sv[f].n);
        h_res_init(&rb, strdup(nb), "bit-exact");
        for (int it = 0; it < 60; it++) {
            static const int per[3] = {1, 4, 6};
            int pg = per[it % 3], nsc = 12 * (1 + (int)(h_rnd() % 30));
            int nl = sv[f].nl, na = sv[f].na, ng = (nsc + pg - 1) / pg;
            uint32_t ystride = 2 * nsc + 2 * (uint32_t)(h_rnd() % 8), xstride = 2 * nsc + 8, gstride = ng + 3;
            armral_fixed_point_index yfb[4], xfb = 10 + (int)(h_rnd() % 4);
            for (int a = 0; a < na; a++) yfb[a] = 11 + (int)(h_rnd() % 4);
            for (int i = 0; i < na * (int)ystride / 2 + 8; i++) {
                Y[i].re = (int16_t)(h_gauss() * 3000); Y[i].im = (int16_t)(h_gauss() * 3000);
            }
            for (int i = 0; i < nl * na * (int)gstride; i++) { GR[i] = (float)(h_gauss() * 0.4); GI[i] = (float)(h_gauss() * 0.4); }
            memset(X1, 0, sizeof X1); memset(X2, 0, sizeof X2);
            armral_status s1, s2;
            if (nl > 1) {
                s1 = (f == 0 ? armral_solve_2x2_f32 : f == 1 ? armral_solve_2x4_f32 : armral_solve_4x4_f32)(
                    nsc, pg, Y, ystride, yfb, GR, GI, gstride, X1, xstride, xfb);
                s2 = (f == 0 ? ref_armral_solve_2x2_f32 : f == 1 ? ref_armral_solve_2x4_f32 : ref_armral_solve_4x4_f32)(
                    nsc, pg, Y, ystride, yfb, GR, GI, gstride, X2, xstride, xfb);
            } else {
                s1 = (f == 3 ? armral_solve_1x2_f32 : armral_solve_1x4_f32)(nsc, pg, Y, ystride, yfb, GR, GI, gstride, X1, xfb);
                s2 = (f == 3 ? ref_armral_solve_1x2_f32 : ref_armral_solve_1x4_f32)(nsc, pg, Y, ystride, yfb, GR, GI, gstride, X2, xfb);
                xstride = 0;
            }
            if (!h_status(&r, s1, s2)) { r.cases++; continue; }
            int cnt = 0;
            for (int l = 0; l < nl; l++)
                for (int sc = 0; sc < nsc; sc++, cnt++) {
                    cd acc = {0, 0};
                    for (int a = 0; a < na; a++) {
                        const int16_t *yy = (const int16_t *)Y + a * ystride + 2 * sc;
                        cd yv = {yy[0] / (double)(1 << yfb[a]), yy[1] / (double)(1 << yfb[a])};
                        int e = (l * na + a) * gstride + sc / pg;
                        cd p = cm(yv, (cd){GR[e], GI[e]});
                        acc.re += p.re; acc.im += p.im;
                    }
                    const int16_t *x1 = (const int16_t *)X1 + l * xstride + 2 * sc, *x2 = (const int16_t *)X2 + l * xstride + 2 * sc;
                    dx[2 * cnt] = acc.re * (1 << xfb); dx[2 * cnt + 1] = acc.im * (1 << xfb);
                    d1[2 * cnt] = x1[0]; d1[2 * cnt + 1] = x1[1];
                    d2[2 * cnt] = x2[0]; d2[2 * cnt + 1] = x2[1];
                }
            h_numeric(&r, d1, d2, dx, cnt, 1e-4);
            rb.cases++;
            rb.ok += !memcmp(d1, d2, sizeof(double) * 2 * cnt);
        }
        h_report(&r);
        snprintf(rb.note, sizeof rb.note, "informational");
        h_report(&rb);
    }
}

/* ---- SVD: singular values against a double one-sided Jacobi, and the
 * reconstruction / orthogonality of the singular vectors ---- */
static void dsvd_values(int m, int n, const armral_cmplx_f32_t *a, double *s)
{
    static cd W[65536];
    for (int i = 0; i < m * n; i++) W[i] = (cd){a[i].re, a[i].im};
    for (int sweep = 0; sweep < 60; sweep++) {
        int rot = 0;
        for (int p = 0; p < n - 1; p++)
            for (int q = p + 1; q < n; q++) {
                double al = 0, be = 0, gr = 0, gi = 0;
                for (int i = 0; i < m; i++) {
                    cd x = W[p * m + i], y = W[q * m + i];
                    al += x.re * x.re + x.im * x.im; be += y.re * y.re + y.im * y.im;
                    gr += x.re * y.re + x.im * y.im; gi += x.re * y.im - x.im * y.re;
                }
                double g = hypot(gr, gi);
                if (g <= 1e-15 * sqrt(al * be)) continue;
                rot = 1;
                double z = (be - al) / (2 * g), t = (z >= 0 ? 1 : -1) / (fabs(z) + sqrt(1 + z * z));
                double c = 1 / sqrt(1 + t * t), sn = c * t, er = gr / g, ei = -gi / g;
                for (int i = 0; i < m; i++) {
                    cd x = W[p * m + i], y = W[q * m + i];
                    cd yy = {y.re * er - y.im * ei, y.im * er + y.re * ei};
                    W[p * m + i] = (cd){c * x.re - sn * yy.re, c * x.im - sn * yy.im};
                    W[q * m + i] = (cd){sn * x.re + c * yy.re, sn * x.im + c * yy.im};
                }
            }
        if (!rot) break;
    }
    for (int j = 0; j < n; j++) {
        double v = 0;
        for (int i = 0; i < m; i++) v += W[j * m + i].re * W[j * m + i].re + W[j * m + i].im * W[j * m + i].im;
        s[j] = sqrt(v);
    }
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (s[j] > s[i]) { double t = s[i]; s[i] = s[j]; s[j] = t; }
}

/* ||A - U S V^H|| / ||A|| + ||U^H U - I|| + ||V^H V - I|| */
static double svd_resid(int m, int n, const armral_cmplx_f32_t *a, const float *s,
                        const armral_cmplx_f32_t *u, const armral_cmplx_f32_t *vt)
{
    double e = 0, na = 0, eo = 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            cd acc = {0, 0};
            for (int k = 0; k < n; k++) {
                cd p = cm((cd){u[k * m + i].re * s[k], u[k * m + i].im * s[k]}, (cd){vt[j * n + k].re, vt[j * n + k].im});
                acc.re += p.re; acc.im += p.im;
            }
            cd x = {a[j * m + i].re, a[j * m + i].im};
            e += (x.re - acc.re) * (x.re - acc.re) + (x.im - acc.im) * (x.im - acc.im);
            na += x.re * x.re + x.im * x.im;
        }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            cd uu = {0, 0}, vv = {0, 0};
            for (int k = 0; k < m; k++) {
                cd p = cm((cd){u[i * m + k].re, -u[i * m + k].im}, (cd){u[j * m + k].re, u[j * m + k].im});
                uu.re += p.re; uu.im += p.im;
            }
            for (int k = 0; k < n; k++) {   /* rows of V^H: vt[i + k n] */
                cd p = cm((cd){vt[k * n + i].re, vt[k * n + i].im}, (cd){vt[k * n + j].re, -vt[k * n + j].im});
                vv.re += p.re; vv.im += p.im;
            }
            uu.re -= i == j; vv.re -= i == j;
            eo += uu.re * uu.re + uu.im * uu.im + vv.re * vv.re + vv.im * vv.im;
        }
    return sqrt(e / na) + sqrt(eo);
}

void t_svd(void)
{
    struct h_res rs, rv, rn;
    h_res_init(&rs, "armral_svd_cf32 (singular values)", "numeric");
    h_res_init(&rv, "armral_svd_cf32 (vectors: residual)", "numeric");
    h_res_init(&rn, "armral_svd_cf32_noalloc (singular values)", "numeric");
    static armral_cmplx_f32_t A[65536], A1[65536], A2[65536], U1[65536], U2[65536], V1[4096], V2[4096];
    static float S1[256], S2[256];
    static double ds[256], d1[512], d2[512], dx[512];
    static uint8_t buf[1 << 20];
    for (int it = 0; it < 80; it++) {
        int n = 2 + (int)(h_rnd() % 15), m = n + (int)(h_rnd() % 48);   /* ArmRAL crashes on n = 1 */
        for (int i = 0; i < m * n; i++) { A[i].re = (float)h_gauss(); A[i].im = (float)h_gauss(); }
        memcpy(A1, A, sizeof(A[0]) * m * n);
        memcpy(A2, A, sizeof(A[0]) * m * n);
        if (getenv("H_TRACE")) fprintf(stderr, "svd m=%d n=%d\n", m, n);
        armral_status s1 = armral_svd_cf32(true, m, n, A1, S1, U1, V1);
        if (getenv("H_TRACE")) fprintf(stderr, " ours ok\n");
        armral_status s2 = ref_armral_svd_cf32(true, m, n, A2, S2, U2, V2);
        if (!h_status(&rs, s1, s2)) { rs.cases++; continue; }
        dsvd_values(m, n, A, ds);
        for (int j = 0; j < n; j++) { d1[2 * j] = S1[j]; d2[2 * j] = S2[j]; dx[2 * j] = ds[j]; d1[2 * j + 1] = d2[2 * j + 1] = dx[2 * j + 1] = 0; }
        h_numeric(&rs, d1, d2, dx, n, 1e-6);
        double e1 = svd_resid(m, n, A, S1, U1, V1), e2 = svd_resid(m, n, A, S2, U2, V2);
        rv.cases++;
        rv.ok += e1 <= 1.25 * e2 || e1 < 1e-5;
        if (e1 > rv.worst) rv.worst = e1;
        double prev = 0;
        if (rv.note[0]) sscanf(rv.note, "ref worst %lf", &prev);
        snprintf(rv.note, sizeof rv.note, "ref worst %.3g", e2 > prev ? e2 : prev);
        memcpy(A1, A, sizeof(A[0]) * m * n);
        armral_svd_cf32_noalloc(false, m, n, A1, S1, NULL, NULL, buf);
        for (int j = 0; j < n; j++) d1[2 * j] = S1[j];
        h_numeric(&rn, d1, d2, dx, n, 1e-6);
    }
    h_report(&rs); h_report(&rv); h_report(&rn);
}
