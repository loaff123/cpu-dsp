/* Vector and matrix products: int16 bit-exact, float numeric. */
#include "harness.h"

#define NMAX 4096
static armral_cmplx_int16_t ia[NMAX], ib[NMAX], i1[NMAX], i2[NMAX];
static armral_cmplx_f32_t fa[NMAX], fb[NMAX], f1[NMAX], f2[NMAX];
static armral_cmplx_f16_t ha[NMAX], hb[NMAX], h1[NMAX], h2[NMAX];
static double d1[2 * NMAX], d2[2 * NMAX], dx[2 * NMAX];

static void fill16(armral_cmplx_int16_t *p, int n, int amp)
{
    for (int i = 0; i < n; i++) {
        p[i].re = (int16_t)((int)(h_rnd() % (2 * amp + 1)) - amp);
        p[i].im = (int16_t)((int)(h_rnd() % (2 * amp + 1)) - amp);
    }
}
static void fillf(armral_cmplx_f32_t *p, int n)
{
    for (int i = 0; i < n; i++) {
        p[i].re = (float)h_gauss();
        p[i].im = (float)h_gauss();
    }
}
static void fillh(armral_cmplx_f16_t *p, int n)
{
    for (int i = 0; i < n; i++) {
        p[i].re = (armral_half)(h_gauss() * 0.5);
        p[i].im = (armral_half)(h_gauss() * 0.5);
    }
}
static void tod_f(const armral_cmplx_f32_t *p, double *d, int n)
{
    for (int i = 0; i < n; i++) { d[2 * i] = p[i].re; d[2 * i + 1] = p[i].im; }
}
static void tod_h(const armral_cmplx_f16_t *p, double *d, int n)
{
    for (int i = 0; i < n; i++) { d[2 * i] = (double)p[i].re; d[2 * i + 1] = (double)p[i].im; }
}
/* exact complex matrix product, generic access */
typedef struct { double re, im; } cd;
static cd cmul(cd a, cd b) { return (cd){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

static void split(const armral_cmplx_int16_t *p, int16_t *re, int16_t *im, int n)
{
    for (int i = 0; i < n; i++) { re[i] = p[i].re; im[i] = p[i].im; }
}

void t_math(void)
{
    struct h_res r;
    static int16_t ar[NMAX], ai[NMAX], br[NMAX], bi[NMAX], c1r[NMAX], c1i[NMAX], c2r[NMAX], c2i[NMAX];
    /* ---- int16 vecmul ---- */
    h_res_init(&r, "armral_cmplx_vecmul_i16", "bit-exact");
    for (int it = 0; it < 200; it++) {
        int n = 1 + (int)(h_rnd() % 300);
        fill16(ia, n, it % 3 ? 32767 : 32768);
        fill16(ib, n, 32767);
        if (it % 3 == 0) for (int i = 0; i < n; i++) ia[i].re = ia[i].im = -32768;
        armral_cmplx_vecmul_i16(n, ia, ib, i1);
        ref_armral_cmplx_vecmul_i16(n, ia, ib, i2);
        h_same(&r, i1, i2, 4 * n);
    }
    h_report(&r);
    h_res_init(&r, "armral_cmplx_vecmul_i16_2", "bit-exact");
    for (int it = 0; it < 200; it++) {
        int n = 1 + (int)(h_rnd() % 300);
        fill16(ia, n, 32767); fill16(ib, n, 32767);
        split(ia, ar, ai, n); split(ib, br, bi, n);
        armral_cmplx_vecmul_i16_2(n, ar, ai, br, bi, c1r, c1i);
        ref_armral_cmplx_vecmul_i16_2(n, ar, ai, br, bi, c2r, c2i);
        r.cases++;
        r.ok += !memcmp(c1r, c2r, 2 * n) && !memcmp(c1i, c2i, 2 * n);
    }
    h_report(&r);
    /* ---- int16 dot products ---- */
    typedef armral_status (*dot_fn)(uint32_t, const armral_cmplx_int16_t *,
                                    const armral_cmplx_int16_t *, armral_cmplx_int16_t *);
    typedef armral_status (*dot2_fn)(uint32_t, const int16_t *, const int16_t *, const int16_t *,
                                     const int16_t *, int16_t *, int16_t *);
    struct { const char *n; dot_fn a, b; dot2_fn c, d; int amp; } dots[] = {
        {"armral_cmplx_vecdot_i16", armral_cmplx_vecdot_i16, ref_armral_cmplx_vecdot_i16, 0, 0, 32767},
        {"armral_cmplx_vecdot_i16_32bit", armral_cmplx_vecdot_i16_32bit, ref_armral_cmplx_vecdot_i16_32bit, 0, 0, 32767},
        {"armral_cmplx_vecdot_i16_2", 0, 0, armral_cmplx_vecdot_i16_2, ref_armral_cmplx_vecdot_i16_2, 32767},
        {"armral_cmplx_vecdot_i16_2_32bit", 0, 0, armral_cmplx_vecdot_i16_2_32bit, ref_armral_cmplx_vecdot_i16_2_32bit, 32767},
    };
    for (int f = 0; f < 4; f++) {
        h_res_init(&r, dots[f].n, "bit-exact");
        for (int it = 0; it < 300; it++) {
            int n = 1 + (int)(h_rnd() % 500), amp = it % 2 ? dots[f].amp : 1000 + (int)(h_rnd() % 4000);
            fill16(ia, n, amp); fill16(ib, n, amp);
            armral_cmplx_int16_t x = {0, 0}, y = {1, 1};
            if (dots[f].a) {
                dots[f].a(n, ia, ib, &x);
                dots[f].b(n, ia, ib, &y);
            } else {
                split(ia, ar, ai, n); split(ib, br, bi, n);
                dots[f].c(n, ar, ai, br, bi, &x.re, &x.im);
                dots[f].d(n, ar, ai, br, bi, &y.re, &y.im);
            }
            h_same(&r, &x, &y, 4);
        }
        h_report(&r);
    }
    /* ---- float vecmul / vecdot ---- */
    h_res_init(&r, "armral_cmplx_vecmul_f32", "numeric");
    for (int it = 0; it < 100; it++) {
        int n = 1 + (int)(h_rnd() % 500);
        fillf(fa, n); fillf(fb, n);
        armral_cmplx_vecmul_f32(n, fa, fb, f1);
        ref_armral_cmplx_vecmul_f32(n, fa, fb, f2);
        for (int i = 0; i < n; i++) {
            cd p = cmul((cd){fa[i].re, fa[i].im}, (cd){fb[i].re, fb[i].im});
            dx[2 * i] = p.re; dx[2 * i + 1] = p.im;
        }
        tod_f(f1, d1, n); tod_f(f2, d2, n);
        h_numeric(&r, d1, d2, dx, n, 1e-6);
    }
    h_report(&r);
    h_res_init(&r, "armral_cmplx_vecmul_f32_2", "numeric");
    for (int it = 0; it < 100; it++) {
        int n = 1 + (int)(h_rnd() % 500);
        static float xr[NMAX], xi[NMAX], yr[NMAX], yi[NMAX], o1r[NMAX], o1i[NMAX], o2r[NMAX], o2i[NMAX];
        for (int i = 0; i < n; i++) { xr[i] = h_gauss(); xi[i] = h_gauss(); yr[i] = h_gauss(); yi[i] = h_gauss(); }
        armral_cmplx_vecmul_f32_2(n, xr, xi, yr, yi, o1r, o1i);
        ref_armral_cmplx_vecmul_f32_2(n, xr, xi, yr, yi, o2r, o2i);
        for (int i = 0; i < n; i++) {
            dx[2 * i] = (double)xr[i] * yr[i] - (double)xi[i] * yi[i];
            dx[2 * i + 1] = (double)xr[i] * yi[i] + (double)xi[i] * yr[i];
            d1[2 * i] = o1r[i]; d1[2 * i + 1] = o1i[i]; d2[2 * i] = o2r[i]; d2[2 * i + 1] = o2i[i];
        }
        h_numeric(&r, d1, d2, dx, n, 1e-6);
    }
    h_report(&r);
    h_res_init(&r, "armral_cmplx_vecdot_f32", "numeric");
    struct h_res r2, r3, r4, r5, r6;
    h_res_init(&r2, "armral_cmplx_vecdot_f32_2", "numeric");
    h_res_init(&r3, "armral_cmplx_vecmul_f16", "numeric");
    h_res_init(&r4, "armral_cmplx_vecmul_f16_2", "numeric");
    h_res_init(&r5, "armral_cmplx_vecdot_f16", "numeric");
    h_res_init(&r6, "armral_cmplx_vecdot_f16_2", "numeric");
    for (int it = 0; it < 100; it++) {
        int n = 1 + (int)(h_rnd() % 1000);
        fillf(fa, n); fillf(fb, n);
        armral_cmplx_f32_t x, y;
        armral_cmplx_vecdot_f32(n, fa, fb, &x);
        ref_armral_cmplx_vecdot_f32(n, fa, fb, &y);
        cd s = {0, 0};
        double mag = 0;
        for (int i = 0; i < n; i++) {
            cd p = cmul((cd){fa[i].re, fa[i].im}, (cd){fb[i].re, fb[i].im});
            s.re += p.re; s.im += p.im;
            mag += hypot(p.re, p.im);
        }
        /* error floor scaled by the condition number sum |a b| / |sum a b| */
        double fl = 1e-6 * mag / (hypot(s.re, s.im) + 1e-30);
        double e[2] = {s.re, s.im}, o[2] = {x.re, x.im}, q[2] = {y.re, y.im};
        h_numeric(&r, o, q, e, 1, fl);
        static float xr[NMAX], xi[NMAX], yr[NMAX], yi[NMAX];
        for (int i = 0; i < n; i++) { xr[i] = fa[i].re; xi[i] = fa[i].im; yr[i] = fb[i].re; yi[i] = fb[i].im; }
        float a0, a1, b0, b1;
        armral_cmplx_vecdot_f32_2(n, xr, xi, yr, yi, &a0, &a1);
        ref_armral_cmplx_vecdot_f32_2(n, xr, xi, yr, yi, &b0, &b1);
        double o2[2] = {a0, a1}, q2[2] = {b0, b1};
        h_numeric(&r2, o2, q2, e, 1, fl);
        /* f16 */
        int m = n < 300 ? n : 300;
        fillh(ha, m); fillh(hb, m);
        armral_cmplx_vecmul_f16(m, ha, hb, h1);
        ref_armral_cmplx_vecmul_f16(m, ha, hb, h2);
        cd hs = {0, 0};
        for (int i = 0; i < m; i++) {
            cd p = cmul((cd){(double)ha[i].re, (double)ha[i].im}, (cd){(double)hb[i].re, (double)hb[i].im});
            dx[2 * i] = p.re; dx[2 * i + 1] = p.im;
            hs.re += p.re; hs.im += p.im;
        }
        tod_h(h1, d1, m); tod_h(h2, d2, m);
        h_numeric(&r3, d1, d2, dx, m, 1e-3);
        static armral_half pr[NMAX], pi[NMAX], qr[NMAX], qi[NMAX], o1r[NMAX], o1i[NMAX], o2r[NMAX], o2i[NMAX];
        for (int i = 0; i < m; i++) { pr[i] = ha[i].re; pi[i] = ha[i].im; qr[i] = hb[i].re; qi[i] = hb[i].im; }
        armral_cmplx_vecmul_f16_2(m, pr, pi, qr, qi, o1r, o1i);
        ref_armral_cmplx_vecmul_f16_2(m, pr, pi, qr, qi, o2r, o2i);
        for (int i = 0; i < m; i++) {
            d1[2 * i] = (double)o1r[i]; d1[2 * i + 1] = (double)o1i[i];
            d2[2 * i] = (double)o2r[i]; d2[2 * i + 1] = (double)o2i[i];
        }
        h_numeric(&r4, d1, d2, dx, m, 1e-3);
        armral_cmplx_f16_t hx, hy;
        armral_cmplx_vecdot_f16(m, ha, hb, &hx);
        ref_armral_cmplx_vecdot_f16(m, ha, hb, &hy);
        double he[2] = {hs.re, hs.im}, ho[2] = {(double)hx.re, (double)hx.im}, hq[2] = {(double)hy.re, (double)hy.im};
        h_numeric(&r5, ho, hq, he, 1, 1e-3);
        armral_cmplx_vecdot_f16_2(m, pr, pi, qr, qi, &hx.re, &hx.im);
        ref_armral_cmplx_vecdot_f16_2(m, pr, pi, qr, qi, &hy.re, &hy.im);
        double ho2[2] = {(double)hx.re, (double)hx.im}, hq2[2] = {(double)hy.re, (double)hy.im};
        h_numeric(&r6, ho2, hq2, he, 1, 1e-3);
    }
    h_report(&r); h_report(&r2); h_report(&r3); h_report(&r4); h_report(&r5); h_report(&r6);

    /* ---- matrix-vector ---- */
    struct h_res mv16, mv32, mvf, mvh, mb16, mb16p, mb32, mb32p, mbf, mbfp;
    h_res_init(&mv16, "armral_cmplx_mat_vec_mult_i16", "bit-exact");
    h_res_init(&mv32, "armral_cmplx_mat_vec_mult_i16_32bit", "bit-exact");
    h_res_init(&mvf, "armral_cmplx_mat_vec_mult_f32", "numeric");
    h_res_init(&mvh, "armral_cmplx_mat_vec_mult_f16", "numeric");
    h_res_init(&mb16, "armral_cmplx_mat_vec_mult_batch_i16", "bit-exact");
    h_res_init(&mb16p, "armral_cmplx_mat_vec_mult_batch_i16_pa", "bit-exact");
    h_res_init(&mb32, "armral_cmplx_mat_vec_mult_batch_i16_32bit", "bit-exact");
    h_res_init(&mb32p, "armral_cmplx_mat_vec_mult_batch_i16_32bit_pa", "bit-exact");
    h_res_init(&mbf, "armral_cmplx_mat_vec_mult_batch_f32", "numeric");
    h_res_init(&mbfp, "armral_cmplx_mat_vec_mult_batch_f32_pa", "numeric");
    for (int it = 0; it < 200; it++) {
        int m = 1 + (int)(h_rnd() % 16), n = 1 + (int)(h_rnd() % 16);
        int amp = it % 2 ? 32767 : 2000;
        fill16(ia, m * n, amp); fill16(ib, n, amp);
        armral_cmplx_mat_vec_mult_i16(m, n, ia, ib, i1);
        ref_armral_cmplx_mat_vec_mult_i16(m, n, ia, ib, i2);
        h_same(&mv16, i1, i2, 4 * m);
        armral_cmplx_mat_vec_mult_i16_32bit(m, n, ia, ib, i1);
        ref_armral_cmplx_mat_vec_mult_i16_32bit(m, n, ia, ib, i2);
        h_same(&mv32, i1, i2, 4 * m);
        fillf(fa, m * n); fillf(fb, n);
        armral_cmplx_mat_vec_mult_f32(m, n, fa, fb, f1);
        ref_armral_cmplx_mat_vec_mult_f32(m, n, fa, fb, f2);
        for (int i = 0; i < m; i++) {
            cd s = {0, 0};
            for (int j = 0; j < n; j++) {
                cd p = cmul((cd){fa[i * n + j].re, fa[i * n + j].im}, (cd){fb[j].re, fb[j].im});
                s.re += p.re; s.im += p.im;
            }
            dx[2 * i] = s.re; dx[2 * i + 1] = s.im;
        }
        tod_f(f1, d1, m); tod_f(f2, d2, m);
        h_numeric(&mvf, d1, d2, dx, m, 1e-6);
        fillh(ha, m * n); fillh(hb, n);
        armral_cmplx_mat_vec_mult_f16(m, n, ha, hb, h1);
        ref_armral_cmplx_mat_vec_mult_f16(m, n, ha, hb, h2);
        for (int i = 0; i < m; i++) {
            cd s = {0, 0};
            for (int j = 0; j < n; j++) {
                cd p = cmul((cd){(double)ha[i * n + j].re, (double)ha[i * n + j].im},
                            (cd){(double)hb[j].re, (double)hb[j].im});
                s.re += p.re; s.im += p.im;
            }
            dx[2 * i] = s.re; dx[2 * i + 1] = s.im;
        }
        tod_h(h1, d1, m); tod_h(h2, d2, m);
        h_numeric(&mvh, d1, d2, dx, m, 2e-3);
        /* batches */
        int m2 = 1 + (int)(h_rnd() % 4), n2 = 1 + (int)(h_rnd() % 4);
        static const int nmv[][2] = {{12, 1}, {24, 1}, {3, 4}, {6, 4}, {3, 8}, {12, 4}, {1, 12}};
        int nm = nmv[it % 7][0], nv = nmv[it % 7][1], nq = nm * nv;
        fill16(ia, nm * m2 * n2, amp); fill16(ib, nq * n2, amp);
        memset(i1, 0, 4 * nq * m2); memset(i2, 0, 4 * nq * m2);
        armral_status s1 = armral_cmplx_mat_vec_mult_batch_i16(nm, nv, m2, n2, ia, ib, i1);
        armral_status s2 = ref_armral_cmplx_mat_vec_mult_batch_i16(nm, nv, m2, n2, ia, ib, i2);
        if (h_status(&mb16, s1, s2)) h_same(&mb16, i1, i2, 4 * nq * m2); else mb16.cases++;
        s1 = armral_cmplx_mat_vec_mult_batch_i16_32bit(nm, nv, m2, n2, ia, ib, i1);
        s2 = ref_armral_cmplx_mat_vec_mult_batch_i16_32bit(nm, nv, m2, n2, ia, ib, i2);
        if (h_status(&mb32, s1, s2)) { if (!h_same(&mb32, i1, i2, 4 * nq * m2) && getenv("H_DEBUG")) { int q = 0; while (!memcmp(i1 + q, i2 + q, 4)) q++; printf("  mb32 nm=%d nv=%d m=%d n=%d amp=%d at %d: %d,%d vs %d,%d\n", nm, nv, m2, n2, amp, q, i1[q].re, i1[q].im, i2[q].re, i2[q].im); } } else mb32.cases++;
        const armral_cmplx_int16_t *pa[16], *px[4];
        armral_cmplx_int16_t *py1[4], *py2[4];
        for (int e = 0; e < m2 * n2; e++) pa[e] = ia + e * nm;
        for (int j = 0; j < n2; j++) px[j] = ib + j * nq;
        for (int j = 0; j < m2; j++) { py1[j] = i1 + j * nq; py2[j] = i2 + j * nq; }
        memset(i1, 0, 4 * nq * m2); memset(i2, 0, 4 * nq * m2);
        s1 = armral_cmplx_mat_vec_mult_batch_i16_pa(nm, nv, m2, n2, pa, px, py1);
        s2 = ref_armral_cmplx_mat_vec_mult_batch_i16_pa(nm, nv, m2, n2, pa, px, py2);
        if (h_status(&mb16p, s1, s2)) h_same(&mb16p, i1, i2, 4 * nq * m2); else mb16p.cases++;
        s1 = armral_cmplx_mat_vec_mult_batch_i16_32bit_pa(nm, nv, m2, n2, pa, px, py1);
        s2 = ref_armral_cmplx_mat_vec_mult_batch_i16_32bit_pa(nm, nv, m2, n2, pa, px, py2);
        if (h_status(&mb32p, s1, s2)) h_same(&mb32p, i1, i2, 4 * nq * m2); else mb32p.cases++;
        fillf(fa, nm * m2 * n2); fillf(fb, nq * n2);
        s1 = armral_cmplx_mat_vec_mult_batch_f32(nm, nv, m2, n2, fa, fb, f1);
        s2 = ref_armral_cmplx_mat_vec_mult_batch_f32(nm, nv, m2, n2, fa, fb, f2);
        for (int q = 0; q < nq; q++)
            for (int i = 0; i < m2; i++) {
                cd s = {0, 0};
                for (int j = 0; j < n2; j++) {
                    armral_cmplx_f32_t a = fa[(i * n2 + j) * nm + q / nv], x = fb[j * nq + q];
                    cd p = cmul((cd){a.re, a.im}, (cd){x.re, x.im});
                    s.re += p.re; s.im += p.im;
                }
                dx[2 * (i * nq + q)] = s.re; dx[2 * (i * nq + q) + 1] = s.im;
            }
        tod_f(f1, d1, nq * m2); tod_f(f2, d2, nq * m2);
        if (h_status(&mbf, s1, s2)) h_numeric(&mbf, d1, d2, dx, nq * m2, 1e-6); else mbf.cases++;
        const armral_cmplx_f32_t *qa[16], *qx[4];
        armral_cmplx_f32_t *qy1[4], *qy2[4];
        for (int e = 0; e < m2 * n2; e++) qa[e] = fa + e * nm;
        for (int j = 0; j < n2; j++) qx[j] = fb + j * nq;
        for (int j = 0; j < m2; j++) { qy1[j] = f1 + j * nq; qy2[j] = f2 + j * nq; }
        s1 = armral_cmplx_mat_vec_mult_batch_f32_pa(nm, nv, m2, n2, qa, qx, qy1);
        s2 = ref_armral_cmplx_mat_vec_mult_batch_f32_pa(nm, nv, m2, n2, qa, qx, qy2);
        tod_f(f1, d1, nq * m2); tod_f(f2, d2, nq * m2);
        if (h_status(&mbfp, s1, s2)) h_numeric(&mbfp, d1, d2, dx, nq * m2, 1e-6); else mbfp.cases++;
    }
    h_report(&mv16); h_report(&mv32); h_report(&mvf); h_report(&mvh); h_report(&mb16);
    h_report(&mb16p); h_report(&mb32); h_report(&mb32p); h_report(&mbf); h_report(&mbfp);

    /* ---- matrix-matrix ---- */
    struct h_res g16, g16n, g32, gf, gaah, gahb;
    h_res_init(&g16, "armral_cmplx_matmul_i16", "bit-exact");
    h_res_init(&g16n, "armral_cmplx_matmul_i16_noalloc", "bit-exact");
    h_res_init(&g32, "armral_cmplx_matmul_i16_32bit", "bit-exact");
    h_res_init(&gf, "armral_cmplx_matmul_f32", "numeric");
    h_res_init(&gaah, "armral_cmplx_matmul_aah_f32", "numeric");
    h_res_init(&gahb, "armral_cmplx_matmul_ahb_f32", "numeric");
    static uint8_t buf[1 << 20];
    for (int it = 0; it < 200; it++) {
        int m = 1 + (int)(h_rnd() % 20), n = 1 + (int)(h_rnd() % 20), k = 1 + (int)(h_rnd() % 20);
        int amp = it % 2 ? 32767 : 3000;
        fill16(ia, m * k, amp); fill16(ib, k * n, amp);
        armral_cmplx_matmul_i16(m, n, k, ia, ib, i1);
        ref_armral_cmplx_matmul_i16(m, n, k, ia, ib, i2);
        h_same(&g16, i1, i2, 4 * m * n);
        armral_cmplx_matmul_i16_noalloc(m, n, k, ia, ib, i1, buf);
        h_same(&g16n, i1, i2, 4 * m * n);
        armral_cmplx_matmul_i16_32bit(m, n, k, ia, ib, i1);
        ref_armral_cmplx_matmul_i16_32bit(m, n, k, ia, ib, i2);
        h_same(&g32, i1, i2, 4 * m * n);
        fillf(fa, m * k); fillf(fb, k * n);
        armral_cmplx_matmul_f32(m, n, k, fa, fb, f1);
        ref_armral_cmplx_matmul_f32(m, n, k, fa, fb, f2);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                cd s = {0, 0};
                for (int t = 0; t < k; t++) {
                    cd p = cmul((cd){fa[i * k + t].re, fa[i * k + t].im}, (cd){fb[t * n + j].re, fb[t * n + j].im});
                    s.re += p.re; s.im += p.im;
                }
                dx[2 * (i * n + j)] = s.re; dx[2 * (i * n + j) + 1] = s.im;
            }
        tod_f(f1, d1, m * n); tod_f(f2, d2, m * n);
        h_numeric(&gf, d1, d2, dx, m * n, 1e-6);
        /* A^H B: A k x m */
        armral_cmplx_matmul_ahb_f32(m, n, k, fa, fb, f1);
        ref_armral_cmplx_matmul_ahb_f32(m, n, k, fa, fb, f2);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                cd s = {0, 0};
                for (int t = 0; t < k; t++) {
                    cd p = cmul((cd){fa[t * m + i].re, -fa[t * m + i].im}, (cd){fb[t * n + j].re, fb[t * n + j].im});
                    s.re += p.re; s.im += p.im;
                }
                dx[2 * (i * n + j)] = s.re; dx[2 * (i * n + j) + 1] = s.im;
            }
        tod_f(f1, d1, m * n); tod_f(f2, d2, m * n);
        h_numeric(&gahb, d1, d2, dx, m * n, 1e-6);
        /* A A^H: A m x n */
        armral_cmplx_matmul_aah_f32(m, n, fa, f1);
        ref_armral_cmplx_matmul_aah_f32(m, n, fa, f2);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) {
                cd s = {0, 0};
                for (int t = 0; t < n; t++) {
                    cd p = cmul((cd){fa[i * n + t].re, fa[i * n + t].im}, (cd){fa[j * n + t].re, -fa[j * n + t].im});
                    s.re += p.re; s.im += p.im;
                }
                dx[2 * (i * m + j)] = s.re; dx[2 * (i * m + j) + 1] = s.im;
            }
        tod_f(f1, d1, m * m); tod_f(f2, d2, m * m);
        h_numeric(&gaah, d1, d2, dx, m * m, 1e-6);
    }
    h_report(&g16); h_report(&g16n); h_report(&g32); h_report(&gf); h_report(&gahb); h_report(&gaah);

    /* ---- fixed 2x2 / 4x4 (column-major) ---- */
    const char *fx[6] = {"armral_cmplx_mat_mult_2x2_f32", "armral_cmplx_mat_mult_4x4_f32",
                         "armral_cmplx_mat_mult_2x2_f32_iq", "armral_cmplx_mat_mult_4x4_f32_iq",
                         "armral_cmplx_mat_mult_2x2_f16", "armral_cmplx_mat_mult_4x4_f16"};
    for (int f = 0; f < 6; f++) {
        h_res_init(&r, fx[f], "numeric");
        int N = f % 2 ? 4 : 2;
        for (int it = 0; it < 100; it++) {
            if (f < 4) fillf(fa, N * N), fillf(fb, N * N);
            else fillh(ha, N * N), fillh(hb, N * N);
            if (f >= 4) for (int i = 0; i < N * N; i++) {
                fa[i].re = (float)ha[i].re; fa[i].im = (float)ha[i].im;
                fb[i].re = (float)hb[i].re; fb[i].im = (float)hb[i].im;
            }
            for (int rr = 0; rr < N; rr++)
                for (int c = 0; c < N; c++) {
                    cd s = {0, 0};
                    for (int t = 0; t < N; t++) {
                        cd p = cmul((cd){fa[rr + t * N].re, fa[rr + t * N].im}, (cd){fb[t + c * N].re, fb[t + c * N].im});
                        s.re += p.re; s.im += p.im;
                    }
                    dx[2 * (rr + c * N)] = s.re; dx[2 * (rr + c * N) + 1] = s.im;
                }
            if (f == 0) { armral_cmplx_mat_mult_2x2_f32(fa, fb, f1); ref_armral_cmplx_mat_mult_2x2_f32(fa, fb, f2); }
            if (f == 1) { armral_cmplx_mat_mult_4x4_f32(fa, fb, f1); ref_armral_cmplx_mat_mult_4x4_f32(fa, fb, f2); }
            if (f == 2 || f == 3) {
                float xr[16], xi[16], yr[16], yi[16], o1r[16], o1i[16], o2r[16], o2i[16];
                for (int i = 0; i < N * N; i++) { xr[i] = fa[i].re; xi[i] = fa[i].im; yr[i] = fb[i].re; yi[i] = fb[i].im; }
                if (f == 2) {
                    armral_cmplx_mat_mult_2x2_f32_iq(xr, xi, yr, yi, o1r, o1i);
                    ref_armral_cmplx_mat_mult_2x2_f32_iq(xr, xi, yr, yi, o2r, o2i);
                } else {
                    armral_cmplx_mat_mult_4x4_f32_iq(xr, xi, yr, yi, o1r, o1i);
                    ref_armral_cmplx_mat_mult_4x4_f32_iq(xr, xi, yr, yi, o2r, o2i);
                }
                for (int i = 0; i < N * N; i++) {
                    f1[i].re = o1r[i]; f1[i].im = o1i[i]; f2[i].re = o2r[i]; f2[i].im = o2i[i];
                }
            }
            if (f >= 4) {
                if (f == 4) { armral_cmplx_mat_mult_2x2_f16(ha, hb, h1); ref_armral_cmplx_mat_mult_2x2_f16(ha, hb, h2); }
                else { armral_cmplx_mat_mult_4x4_f16(ha, hb, h1); ref_armral_cmplx_mat_mult_4x4_f16(ha, hb, h2); }
                tod_h(h1, d1, N * N); tod_h(h2, d2, N * N);
            } else {
                tod_f(f1, d1, N * N); tod_f(f2, d2, N * N);
            }
            h_numeric(&r, d1, d2, dx, N * N, f >= 4 ? 2e-3 : 1e-6);
        }
        h_report(&r);
    }
}
