/* Complex matrix inversion (general and Hermitian, single and batched)
 * and the regularised pseudo-inverse.
 *
 * Sizes 2, 3, 4: closed forms (adjugate; 4x4 by the Schur complement of
 * its leading 2x2 block). Batches run four matrices per step on 4-lane
 * vectors (GCC vector extensions: NEON on Arm, SSE on x86). Sizes 8, 16:
 * Gauss-Jordan elimination with partial pivoting. Sizes outside ArmRAL's
 * set return ARMRAL_ARGUMENT_ERROR, as ArmRAL does. */
#include <math.h>
#include <stdlib.h>
#include "compat_int.h"

typedef struct { float re, im; } cf;
typedef float v4f __attribute__((vector_size(16)));
typedef struct { v4f re, im; } cv;

/* ---- scalar complex ---- */
static inline cf c_add(cf a, cf b) { return (cf){a.re + b.re, a.im + b.im}; }
static inline cf c_sub(cf a, cf b) { return (cf){a.re - b.re, a.im - b.im}; }
static inline cf c_mul(cf a, cf b) { return (cf){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline cf c_neg(cf a) { return (cf){-a.re, -a.im}; }
static inline cf c_rcp(cf a)
{
    float d = 1.0f / (a.re * a.re + a.im * a.im);
    return (cf){a.re * d, -a.im * d};
}
/* ---- 4-lane complex ---- */
static inline cv v_add(cv a, cv b) { return (cv){a.re + b.re, a.im + b.im}; }
static inline cv v_sub(cv a, cv b) { return (cv){a.re - b.re, a.im - b.im}; }
static inline cv v_mul(cv a, cv b) { return (cv){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline cv v_neg(cv a) { return (cv){-a.re, -a.im}; }
static inline cv v_rcp(cv a)
{
    v4f d = (v4f){1, 1, 1, 1} / (a.re * a.re + a.im * a.im);
    return (cv){a.re * d, -a.im * d};
}

#define T cf
#define add c_add
#define sub c_sub
#define mul c_mul
#define neg c_neg
#define rcp c_rcp
#define INV2 s_inv2
#define INV3 s_inv3
#define INV4 s_inv4
#define MUL2 s_mul2
#include "matinv_kern.inc"
#undef T
#undef add
#undef sub
#undef mul
#undef neg
#undef rcp
#undef INV2
#undef INV3
#undef INV4
#undef MUL2
#define T cv
#define add v_add
#define sub v_sub
#define mul v_mul
#define neg v_neg
#define rcp v_rcp
#define INV2 v_inv2
#define INV3 v_inv3
#define INV4 v_inv4
#define MUL2 v_mul2
#include "matinv_kern.inc"
#undef T
#undef add
#undef sub
#undef mul
#undef neg
#undef rcp

/* Gauss-Jordan with partial pivoting on [A | I], n <= 16. */
static void gj_inverse(uint32_t n, const armral_cmplx_f32_t *a, armral_cmplx_f32_t *o)
{
    cf m[16][32];
    const uint32_t w = 2 * n;
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = 0; j < w; j++)
            m[i][j] = j < n ? (cf){a[i * n + j].re, a[i * n + j].im}
                            : (cf){j - n == i ? 1.0f : 0.0f, 0.0f};
    for (uint32_t c = 0; c < n; c++) {
        uint32_t p = c;
        float best = -1;
        for (uint32_t i = c; i < n; i++) {
            float v = m[i][c].re * m[i][c].re + m[i][c].im * m[i][c].im;
            if (v > best) {
                best = v;
                p = i;
            }
        }
        if (p != c)
            for (uint32_t j = 0; j < w; j++) {
                cf t = m[c][j];
                m[c][j] = m[p][j];
                m[p][j] = t;
            }
        cf r = c_rcp(m[c][c]);
        for (uint32_t j = c; j < w; j++)
            m[c][j] = c_mul(m[c][j], r);
        for (uint32_t i = 0; i < n; i++) {
            if (i == c)
                continue;
            cf f = m[i][c];
            uint32_t j = c;
#if AC_NEON
            for (; j + 4 <= w; j += 4) {
                float32x4x2_t x = vld2q_f32(&m[i][j].re), y = vld2q_f32(&m[c][j].re);
                x.val[0] = vfmaq_n_f32(vfmsq_n_f32(x.val[0], y.val[0], f.re), y.val[1], f.im);
                x.val[1] = vfmsq_n_f32(vfmsq_n_f32(x.val[1], y.val[1], f.re), y.val[0], f.im);
                vst2q_f32(&m[i][j].re, x);
            }
#endif
            for (; j < w; j++)
                m[i][j] = c_sub(m[i][j], c_mul(f, m[c][j]));
        }
    }
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = 0; j < n; j++) {
            o[i * n + j].re = m[i][n + j].re;
            o[i * n + j].im = m[i][n + j].im;
        }
}

static armral_status inverse1(uint32_t size, const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst)
{
    cf a[16], o[16];
    switch (size) {
    case 2: case 3: case 4:
        for (uint32_t i = 0; i < size * size; i++)
            a[i] = (cf){src[i].re, src[i].im};
        if (size == 2) s_inv2(a, o);
        else if (size == 3) s_inv3(a, o);
        else s_inv4(a, o);
        for (uint32_t i = 0; i < size * size; i++) {
            dst[i].re = o[i].re;
            dst[i].im = o[i].im;
        }
        return ARMRAL_SUCCESS;
    case 8: case 16:
        gj_inverse(size, src, dst);
        return ARMRAL_SUCCESS;
    }
    return ARMRAL_ARGUMENT_ERROR;
}

armral_status armral_cmplx_mat_inverse_f32(uint32_t size, const armral_cmplx_f32_t *p_src,
                                           armral_cmplx_f32_t *p_dst)
{
    return inverse1(size, p_src, p_dst);
}

/* Hermitian input: same elimination, result made exactly Hermitian. */
static void herm_fix(uint32_t n, armral_cmplx_f32_t *o)
{
    for (uint32_t i = 0; i < n; i++) {
        o[i * n + i].im = 0;
        for (uint32_t j = i + 1; j < n; j++) {
            armral_cmplx_f32_t *u = &o[i * n + j], *l = &o[j * n + i];
            float re = 0.5f * (u->re + l->re), im = 0.5f * (u->im - l->im);
            u->re = re; u->im = im;
            l->re = re; l->im = -im;
        }
    }
}

armral_status armral_cmplx_hermitian_mat_inverse_f32(uint32_t size, const armral_cmplx_f32_t *p_src,
                                                     armral_cmplx_f32_t *p_dst)
{
    armral_status s = inverse1(size, p_src, p_dst);
    if (s == ARMRAL_SUCCESS)
        herm_fix(size, p_dst);
    return s;
}

armral_status armral_cmplx_hermitian_mat_inverse_f16(uint32_t size, const armral_cmplx_f16_t *p_src,
                                                     armral_cmplx_f16_t *p_dst)
{
    if (size < 2 || size > 4)
        return ARMRAL_ARGUMENT_ERROR;
    armral_cmplx_f32_t a[16], o[16];
    for (uint32_t i = 0; i < size * size; i++) {
        a[i].re = ac_h2f(p_src[i].re);
        a[i].im = ac_h2f(p_src[i].im);
    }
    armral_cmplx_hermitian_mat_inverse_f32(size, a, o);
    for (uint32_t i = 0; i < size * size; i++) {
        p_dst[i].re = ac_f2h(o[i].re);
        p_dst[i].im = ac_f2h(o[i].im);
    }
    return ARMRAL_SUCCESS;
}

/* ---- batches: element e of matrix b at src[e * nm + b], or ps[e][b] ---- */
static armral_status batch(uint32_t nm, uint32_t size, const armral_cmplx_f32_t *src,
                           armral_cmplx_f32_t *dst, const armral_cmplx_f32_t **ps,
                           armral_cmplx_f32_t **pd, int herm)
{
    if (size < 2 || size > 4)
        return ARMRAL_ARGUMENT_ERROR;
    const uint32_t ne = size * size;
#define SRC(e, b) (ps ? ps[e][b] : src[(size_t)(e) * nm + (b)])
#define DST(e, b) (*(pd ? &pd[e][b] : &dst[(size_t)(e) * nm + (b)]))
    uint32_t b = 0;
    for (; b + 4 <= nm; b += 4) {
        cv a[16], o[16];
        for (uint32_t e = 0; e < ne; e++)
            for (int l = 0; l < 4; l++) {
                a[e].re[l] = SRC(e, b + l).re;
                a[e].im[l] = SRC(e, b + l).im;
            }
        if (size == 2) v_inv2(a, o);
        else if (size == 3) v_inv3(a, o);
        else v_inv4(a, o);
        for (uint32_t e = 0; e < ne; e++)
            for (int l = 0; l < 4; l++) {
                DST(e, b + l).re = o[e].re[l];
                DST(e, b + l).im = o[e].im[l];
            }
    }
    for (; b < nm; b++) {
        armral_cmplx_f32_t a[16], o[16];
        for (uint32_t e = 0; e < ne; e++)
            a[e] = SRC(e, b);
        inverse1(size, a, o);
        for (uint32_t e = 0; e < ne; e++)
            DST(e, b) = o[e];
    }
    if (herm)
        for (b = 0; b < nm; b++)
            for (uint32_t i = 0; i < size; i++) {
                DST(i * size + i, b).im = 0;
                for (uint32_t j = i + 1; j < size; j++) {
                    armral_cmplx_f32_t *u = &DST(i * size + j, b), *l = &DST(j * size + i, b);
                    float re = 0.5f * (u->re + l->re), im = 0.5f * (u->im - l->im);
                    u->re = re; u->im = im;
                    l->re = re; l->im = -im;
                }
            }
#undef SRC
#undef DST
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_hermitian_mat_inverse_batch_f32(uint32_t num_mats, uint32_t size,
                                                           const armral_cmplx_f32_t *p_src,
                                                           armral_cmplx_f32_t *p_dst)
{
    return batch(num_mats, size, p_src, p_dst, NULL, NULL, 1);
}

armral_status armral_cmplx_mat_inverse_batch_f32(uint32_t num_mats, uint32_t size,
                                                 const armral_cmplx_f32_t *p_src,
                                                 armral_cmplx_f32_t *p_dst)
{
    return batch(num_mats, size, p_src, p_dst, NULL, NULL, 0);
}

armral_status armral_cmplx_hermitian_mat_inverse_batch_f32_pa(uint32_t num_mats, uint32_t size,
                                                              const armral_cmplx_f32_t **p_srcs,
                                                              armral_cmplx_f32_t **p_dsts)
{
    return batch(num_mats, size, NULL, NULL, p_srcs, p_dsts, 1);
}

armral_status armral_cmplx_mat_inverse_batch_f32_pa(uint32_t num_mats, uint32_t size,
                                                    const armral_cmplx_f32_t **p_srcs,
                                                    armral_cmplx_f32_t **p_dsts)
{
    return batch(num_mats, size, NULL, NULL, p_srcs, p_dsts, 0);
}

/* ---- pseudo-inverse ---- */
static int pinv_size(uint32_t s) { return s == 1 || s == 2 || s == 3 || s == 4 || s == 8 || s == 16; }

static armral_status pinv(uint16_t m, uint16_t n, float lambda, const armral_cmplx_f32_t *A,
                          armral_cmplx_f32_t *C, armral_cmplx_f32_t *G)
{
    /* G: s x s workspace, s = min(m, n) (ArmRAL's documented buffer size) */
    const uint32_t s = m <= n ? m : n;
    if (!pinv_size(s) || !A || !C)
        return ARMRAL_ARGUMENT_ERROR;
    if (m <= n)
        armral_cmplx_matmul_aah_f32(m, n, A, G);           /* A A^H */
    else
        armral_cmplx_matmul_ahb_f32(n, n, m, A, A, G);     /* A^H A */
    for (uint32_t i = 0; i < s; i++)
        G[i * s + i].re += lambda;
    if (s == 1) {
        float d = 1.0f / (G[0].re * G[0].re + G[0].im * G[0].im);
        G[0].re *= d;
        G[0].im *= -d;
    } else {
        armral_cmplx_hermitian_mat_inverse_f32(s, G, G);  /* in place */
    }
    if (m <= n) {
        armral_cmplx_matmul_ahb_f32(n, m, m, A, G, C);     /* A^H G^-1, n x m */
        return ARMRAL_SUCCESS;
    }
    /* C (n x m) = G^-1 A^H: C[i][j] = sum_t G[i][t] conj(A[j][t]) */
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = 0; j < m; j++) {
            const armral_cmplx_f32_t *g = G + i * n, *a = A + (size_t)j * n;
            float sr = 0, si = 0;
            for (uint32_t t = 0; t < n; t++) {
                sr += g[t].re * a[t].re + g[t].im * a[t].im;
                si += g[t].im * a[t].re - g[t].re * a[t].im;
            }
            C[(size_t)i * m + j].re = sr;
            C[(size_t)i * m + j].im = si;
        }
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_pseudo_inverse_direct_f32(uint16_t m, uint16_t n, float32_t lambda,
                                                     const armral_cmplx_f32_t *p_src,
                                                     armral_cmplx_f32_t *p_dst)
{
    uint32_t s = m <= n ? m : n;
    armral_cmplx_f32_t *w = ac_scratch(0, sizeof(armral_cmplx_f32_t) * s * s);
    if (!w)
        return ARMRAL_FAIL;
    return pinv(m, n, lambda, p_src, p_dst, w);
}

armral_status armral_cmplx_pseudo_inverse_direct_f32_noalloc(uint16_t m, uint16_t n,
                                                             float32_t lambda,
                                                             const armral_cmplx_f32_t *p_src,
                                                             armral_cmplx_f32_t *p_dst, void *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    return pinv(m, n, lambda, p_src, p_dst, buffer);
}
