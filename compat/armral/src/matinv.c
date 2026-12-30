/* Complex matrix inversion (general and Hermitian, single and batched)
 * and the regularised pseudo-inverse.
 *
 * Sizes 2, 3, 4: closed forms (adjugate; 4x4 by the Schur complement of
 * its leading 2x2 block). Batches run four matrices per step on 4-lane
 * vectors (GCC vector extensions: NEON on Arm, SSE on x86). Sizes 8, 16:
 * Schur complements of the leading half, recursively down to 4x4, with
 * the NEON GEMM for the block products (no pivoting, as ArmRAL). Sizes outside ArmRAL's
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
static inline cf c_mac(cf a, cf x, cf y) { return (cf){a.re + x.re * y.re - x.im * y.im, a.im + x.re * y.im + x.im * y.re}; }
static inline cf c_msub(cf a, cf x, cf y) { return (cf){a.re - x.re * y.re + x.im * y.im, a.im - x.re * y.im - x.im * y.re}; }
static inline cf c_nmul(cf x, cf y) { return (cf){x.im * y.im - x.re * y.re, -(x.re * y.im) - x.im * y.re}; }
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
static inline cv v_mac(cv a, cv x, cv y) { return (cv){a.re + x.re * y.re - x.im * y.im, a.im + x.re * y.im + x.im * y.re}; }
static inline cv v_msub(cv a, cv x, cv y) { return (cv){a.re - x.re * y.re + x.im * y.im, a.im - x.re * y.im - x.im * y.re}; }
static inline cv v_nmul(cv x, cv y) { return (cv){x.im * y.im - x.re * y.re, -(x.re * y.im) - x.im * y.re}; }
static inline cv v_rcp(cv a)
{
    v4f m = a.re * a.re + a.im * a.im;
#if AC_NEON
    /* reciprocal estimate and two Newton steps (no vector divide) */
    float32x4_t x = (float32x4_t)m, r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    v4f d = (v4f)r;
#else
    v4f d = (v4f){1, 1, 1, 1} / m;
#endif
    return (cv){a.re * d, -a.im * d};
}

#define T cf
#define add c_add
#define sub c_sub
#define mul c_mul
#define neg c_neg
#define rcp c_rcp
#define mac c_mac
#define msub c_msub
#define nmul c_nmul
#define NMUL2 s_nmul2
#define MSUB2 s_msub2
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
#undef mac
#undef msub
#undef nmul
#undef NMUL2
#undef MSUB2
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
#define mac v_mac
#define msub v_msub
#define nmul v_nmul
#define NMUL2 v_nmul2
#define MSUB2 v_msub2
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
#undef mac
#undef msub
#undef nmul
#undef NMUL2
#undef MSUB2

static armral_status inverse1(uint32_t size, const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst);

/* n = 8 or 16: Schur complement of the leading block, recursively down to
 * the 4x4 closed form, with the NEON GEMM for the block products.
 * a and o have row stride n; o may not alias a. */
static void schur_inverse(uint32_t n, const armral_cmplx_f32_t *a, armral_cmplx_f32_t *o)
{
    const uint32_t h = n / 2;
    armral_cmplx_f32_t P[64], Q[64], R[64], S[64], Pi[64], X[64], Y[64], T[64], Si[64];
    for (uint32_t i = 0; i < h; i++) {
        memcpy(P + i * h, a + i * n, sizeof(armral_cmplx_f32_t) * h);
        memcpy(Q + i * h, a + i * n + h, sizeof(armral_cmplx_f32_t) * h);
        memcpy(R + i * h, a + (i + h) * n, sizeof(armral_cmplx_f32_t) * h);
        memcpy(S + i * h, a + (i + h) * n + h, sizeof(armral_cmplx_f32_t) * h);
    }
    if (h <= 8) {
        inverse1(h, P, Pi);
    } else {
        schur_inverse(h, P, Pi);
    }
    ac_gemm_f32(h, h, h, R, h, 1, 0, Pi, h, X, h);         /* X = R P^-1 */
    ac_gemm_f32(h, h, h, Pi, h, 1, 0, Q, h, Y, h);         /* Y = P^-1 Q */
    ac_gemm_f32(h, h, h, X, h, 1, 0, Q, h, T, h);          /* X Q */
    for (uint32_t i = 0; i < h * h; i++) {
        S[i].re -= T[i].re;
        S[i].im -= T[i].im;
    }
    if (h <= 8) {
        inverse1(h, S, Si);
    } else {
        schur_inverse(h, S, Si);
    }
    ac_gemm_f32(h, h, h, Y, h, 1, 0, Si, h, T, h);         /* Y Si = -C12 */
    ac_gemm_f32(h, h, h, Si, h, 1, 0, X, h, Q, h);         /* Si X = -C21 */
    ac_gemm_f32(h, h, h, T, h, 1, 0, X, h, P, h);          /* Y Si X */
    for (uint32_t i = 0; i < h; i++)
        for (uint32_t j = 0; j < h; j++) {
            armral_cmplx_f32_t c11 = {Pi[i * h + j].re + P[i * h + j].re, Pi[i * h + j].im + P[i * h + j].im};
            o[i * n + j] = c11;
            o[i * n + h + j] = (armral_cmplx_f32_t){-T[i * h + j].re, -T[i * h + j].im};
            o[(i + h) * n + j] = (armral_cmplx_f32_t){-Q[i * h + j].re, -Q[i * h + j].im};
            o[(i + h) * n + h + j] = Si[i * h + j];
        }
}

#if AC_NEON
/* In-place Gauss-Jordan without pivoting (as ArmRAL's closed forms), rows
 * as re / im planes in registers. Step k: p = 1 / a_kk; row k is set to
 * (1 at k) then scaled by p; every other row i loses f_i = a_ik times row
 * k after its lane k is cleared, which leaves -f_i p there. After n steps
 * the matrix holds its inverse. */
static inline void gj_rcp(float32x4_t r, float32x4_t i, float32x4_t *pr, float32x4_t *pi)
{
    /* one scalar divide: shorter than an estimate with two Newton steps on
     * this chain (13 vs 20 cycles on the A55) and exact */
    float rr = vgetq_lane_f32(r, 0), ii = vgetq_lane_f32(i, 0);
    float e = 1.0f / (rr * rr + ii * ii);
    *pr = vdupq_n_f32(rr * e);
    *pi = vdupq_n_f32(-ii * e);
}

#define GJ_ROW_SCALE(R, I, pr, pi)                                                  \
    do {                                                                            \
        float32x4_t nr_ = vfmsq_f32(vmulq_f32(R, pr), I, pi);                       \
        I = vfmaq_f32(vmulq_f32(I, pr), R, pi);                                     \
        R = nr_;                                                                    \
    } while (0)
/* row (R, I) -= f * (KR, KI), f = lane L of (FR, FI) */
#define GJ_ROW_SUB(R, I, KR, KI, FR, FI, L)                                         \
    do {                                                                            \
        R = vfmaq_laneq_f32(vfmsq_laneq_f32(R, KR, FR, L), KI, FI, L);              \
        I = vfmsq_laneq_f32(vfmsq_laneq_f32(I, KI, FR, L), KR, FI, L);              \
    } while (0)

__attribute__((noinline)) static void gj4(const armral_cmplx_f32_t *a, armral_cmplx_f32_t *o)
{
    float32x4_t R[4], I[4];
    for (int r = 0; r < 4; r++) {
        float32x4x2_t v = vld2q_f32((const float *)(a + 4 * r));
        R[r] = v.val[0];
        I[r] = v.val[1];
    }
#define GJ4_STEP(K)                                                                 \
    do {                                                                            \
        float32x4_t pr, pi;                                                         \
        gj_rcp(vdupq_laneq_f32(R[K], K), vdupq_laneq_f32(I[K], K), &pr, &pi);       \
        R[K] = vsetq_lane_f32(1.0f, R[K], K);                                       \
        I[K] = vsetq_lane_f32(0.0f, I[K], K);                                       \
        GJ_ROW_SCALE(R[K], I[K], pr, pi);                                           \
        _Pragma("GCC unroll 8") for (int i = 0; i < 4; i++) {                       \
            if (i == K)                                                             \
                continue;                                                           \
            float32x4_t fr = R[i], fi = I[i];                                       \
            R[i] = vsetq_lane_f32(0.0f, R[i], K);                                   \
            I[i] = vsetq_lane_f32(0.0f, I[i], K);                                   \
            GJ_ROW_SUB(R[i], I[i], R[K], I[K], fr, fi, K);                          \
        }                                                                           \
    } while (0)
    GJ4_STEP(0);
    GJ4_STEP(1);
    GJ4_STEP(2);
    GJ4_STEP(3);
#undef GJ4_STEP
    for (int r = 0; r < 4; r++)
        vst2q_f32((float *)(o + 4 * r), (float32x4x2_t){{R[r], I[r]}});
}

/* 8x8: rows of two vectors per plane */
__attribute__((noinline)) static void gj8(const armral_cmplx_f32_t *a, armral_cmplx_f32_t *o)
{
    float32x4_t R[8][2], I[8][2];
    _Pragma("GCC unroll 8") for (int r = 0; r < 8; r++)
        _Pragma("GCC unroll 2") for (int h = 0; h < 2; h++) {
            float32x4x2_t v = vld2q_f32((const float *)(a + 8 * r + 4 * h));
            R[r][h] = v.val[0];
            I[r][h] = v.val[1];
        }
#define GJ8_STEP(K)                                                                 \
    do {                                                                            \
        enum { H = (K) / 4, L = (K) % 4 };                                          \
        float32x4_t pr, pi;                                                         \
        gj_rcp(vdupq_laneq_f32(R[K][H], L), vdupq_laneq_f32(I[K][H], L), &pr, &pi); \
        R[K][H] = vsetq_lane_f32(1.0f, R[K][H], L);                                 \
        I[K][H] = vsetq_lane_f32(0.0f, I[K][H], L);                                 \
        GJ_ROW_SCALE(R[K][0], I[K][0], pr, pi);                                     \
        GJ_ROW_SCALE(R[K][1], I[K][1], pr, pi);                                     \
        _Pragma("GCC unroll 8") for (int i = 0; i < 8; i++) {                       \
            if (i == K)                                                             \
                continue;                                                           \
            float32x4_t fr = R[i][H], fi = I[i][H];                                 \
            R[i][H] = vsetq_lane_f32(0.0f, R[i][H], L);                             \
            I[i][H] = vsetq_lane_f32(0.0f, I[i][H], L);                             \
            GJ_ROW_SUB(R[i][0], I[i][0], R[K][0], I[K][0], fr, fi, L);              \
            GJ_ROW_SUB(R[i][1], I[i][1], R[K][1], I[K][1], fr, fi, L);              \
        }                                                                           \
    } while (0)
    GJ8_STEP(0);
    GJ8_STEP(1);
    GJ8_STEP(2);
    GJ8_STEP(3);
    GJ8_STEP(4);
    GJ8_STEP(5);
    GJ8_STEP(6);
    GJ8_STEP(7);
#undef GJ8_STEP
    _Pragma("GCC unroll 8") for (int r = 0; r < 8; r++)
        _Pragma("GCC unroll 2") for (int h = 0; h < 2; h++)
            vst2q_f32((float *)(o + 8 * r + 4 * h), (float32x4x2_t){{R[r][h], I[r][h]}});
}
#endif

/* 2x2, 3x3 (and 4x4 without NEON) by the scalar closed forms */
__attribute__((noinline)) static void small_inverse(uint32_t size, const armral_cmplx_f32_t *src,
                                                    armral_cmplx_f32_t *dst)
{
    cf a[16], o[16];
    for (uint32_t i = 0; i < size * size; i++)
        a[i] = (cf){src[i].re, src[i].im};
    if (size == 2) s_inv2(a, o);
    else if (size == 3) s_inv3(a, o);
    else s_inv4(a, o);
    for (uint32_t i = 0; i < size * size; i++) {
        dst[i].re = o[i].re;
        dst[i].im = o[i].im;
    }
}

__attribute__((noinline)) static void inverse16(const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst,
                                                uint32_t size)
{
    if (src == dst) {
        armral_cmplx_f32_t t[256];
        memcpy(t, src, sizeof(armral_cmplx_f32_t) * size * size);
        schur_inverse(size, t, dst);
    } else {
        schur_inverse(size, src, dst);
    }
}

static armral_status inverse1(uint32_t size, const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst)
{
    switch (size) {
#if AC_NEON
    case 4:
        gj4(src, dst);                   /* in place is fine: loads come first */
        return ARMRAL_SUCCESS;
    case 8:
        gj8(src, dst);
        return ARMRAL_SUCCESS;
#else
    case 4:
#endif
    case 2: case 3:
        small_inverse(size, src, dst);
        return ARMRAL_SUCCESS;
#if !AC_NEON
    case 8:
#endif
    case 16:
        inverse16(src, dst, size);
        return ARMRAL_SUCCESS;
    }
    return ARMRAL_ARGUMENT_ERROR;
}

armral_status armral_cmplx_mat_inverse_f32(uint32_t size, const armral_cmplx_f32_t *p_src,
                                           armral_cmplx_f32_t *p_dst)
{
    return inverse1(size, p_src, p_dst);
}

armral_status armral_cmplx_hermitian_mat_inverse_f32(uint32_t size, const armral_cmplx_f32_t *p_src,
                                                     armral_cmplx_f32_t *p_dst)
{
    /* same elimination; the result is Hermitian to rounding */
    AC_TP_USE(size == 4 && p_src && p_dst, cpudsp_armral_cmplx_hermitian_mat_inverse_f32(size, p_src, p_dst));
    return inverse1(size, p_src, p_dst);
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
#if AC_NEON && defined(__aarch64__)
/* four 4x4 inverses, one per lane (src/matinv_a55.S, generated) */
void ac_inv4x4_x4_a55(const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst, long stride);
void ac_inv4x4h_x4_a55(const armral_cmplx_f32_t *src, armral_cmplx_f32_t *dst, long stride);
#endif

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
#if AC_NEON && defined(__aarch64__)
    if (size == 4 && !ps && !pd) {
        void (*k)(const armral_cmplx_f32_t *, armral_cmplx_f32_t *, long) =
            herm ? ac_inv4x4h_x4_a55 : ac_inv4x4_x4_a55;
        for (; b + 4 <= nm; b += 4)
            k(src + b, dst + b, (long)nm * 8);
    }
#endif
    for (; b + 4 <= nm; b += 4) {
        cv a[16], o[16];
#if AC_NEON
        if (!ps)
            for (uint32_t e = 0; e < ne; e++) {
                float32x4x2_t v = vld2q_f32((const float *)(src + (size_t)e * nm + b));
                a[e].re = (v4f)v.val[0];
                a[e].im = (v4f)v.val[1];
            }
        else
#endif
        for (uint32_t e = 0; e < ne; e++)
            for (int l = 0; l < 4; l++) {
                a[e].re[l] = SRC(e, b + l).re;
                a[e].im[l] = SRC(e, b + l).im;
            }
        if (size == 2) v_inv2(a, o);
        else if (size == 3) v_inv3(a, o);
        else v_inv4(a, o);
#if AC_NEON
        if (!pd)
            for (uint32_t e = 0; e < ne; e++)
                vst2q_f32((float *)(dst + (size_t)e * nm + b), (float32x4x2_t){{(float32x4_t)o[e].re, (float32x4_t)o[e].im}});
        else
#endif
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
#undef SRC
#undef DST
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_hermitian_mat_inverse_batch_f32(uint32_t num_mats, uint32_t size,
                                                           const armral_cmplx_f32_t *p_src,
                                                           armral_cmplx_f32_t *p_dst)
{
    AC_TP_USE(size == 4 && num_mats % 4 == 0 && p_src && p_dst && AC_TP_BIG,
              cpudsp_armral_cmplx_hermitian_mat_inverse_batch_f32(num_mats, size, p_src, p_dst));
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

/* the ArmRAL-derived pseudo-inverse for up to 4x4 Gram matrices; its
 * workspace (s * s + 3 bytes) fits the caller's or ArmRAL's documented one */
static armral_status pinv_tp(uint16_t m, uint16_t n, float32_t lambda, const armral_cmplx_f32_t *src,
                             armral_cmplx_f32_t *dst, void *w)
{
    uint32_t s = m <= n ? m : n;
    (void)s;
    AC_TP_USE(s >= 2 && s <= 4 && src && dst,
              cpudsp_armral_cmplx_pseudo_inverse_direct_f32_noalloc(m, n, lambda, src, dst, w));
    return pinv(m, n, lambda, src, dst, w);
}

armral_status armral_cmplx_pseudo_inverse_direct_f32(uint16_t m, uint16_t n, float32_t lambda,
                                                     const armral_cmplx_f32_t *p_src,
                                                     armral_cmplx_f32_t *p_dst)
{
    uint32_t s = m <= n ? m : n;
    armral_cmplx_f32_t *w = ac_scratch(0, sizeof(armral_cmplx_f32_t) * s * s + 16);
    if (!w)
        return ARMRAL_FAIL;
    return pinv_tp(m, n, lambda, p_src, p_dst, w);
}

armral_status armral_cmplx_pseudo_inverse_direct_f32_noalloc(uint16_t m, uint16_t n,
                                                             float32_t lambda,
                                                             const armral_cmplx_f32_t *p_src,
                                                             armral_cmplx_f32_t *p_dst, void *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    return pinv_tp(m, n, lambda, p_src, p_dst, buffer);
}
