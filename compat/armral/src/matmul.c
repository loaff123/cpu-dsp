/* Complex matrix products: matrix-vector (single, batched, pointer-array),
 * general matrix-matrix (int16 Q15 with 64-bit or saturating 32-bit
 * accumulation, float32), A A^H, A^H B, fixed 2x2 / 4x4.
 *
 * int16 results follow ArmRAL's arithmetic exactly: 64-bit variants give
 * sat16(floor(sum / 2^15)); *_32bit variants accumulate saturating Q31
 * doubled products (re: +ar br, -ai bi; im: +ar bi, +ai br) and return
 * sat16(floor(acc / 2^16)). Matrix-vector *_32bit keeps ArmRAL's four
 * separate partial sums. Saturation order inside a 32-bit accumulator is
 * the only place where results can differ, and only when an accumulator
 * saturates. */
#include <stdlib.h>
#include "compat_int.h"

static inline int32_t qadd(int32_t a, int64_t b) { return ac_sat32((int64_t)a + b); }
static inline int32_t qdm(int16_t a, int16_t b) { return ac_sat32(2 * (int64_t)a * b); }

/* ---- generic float32 kernel: C[i][j] = sum_t a(i,t) B[t][j] ----
 * a(i,t) = A[i * ai + t * at], conjugated if conj. B is k x n row-major
 * with row stride ldb, C row stride ldc. */
void ac_gemm_f32(uint32_t m, uint32_t n, uint32_t k, const armral_cmplx_f32_t *A, uint32_t ai,
                     uint32_t at, int conj, const armral_cmplx_f32_t *B, uint32_t ldb,
                     armral_cmplx_f32_t *C, uint32_t ldc)
{
    const float sg = conj ? -1.0f : 1.0f;
    uint32_t i = 0;
#if AC_NEON
    for (; i + 2 <= m; i += 2) {
        uint32_t j = 0;
        for (; j + 8 <= n; j += 8) {
            float32x4_t r00 = vdupq_n_f32(0), i00 = r00, r01 = r00, i01 = r00;
            float32x4_t r10 = r00, i10 = r00, r11 = r00, i11 = r00;
            for (uint32_t t = 0; t < k; t++) {
                const float *b = (const float *)(B + (size_t)t * ldb + j);
                float32x4x2_t b0 = vld2q_f32(b), b1 = vld2q_f32(b + 8);
                const armral_cmplx_f32_t a0 = A[i * ai + t * at], a1 = A[(i + 1) * ai + t * at];
                float a0r = a0.re, a0i = sg * a0.im, a1r = a1.re, a1i = sg * a1.im;
                r00 = vfmaq_n_f32(r00, b0.val[0], a0r);
                i00 = vfmaq_n_f32(i00, b0.val[1], a0r);
                r01 = vfmaq_n_f32(r01, b1.val[0], a0r);
                i01 = vfmaq_n_f32(i01, b1.val[1], a0r);
                r10 = vfmaq_n_f32(r10, b0.val[0], a1r);
                i10 = vfmaq_n_f32(i10, b0.val[1], a1r);
                r11 = vfmaq_n_f32(r11, b1.val[0], a1r);
                i11 = vfmaq_n_f32(i11, b1.val[1], a1r);
                r00 = vfmsq_n_f32(r00, b0.val[1], a0i);
                i00 = vfmaq_n_f32(i00, b0.val[0], a0i);
                r01 = vfmsq_n_f32(r01, b1.val[1], a0i);
                i01 = vfmaq_n_f32(i01, b1.val[0], a0i);
                r10 = vfmsq_n_f32(r10, b0.val[1], a1i);
                i10 = vfmaq_n_f32(i10, b0.val[0], a1i);
                r11 = vfmsq_n_f32(r11, b1.val[1], a1i);
                i11 = vfmaq_n_f32(i11, b1.val[0], a1i);
            }
            float *c0 = (float *)(C + (size_t)i * ldc + j), *c1 = (float *)(C + (size_t)(i + 1) * ldc + j);
            vst2q_f32(c0, (float32x4x2_t){{r00, i00}});
            vst2q_f32(c0 + 8, (float32x4x2_t){{r01, i01}});
            vst2q_f32(c1, (float32x4x2_t){{r10, i10}});
            vst2q_f32(c1 + 8, (float32x4x2_t){{r11, i11}});
        }
        for (; j + 4 <= n; j += 4) {
            float32x4_t r0 = vdupq_n_f32(0), i0 = r0, r1 = r0, i1 = r0;
            for (uint32_t t = 0; t < k; t++) {
                float32x4x2_t b0 = vld2q_f32((const float *)(B + (size_t)t * ldb + j));
                const armral_cmplx_f32_t a0 = A[i * ai + t * at], a1 = A[(i + 1) * ai + t * at];
                float a0r = a0.re, a0i = sg * a0.im, a1r = a1.re, a1i = sg * a1.im;
                r0 = vfmsq_n_f32(vfmaq_n_f32(r0, b0.val[0], a0r), b0.val[1], a0i);
                i0 = vfmaq_n_f32(vfmaq_n_f32(i0, b0.val[1], a0r), b0.val[0], a0i);
                r1 = vfmsq_n_f32(vfmaq_n_f32(r1, b0.val[0], a1r), b0.val[1], a1i);
                i1 = vfmaq_n_f32(vfmaq_n_f32(i1, b0.val[1], a1r), b0.val[0], a1i);
            }
            vst2q_f32((float *)(C + (size_t)i * ldc + j), (float32x4x2_t){{r0, i0}});
            vst2q_f32((float *)(C + (size_t)(i + 1) * ldc + j), (float32x4x2_t){{r1, i1}});
        }
        for (; j < n; j++)
            for (uint32_t ii = i; ii < i + 2; ii++) {
                float sr = 0, si = 0;
                for (uint32_t t = 0; t < k; t++) {
                    const armral_cmplx_f32_t a = A[ii * ai + t * at], b = B[(size_t)t * ldb + j];
                    float ar = a.re, aim = sg * a.im;
                    sr += ar * b.re - aim * b.im;
                    si += ar * b.im + aim * b.re;
                }
                C[(size_t)ii * ldc + j].re = sr;
                C[(size_t)ii * ldc + j].im = si;
            }
    }
#endif
    for (; i < m; i++)
        for (uint32_t j = 0; j < n; j++) {
            float sr = 0, si = 0;
            for (uint32_t t = 0; t < k; t++) {
                const armral_cmplx_f32_t a = A[i * ai + t * at], b = B[(size_t)t * ldb + j];
                float ar = a.re, aim = sg * a.im;
                sr += ar * b.re - aim * b.im;
                si += ar * b.im + aim * b.re;
            }
            C[(size_t)i * ldc + j].re = sr;
            C[(size_t)i * ldc + j].im = si;
        }
}

armral_status armral_cmplx_matmul_f32(uint16_t m, uint16_t n, uint16_t k,
                                      const armral_cmplx_f32_t *p_src_a,
                                      const armral_cmplx_f32_t *p_src_b, armral_cmplx_f32_t *p_dst)
{
    AC_TP_USE(AC_TP_BIG && m >= 8 && n >= 8 && k >= 8,
              cpudsp_armral_cmplx_matmul_f32(m, n, k, p_src_a, p_src_b, p_dst));
    ac_gemm_f32(m, n, k, p_src_a, k, 1, 0, p_src_b, n, p_dst, n);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_matmul_ahb_f32(uint16_t m, uint16_t n, uint16_t k,
                                          const armral_cmplx_f32_t *p_src_a,
                                          const armral_cmplx_f32_t *p_src_b,
                                          armral_cmplx_f32_t *p_dst)
{
    ac_gemm_f32(m, n, k, p_src_a, 1, m, 1, p_src_b, n, p_dst, n);
    return ARMRAL_SUCCESS;
}

/* C = A A^H: row dot products, upper triangle mirrored, real diagonal. */
/* C = A A^H, row dot products, upper triangle mirrored, real diagonal. */
static void aah_dot(uint32_t m, uint32_t n, const armral_cmplx_f32_t *a, armral_cmplx_f32_t *c)
{
    for (uint32_t i = 0; i < m; i++)
        for (uint32_t j = i; j < m; j++) {
            const armral_cmplx_f32_t *x = a + (size_t)i * n, *y = a + (size_t)j * n;
            float sr = 0, si = 0;
            uint32_t t = 0;
#if AC_NEON
            float32x4_t vr = vdupq_n_f32(0), vi = vr;
            for (; t + 4 <= n; t += 4) {
                float32x4x2_t p = vld2q_f32((const float *)(x + t)), q = vld2q_f32((const float *)(y + t));
                vr = vfmaq_f32(vfmaq_f32(vr, p.val[0], q.val[0]), p.val[1], q.val[1]);
                vi = vfmsq_f32(vfmaq_f32(vi, p.val[1], q.val[0]), p.val[0], q.val[1]);
            }
            sr = vaddvq_f32(vr);
            si = vaddvq_f32(vi);
#endif
            for (; t < n; t++) {
                sr += x[t].re * y[t].re + x[t].im * y[t].im;
                si += x[t].im * y[t].re - x[t].re * y[t].im;
            }
            if (i == j)
                si = 0;
            c[i * m + j] = (armral_cmplx_f32_t){sr, si};
            c[j * m + i] = (armral_cmplx_f32_t){sr, -si};
        }
}

armral_status armral_cmplx_matmul_aah_f32(uint16_t m, uint16_t n, const armral_cmplx_f32_t *p_src_a,
                                          armral_cmplx_f32_t *p_dst_c)
{
    AC_TP_USE(m <= 4, cpudsp_armral_cmplx_matmul_aah_f32(m, n, p_src_a, p_dst_c));
#if AC_NEON
    if (m <= 4 && n >= 4) {
        /* every row chunk loaded once; all m (m + 1) / 2 dot products at once */
        float32x4_t ar[4], ai[4], cr[10], ci[10];
        for (int p = 0; p < 10; p++)
            cr[p] = ci[p] = vdupq_n_f32(0);
        uint32_t t = 0;
        for (; t + 4 <= n; t += 4) {
            for (uint32_t i = 0; i < m; i++) {
                float32x4x2_t v = vld2q_f32((const float *)(p_src_a + (size_t)i * n + t));
                ar[i] = v.val[0];
                ai[i] = v.val[1];
            }
            for (uint32_t i = 0, p = 0; i < m; i++)
                for (uint32_t j = i; j < m; j++, p++) {
                    cr[p] = vfmaq_f32(vfmaq_f32(cr[p], ar[i], ar[j]), ai[i], ai[j]);
                    ci[p] = vfmsq_f32(vfmaq_f32(ci[p], ai[i], ar[j]), ar[i], ai[j]);
                }
        }
        for (uint32_t i = 0, p = 0; i < m; i++)
            for (uint32_t j = i; j < m; j++, p++) {
                float sr = vaddvq_f32(cr[p]), si = vaddvq_f32(ci[p]);
                for (uint32_t u = t; u < n; u++) {
                    armral_cmplx_f32_t x = p_src_a[(size_t)i * n + u], y = p_src_a[(size_t)j * n + u];
                    sr += x.re * y.re + x.im * y.im;
                    si += x.im * y.re - x.re * y.im;
                }
                if (i == j)
                    si = 0;
                p_dst_c[i * m + j] = (armral_cmplx_f32_t){sr, si};
                p_dst_c[j * m + i] = (armral_cmplx_f32_t){sr, -si};
            }
        return ARMRAL_SUCCESS;
    }
#endif
    aah_dot(m, n, p_src_a, p_dst_c);
    return ARMRAL_SUCCESS;
}

/* ---- int16 matrix-matrix ---- */
static void gemm_i16_64(uint32_t m, uint32_t n, uint32_t k, const armral_cmplx_int16_t *A,
                        const armral_cmplx_int16_t *B, armral_cmplx_int16_t *C)
{
    for (uint32_t i = 0; i < m; i++) {
        uint32_t j = 0;
#if AC_NEON
        for (; j + 4 <= n; j += 4) {
            int64x2_t rl = vdupq_n_s64(0), rh = rl, il = rl, ih = rl;
            for (uint32_t t = 0; t < k; t++) {
                int16x4x2_t b = vld2_s16((const int16_t *)(B + (size_t)t * n + j));
                int16_t ar = A[(size_t)i * k + t].re, ai = A[(size_t)i * k + t].im;
                int32x4_t p = vmlsl_n_s16(vmull_n_s16(b.val[0], ar), b.val[1], ai);
                rl = vaddw_s32(rl, vget_low_s32(p));
                rh = vaddw_high_s32(rh, p);
                int32x4_t q1 = vmull_n_s16(b.val[1], ar), q2 = vmull_n_s16(b.val[0], ai);
                il = vaddw_s32(vaddw_s32(il, vget_low_s32(q1)), vget_low_s32(q2));
                ih = vaddw_high_s32(vaddw_high_s32(ih, q1), q2);
            }
            int32x4_t re = vcombine_s32(vqmovn_s64(vshrq_n_s64(rl, 15)), vqmovn_s64(vshrq_n_s64(rh, 15)));
            int32x4_t im = vcombine_s32(vqmovn_s64(vshrq_n_s64(il, 15)), vqmovn_s64(vshrq_n_s64(ih, 15)));
            int16x4x2_t o = {{vqmovn_s32(re), vqmovn_s32(im)}};
            vst2_s16((int16_t *)(C + (size_t)i * n + j), o);
        }
#endif
        for (; j < n; j++) {
            int64_t sr = 0, si = 0;
            for (uint32_t t = 0; t < k; t++) {
                armral_cmplx_int16_t a = A[(size_t)i * k + t], b = B[(size_t)t * n + j];
                sr += (int64_t)a.re * b.re - (int64_t)a.im * b.im;
                si += (int64_t)a.re * b.im + (int64_t)a.im * b.re;
            }
            C[(size_t)i * n + j].re = ac_sat16(sr >> 15);
            C[(size_t)i * n + j].im = ac_sat16(si >> 15);
        }
    }
}

armral_status armral_cmplx_matmul_i16(uint16_t m, uint16_t n, uint16_t k,
                                      const armral_cmplx_int16_t *p_src_a,
                                      const armral_cmplx_int16_t *p_src_b, armral_cmplx_int16_t *p_dst)
{
    AC_TP_USE(AC_TP_A55, cpudsp_armral_cmplx_matmul_i16(m, n, k, p_src_a, p_src_b, p_dst));
    gemm_i16_64(m, n, k, p_src_a, p_src_b, p_dst);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_matmul_i16_noalloc(uint16_t m, uint16_t n, uint16_t k,
                                              const armral_cmplx_int16_t *p_src_a,
                                              const armral_cmplx_int16_t *p_src_b,
                                              armral_cmplx_int16_t *p_dst, void *buffer)
{
    (void)buffer;
    gemm_i16_64(m, n, k, p_src_a, p_src_b, p_dst);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_matmul_i16_32bit(uint16_t m, uint16_t n, uint16_t k,
                                            const armral_cmplx_int16_t *A,
                                            const armral_cmplx_int16_t *B, armral_cmplx_int16_t *C)
{
    uint32_t i0 = 0;
#if AC_NEON
    /* two rows by eight columns: eight saturating chains (each keeps the
     * per-term order re += ar br, re -= ai bi; im += ar bi, im += ai br),
     * A read as (re, im) pairs by lane */
    for (; i0 + 2 <= m && n % 8 == 0 && k % 2 == 0; i0 += 2)
        for (uint32_t j = 0; j < n; j += 8) {
            int32x4_t r[2][2], q[2][2];
            for (int u = 0; u < 2; u++)
                r[u][0] = r[u][1] = q[u][0] = q[u][1] = vdupq_n_s32(0);
            const int16_t *a0 = (const int16_t *)(A + (size_t)i0 * k), *a1 = a0 + 2 * k;
            for (uint32_t t = 0; t < k; t += 2) {
                int16x4_t av[2] = {vld1_s16(a0 + 2 * t), vld1_s16(a1 + 2 * t)};
#define GEMM32_STEP(T, LR, LI)                                                              \
    do {                                                                                    \
        int16x8x2_t b = vld2q_s16((const int16_t *)(B + (size_t)(T) * n + j));              \
        for (int u = 0; u < 2; u++) {                                                       \
            r[u][0] = vqdmlal_lane_s16(r[u][0], vget_low_s16(b.val[0]), av[u], LR);         \
            r[u][1] = vqdmlal_high_lane_s16(r[u][1], b.val[0], av[u], LR);                  \
            q[u][0] = vqdmlal_lane_s16(q[u][0], vget_low_s16(b.val[1]), av[u], LR);         \
            q[u][1] = vqdmlal_high_lane_s16(q[u][1], b.val[1], av[u], LR);                  \
            r[u][0] = vqdmlsl_lane_s16(r[u][0], vget_low_s16(b.val[1]), av[u], LI);         \
            r[u][1] = vqdmlsl_high_lane_s16(r[u][1], b.val[1], av[u], LI);                  \
            q[u][0] = vqdmlal_lane_s16(q[u][0], vget_low_s16(b.val[0]), av[u], LI);         \
            q[u][1] = vqdmlal_high_lane_s16(q[u][1], b.val[0], av[u], LI);                  \
        }                                                                                   \
    } while (0)
                GEMM32_STEP(t, 0, 1);
                GEMM32_STEP(t + 1, 2, 3);
#undef GEMM32_STEP
            }
            for (int u = 0; u < 2; u++) {
                int16x8x2_t o = {{vqshrn_high_n_s32(vqshrn_n_s32(r[u][0], 16), r[u][1], 16),
                                  vqshrn_high_n_s32(vqshrn_n_s32(q[u][0], 16), q[u][1], 16)}};
                vst2q_s16((int16_t *)(C + (size_t)(i0 + u) * n + j), o);
            }
        }
#endif
    for (uint32_t i = i0; i < m; i++) {
        uint32_t j = 0;
#if AC_NEON
        for (; j + 8 <= n; j += 8) {
            int32x4_t re0 = vdupq_n_s32(0), im0 = re0, re1 = re0, im1 = re0;
            for (uint32_t t = 0; t < k; t++) {
                int16x8x2_t b = vld2q_s16((const int16_t *)(B + (size_t)t * n + j));
                int16_t ar = A[(size_t)i * k + t].re, ai = A[(size_t)i * k + t].im;
                re0 = vqdmlal_n_s16(re0, vget_low_s16(b.val[0]), ar);
                re1 = vqdmlal_high_n_s16(re1, b.val[0], ar);
                im0 = vqdmlal_n_s16(im0, vget_low_s16(b.val[1]), ar);
                im1 = vqdmlal_high_n_s16(im1, b.val[1], ar);
                re0 = vqdmlsl_n_s16(re0, vget_low_s16(b.val[1]), ai);
                re1 = vqdmlsl_high_n_s16(re1, b.val[1], ai);
                im0 = vqdmlal_n_s16(im0, vget_low_s16(b.val[0]), ai);
                im1 = vqdmlal_high_n_s16(im1, b.val[0], ai);
            }
            int16x8x2_t o = {{vqshrn_high_n_s32(vqshrn_n_s32(re0, 16), re1, 16),
                              vqshrn_high_n_s32(vqshrn_n_s32(im0, 16), im1, 16)}};
            vst2q_s16((int16_t *)(C + (size_t)i * n + j), o);
        }
        for (; j + 4 <= n; j += 4) {
            int32x4_t re = vdupq_n_s32(0), im = re;
            for (uint32_t t = 0; t < k; t++) {
                int16x4x2_t b = vld2_s16((const int16_t *)(B + (size_t)t * n + j));
                int16_t ar = A[(size_t)i * k + t].re, ai = A[(size_t)i * k + t].im;
                re = vqdmlsl_n_s16(vqdmlal_n_s16(re, b.val[0], ar), b.val[1], ai);
                im = vqdmlal_n_s16(vqdmlal_n_s16(im, b.val[1], ar), b.val[0], ai);
            }
            int16x4x2_t o = {{vqshrn_n_s32(re, 16), vqshrn_n_s32(im, 16)}};
            vst2_s16((int16_t *)(C + (size_t)i * n + j), o);
        }
#endif
        for (; j < n; j++) {
            int32_t re = 0, im = 0;
            for (uint32_t t = 0; t < k; t++) {
                armral_cmplx_int16_t a = A[(size_t)i * k + t], b = B[(size_t)t * n + j];
                re = qadd(re, qdm(a.re, b.re));
                re = qadd(re, -(int64_t)qdm(a.im, b.im));
                im = qadd(im, qdm(a.re, b.im));
                im = qadd(im, qdm(a.im, b.re));
            }
            C[(size_t)i * n + j].re = ac_sat16(re >> 16);
            C[(size_t)i * n + j].im = ac_sat16(im >> 16);
        }
    }
    return ARMRAL_SUCCESS;
}

/* ---- matrix-vector: element (row r, col c) of matrix b, element j of
 * vector q, output element r of vector q come from accessors ---- */
struct mv_layout {
    const armral_cmplx_int16_t *a16, *x16, **pa16, **px16;
    armral_cmplx_int16_t *y16, **py16;
    const armral_cmplx_f32_t *a32, *x32, **pa32, **px32;
    armral_cmplx_f32_t *y32, **py32;
    uint32_t nm, nv;
};
#define MV_A(L, T, b, e) ((L)->pa##T ? (L)->pa##T[e][b] : (L)->a##T[(size_t)(e) * (L)->nm + (b)])
#define MV_X(L, T, q, j) ((L)->px##T ? (L)->px##T[j][q] : (L)->x##T[(size_t)(j) * (L)->nm * (L)->nv + (q)])
#define MV_Y(L, T, q, r) (*((L)->py##T ? &(L)->py##T[r][q] : &(L)->y##T[(size_t)(r) * (L)->nm * (L)->nv + (q)]))

static void mv_i16(const struct mv_layout *L, uint32_t m, uint32_t n, int bits32)
{
    const uint32_t nq = L->nm * L->nv;
    uint32_t q0 = 0;
#if AC_NEON
    /* contiguous layouts: four vectors per step; same arithmetic as below */
    if (!L->pa16 && (L->nv == 1 || L->nv % 4 == 0) && (bits32 == 0 || bits32 == 3))
        for (; q0 + 4 <= nq; q0 += 4) {
            const uint32_t b = q0 / L->nv;
            for (uint32_t r = 0; r < m; r++) {
                int64x2_t rl = vdupq_n_s64(0), rh = rl, il = rl, ih = rl;
                int32x4_t rr = vdupq_n_s32(0), ii = rr, ri = rr, ir = rr;
                for (uint32_t c = 0; c < n; c++) {
                    size_t e = (size_t)(r * n + c) * L->nm + b;
                    int16x4_t ar, ai;
                    if (L->nv == 1) {
                        int16x4x2_t a = vld2_s16((const int16_t *)(L->a16 + e));
                        ar = a.val[0];
                        ai = a.val[1];
                    } else {
                        ar = vdup_n_s16(L->a16[e].re);
                        ai = vdup_n_s16(L->a16[e].im);
                    }
                    int16x4x2_t x = vld2_s16((const int16_t *)(L->x16 + (size_t)c * nq + q0));
                    if (!bits32) {
                        int32x4_t pr = vmlsl_s16(vmull_s16(ar, x.val[0]), ai, x.val[1]);
                        rl = vaddw_s32(rl, vget_low_s32(pr));
                        rh = vaddw_high_s32(rh, pr);
                        int32x4_t p1 = vmull_s16(ar, x.val[1]), p2 = vmull_s16(ai, x.val[0]);
                        il = vaddw_s32(vaddw_s32(il, vget_low_s32(p1)), vget_low_s32(p2));
                        ih = vaddw_high_s32(vaddw_high_s32(ih, p1), p2);
                    } else {
                        rr = vqdmlal_s16(rr, ar, x.val[0]);
                        ii = vqdmlal_s16(ii, ai, x.val[1]);
                        ri = vqdmlal_s16(ri, ar, x.val[1]);
                        ir = vqdmlal_s16(ir, ai, x.val[0]);
                    }
                }
                int16x4x2_t o;
                if (!bits32) {
                    int32x4_t re = vcombine_s32(vqmovn_s64(vshrq_n_s64(rl, 15)), vqmovn_s64(vshrq_n_s64(rh, 15)));
                    int32x4_t im = vcombine_s32(vqmovn_s64(vshrq_n_s64(il, 15)), vqmovn_s64(vshrq_n_s64(ih, 15)));
                    o.val[0] = vqmovn_s32(re);
                    o.val[1] = vqmovn_s32(im);
                } else {
                    o.val[0] = vqshrn_n_s32(vqaddq_s32(rr, vqnegq_s32(ii)), 16);
                    o.val[1] = vqshrn_n_s32(vqaddq_s32(ir, ri), 16);
                }
                vst2_s16((int16_t *)(L->y16 + (size_t)r * nq + q0), o);
            }
        }
#endif
    for (uint32_t q = q0; q < nq; q++) {
        uint32_t b = q / L->nv;
        for (uint32_t r = 0; r < m; r++) {
            if (!bits32) {
                int64_t sr = 0, si = 0;
                for (uint32_t c = 0; c < n; c++) {
                    armral_cmplx_int16_t a = MV_A(L, 16, b, r * n + c), x = MV_X(L, 16, q, c);
                    sr += (int64_t)a.re * x.re - (int64_t)a.im * x.im;
                    si += (int64_t)a.re * x.im + (int64_t)a.im * x.re;
                }
                MV_Y(L, 16, q, r).re = ac_sat16(sr >> 15);
                MV_Y(L, 16, q, r).im = ac_sat16(si >> 15);
            } else if (bits32 == 2) {
                /* batched, several vectors per matrix: one accumulator each */
                int32_t re = 0, im = 0;
                for (uint32_t c = 0; c < n; c++) {
                    armral_cmplx_int16_t a = MV_A(L, 16, b, r * n + c), x = MV_X(L, 16, q, c);
                    re = qadd(re, qdm(x.re, a.re));
                    im = qadd(im, qdm(x.im, a.re));
                    re = qadd(re, -(int64_t)qdm(x.im, a.im));
                    im = qadd(im, qdm(x.re, a.im));
                }
                MV_Y(L, 16, q, r).re = ac_sat16(re >> 16);
                MV_Y(L, 16, q, r).im = ac_sat16(im >> 16);
            } else {
                /* four partial sums, combined at the end */
                int32_t rr = 0, ii = 0, ri = 0, ir = 0;
                for (uint32_t c = 0; c < n; c++) {
                    armral_cmplx_int16_t a = MV_A(L, 16, b, r * n + c), x = MV_X(L, 16, q, c);
                    rr = qadd(rr, qdm(a.re, x.re));
                    ii = qadd(ii, qdm(a.im, x.im));
                    ri = qadd(ri, qdm(a.re, x.im));
                    ir = qadd(ir, qdm(a.im, x.re));
                }
                int64_t nii = bits32 == 3 ? (ii == INT32_MIN ? INT32_MAX : -ii) : -(int64_t)ii;
                MV_Y(L, 16, q, r).re = ac_sat16(qadd(rr, nii) >> 16);
                MV_Y(L, 16, q, r).im = ac_sat16(qadd(ir, ri) >> 16);
            }
        }
    }
}

static void mv_f32(const struct mv_layout *L, uint32_t m, uint32_t n)
{
    const uint32_t nq = L->nm * L->nv;
    uint32_t q = 0;
#if AC_NEON
    /* four consecutive vectors per step; contiguous layouts only */
    if (!L->pa32 && L->nv % 4 == 0 && m % 4 == 0)
        /* several vectors per matrix: four rows per pass, each A element
         * one 64-bit load used by element (FMLA by lane: no dup) */
        for (; q + 4 <= nq; q += 4) {
            uint32_t b = q / L->nv;
            for (uint32_t r = 0; r < m; r += 4) {
                float32x4_t sr[4], si[4];
                for (int k = 0; k < 4; k++)
                    sr[k] = si[k] = vdupq_n_f32(0);
                for (uint32_t c = 0; c < n; c++) {
                    float32x4x2_t x = vld2q_f32((const float *)(L->x32 + (size_t)c * nq + q));
                    for (int k = 0; k < 4; k++) {
                        float32x2_t a = vld1_f32((const float *)(L->a32 + (size_t)((r + k) * n + c) * L->nm + b));
                        sr[k] = vfmsq_lane_f32(vfmaq_lane_f32(sr[k], x.val[0], a, 0), x.val[1], a, 1);
                        si[k] = vfmaq_lane_f32(vfmaq_lane_f32(si[k], x.val[1], a, 0), x.val[0], a, 1);
                    }
                }
                for (int k = 0; k < 4; k++)
                    vst2q_f32((float *)(L->y32 + (size_t)(r + k) * nq + q), (float32x4x2_t){{sr[k], si[k]}});
            }
        }
    if (!L->pa32 && (L->nv == 1 || L->nv % 4 == 0))
        for (; q + 4 <= nq; q += 4) {
            uint32_t b = q / L->nv;
            for (uint32_t r = 0; r < m; r++) {
                float32x4_t sr = vdupq_n_f32(0), si = sr;
                for (uint32_t c = 0; c < n; c++) {
                    size_t e = (size_t)(r * n + c) * L->nm + b;
                    float32x4_t ar, ai;
                    if (L->nv == 1) {
                        float32x4x2_t a = vld2q_f32((const float *)(L->a32 + e));
                        ar = a.val[0];
                        ai = a.val[1];
                    } else {
                        ar = vdupq_n_f32(L->a32[e].re);
                        ai = vdupq_n_f32(L->a32[e].im);
                    }
                    float32x4x2_t x = vld2q_f32((const float *)(L->x32 + (size_t)c * nq + q));
                    sr = vfmsq_f32(vfmaq_f32(sr, ar, x.val[0]), ai, x.val[1]);
                    si = vfmaq_f32(vfmaq_f32(si, ar, x.val[1]), ai, x.val[0]);
                }
                vst2q_f32((float *)(L->y32 + (size_t)r * nq + q), (float32x4x2_t){{sr, si}});
            }
        }
#endif
    for (; q < nq; q++) {
        uint32_t b = q / L->nv;
        for (uint32_t r = 0; r < m; r++) {
            float sr = 0, si = 0;
            for (uint32_t c = 0; c < n; c++) {
                armral_cmplx_f32_t a = MV_A(L, 32, b, r * n + c), x = MV_X(L, 32, q, c);
                sr += a.re * x.re - a.im * x.im;
                si += a.re * x.im + a.im * x.re;
            }
            MV_Y(L, 32, q, r).re = sr;
            MV_Y(L, 32, q, r).im = si;
        }
    }
}

armral_status armral_cmplx_mat_vec_mult_i16(uint16_t m, uint16_t n, const armral_cmplx_int16_t *a,
                                            const armral_cmplx_int16_t *x, armral_cmplx_int16_t *y)
{
    for (uint32_t r = 0; r < m; r++)
        ac_dot_i16_sat(n, a + (size_t)r * n, x, y + r);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_i16_32bit(uint16_t m, uint16_t n,
                                                  const armral_cmplx_int16_t *a,
                                                  const armral_cmplx_int16_t *x,
                                                  armral_cmplx_int16_t *y)
{
    struct mv_layout L = {.a16 = a, .x16 = x, .y16 = y, .nm = 1, .nv = 1};
    mv_i16(&L, m, n, 1);
    return ARMRAL_SUCCESS;
}

static int batch_ok(uint32_t nm, uint32_t nv) { return (nm * nv) % 12 == 0 && (nv == 1 || nv % 4 == 0); }

armral_status armral_cmplx_mat_vec_mult_batch_i16(uint16_t nm, uint16_t nv, uint16_t m, uint16_t n,
                                                  const armral_cmplx_int16_t *a,
                                                  const armral_cmplx_int16_t *x,
                                                  armral_cmplx_int16_t *y)
{
    if (!batch_ok(nm, nv))
        return ARMRAL_ARGUMENT_ERROR;
    AC_TP_USE(AC_TP_ALL, cpudsp_armral_cmplx_mat_vec_mult_batch_i16(nm, nv, m, n, a, x, y));
    struct mv_layout L = {.a16 = a, .x16 = x, .y16 = y, .nm = nm, .nv = nv};
    mv_i16(&L, m, n, 0);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_batch_i16_pa(uint16_t nm, uint16_t nv, uint16_t m,
                                                     uint16_t n, const armral_cmplx_int16_t **a,
                                                     const armral_cmplx_int16_t **x,
                                                     armral_cmplx_int16_t **y)
{
    if (nv == 1 ? nm % 2 != 0 : nv % 4 != 0)
        return ARMRAL_ARGUMENT_ERROR;
    struct mv_layout L = {.pa16 = a, .px16 = x, .py16 = y, .nm = nm, .nv = nv};
    mv_i16(&L, m, n, 0);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_batch_i16_32bit(uint16_t nm, uint16_t nv, uint16_t m,
                                                        uint16_t n, const armral_cmplx_int16_t *a,
                                                        const armral_cmplx_int16_t *x,
                                                        armral_cmplx_int16_t *y)
{
    if (!batch_ok(nm, nv))
        return ARMRAL_ARGUMENT_ERROR;
    struct mv_layout L = {.a16 = a, .x16 = x, .y16 = y, .nm = nm, .nv = nv};
    mv_i16(&L, m, n, 3);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_batch_i16_32bit_pa(uint16_t nm, uint16_t nv, uint16_t m,
                                                           uint16_t n,
                                                           const armral_cmplx_int16_t **a,
                                                           const armral_cmplx_int16_t **x,
                                                           armral_cmplx_int16_t **y)
{
    if (!batch_ok(nm, nv))
        return ARMRAL_ARGUMENT_ERROR;
    struct mv_layout L = {.pa16 = a, .px16 = x, .py16 = y, .nm = nm, .nv = nv};
    mv_i16(&L, m, n, 3);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_f32(uint16_t m, uint16_t n, const armral_cmplx_f32_t *a,
                                            const armral_cmplx_f32_t *x, armral_cmplx_f32_t *y)
{
    for (uint32_t r = 0; r < m; r++)
        armral_cmplx_vecdot_f32(n, a + (size_t)r * n, x, y + r);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_batch_f32(uint16_t nm, uint16_t nv, uint16_t m, uint16_t n,
                                                  const armral_cmplx_f32_t *a,
                                                  const armral_cmplx_f32_t *x, armral_cmplx_f32_t *y)
{
    if ((nm * nv) % 12)
        return ARMRAL_ARGUMENT_ERROR;
    struct mv_layout L = {.a32 = a, .x32 = x, .y32 = y, .nm = nm, .nv = nv};
    mv_f32(&L, m, n);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_batch_f32_pa(uint16_t nm, uint16_t nv, uint16_t m,
                                                     uint16_t n, const armral_cmplx_f32_t **a,
                                                     const armral_cmplx_f32_t **x,
                                                     armral_cmplx_f32_t **y)
{
    struct mv_layout L = {.pa32 = a, .px32 = x, .py32 = y, .nm = nm, .nv = nv};
    mv_f32(&L, m, n);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_vec_mult_f16(uint16_t m, uint16_t n, const armral_cmplx_f16_t *a,
                                            const armral_cmplx_f16_t *x, armral_cmplx_f16_t *y)
{
    for (uint32_t r = 0; r < m; r++)
        armral_cmplx_vecdot_f16(n, a + (size_t)r * n, x, y + r);
    return ARMRAL_SUCCESS;
}

/* ---- fixed sizes, column-major: C[r + c N] = sum_t A[r + t N] B[t + c N] ---- */
static void small_f32(uint32_t N, const float *ar, const float *ai, const float *br,
                      const float *bi, uint32_t s, float *cr, float *ci)
{
    /* s = 2: interleaved complex (re at even, im at odd), s = 1: planes */
    for (uint32_t c = 0; c < N; c++)
        for (uint32_t r = 0; r < N; r++) {
            float sr = 0, si = 0;
            for (uint32_t t = 0; t < N; t++) {
                uint32_t ia = (r + t * N) * s, ib = (t + c * N) * s;
                sr += ar[ia] * br[ib] - ai[ia] * bi[ib];
                si += ar[ia] * bi[ib] + ai[ia] * br[ib];
            }
            cr[(r + c * N) * s] = sr;
            ci[(r + c * N) * s] = si;
        }
}

armral_status armral_cmplx_mat_mult_2x2_f32(const armral_cmplx_f32_t *a, const armral_cmplx_f32_t *b,
                                            armral_cmplx_f32_t *c)
{
    armral_cmplx_f32_t t[4];
    small_f32(2, &a->re, &a->im, &b->re, &b->im, 2, &t->re, &t->im);
    memcpy(c, t, sizeof t);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_mult_4x4_f32(const armral_cmplx_f32_t *a, const armral_cmplx_f32_t *b,
                                            armral_cmplx_f32_t *c)
{
    AC_TP_USE(AC_TP_BIG, cpudsp_armral_cmplx_mat_mult_4x4_f32(a, b, c));
#if AC_NEON
    /* column c of C = sum_t B[t][c] * column t of A: 4 columns x 4 rows */
    float32x4x2_t A[4];
    for (int t = 0; t < 4; t++)
        A[t] = vld2q_f32((const float *)(a + 4 * t));
    for (int col = 0; col < 4; col++) {
        float32x4_t sr = vdupq_n_f32(0), si = sr;
        for (int t = 0; t < 4; t++) {
            float brr = b[t + 4 * col].re, bii = b[t + 4 * col].im;
            sr = vfmsq_n_f32(vfmaq_n_f32(sr, A[t].val[0], brr), A[t].val[1], bii);
            si = vfmaq_n_f32(vfmaq_n_f32(si, A[t].val[1], brr), A[t].val[0], bii);
        }
        vst2q_f32((float *)(c + 4 * col), (float32x4x2_t){{sr, si}});
    }
#else
    armral_cmplx_f32_t t[16];
    small_f32(4, &a->re, &a->im, &b->re, &b->im, 2, &t->re, &t->im);
    memcpy(c, t, sizeof t);
#endif
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_mult_2x2_f32_iq(const float32_t *ar, const float32_t *ai,
                                               const float32_t *br, const float32_t *bi,
                                               float32_t *cr, float32_t *ci)
{
    float tr[4], ti[4];
    small_f32(2, ar, ai, br, bi, 1, tr, ti);
    memcpy(cr, tr, sizeof tr);
    memcpy(ci, ti, sizeof ti);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_mult_4x4_f32_iq(const float32_t *ar, const float32_t *ai,
                                               const float32_t *br, const float32_t *bi,
                                               float32_t *cr, float32_t *ci)
{
    float tr[16], ti[16];
#if AC_NEON
    float32x4_t Ar[4], Ai[4];
    for (int t = 0; t < 4; t++) {
        Ar[t] = vld1q_f32(ar + 4 * t);
        Ai[t] = vld1q_f32(ai + 4 * t);
    }
    for (int col = 0; col < 4; col++) {
        float32x4_t sr = vdupq_n_f32(0), si = sr;
        for (int t = 0; t < 4; t++) {
            float x = br[t + 4 * col], y = bi[t + 4 * col];
            sr = vfmsq_n_f32(vfmaq_n_f32(sr, Ar[t], x), Ai[t], y);
            si = vfmaq_n_f32(vfmaq_n_f32(si, Ai[t], x), Ar[t], y);
        }
        vst1q_f32(tr + 4 * col, sr);
        vst1q_f32(ti + 4 * col, si);
    }
#else
    small_f32(4, ar, ai, br, bi, 1, tr, ti);
#endif
    memcpy(cr, tr, sizeof tr);
    memcpy(ci, ti, sizeof ti);
    return ARMRAL_SUCCESS;
}

static armral_status small_f16(uint32_t N, const armral_cmplx_f16_t *a, const armral_cmplx_f16_t *b,
                               armral_cmplx_f16_t *c)
{
    float ar[16], ai[16], br[16], bi[16], cr[16], ci[16];
    for (uint32_t i = 0; i < N * N; i++) {
        ar[i] = ac_h2f(a[i].re); ai[i] = ac_h2f(a[i].im);
        br[i] = ac_h2f(b[i].re); bi[i] = ac_h2f(b[i].im);
    }
    small_f32(N, ar, ai, br, bi, 1, cr, ci);
    for (uint32_t i = 0; i < N * N; i++) {
        c[i].re = ac_f2h(cr[i]);
        c[i].im = ac_f2h(ci[i]);
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_mat_mult_2x2_f16(const armral_cmplx_f16_t *a, const armral_cmplx_f16_t *b,
                                            armral_cmplx_f16_t *c)
{
    return small_f16(2, a, b, c);
}

armral_status armral_cmplx_mat_mult_4x4_f16(const armral_cmplx_f16_t *a, const armral_cmplx_f16_t *b,
                                            armral_cmplx_f16_t *c)
{
    return small_f16(4, a, b, c);
}
