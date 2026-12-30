/* Complex vector multiply and dot product (int16 Q15, float32, float16).
 *
 * int16 arithmetic is that of ArmRAL, bit for bit:
 *   vecmul: re = sat16(round((ar br - ai bi) / 2^15)),
 *           im = sat16(round(sat32(sat32(2 ar bi) + sat32(2 ai br)) / 2^16));
 *   vecdot: 64-bit exact sums, sat16(floor(sum / 2^15));
 *   vecdot *_32bit: Q31 saturating accumulators in ArmRAL's lane order
 *           (4 lanes x 2 halves per 8 elements), halving merge, saturating
 *           lane sum, tail, sat16(floor(sum / 2^16)).
 * float16 results are computed in float32 and rounded once. */
#include "compat_int.h"

/* ---- int16 vecmul ---- */
static inline int16_t mul_re(int16_t ar, int16_t ai, int16_t br, int16_t bi)
{
    int32_t x = (int32_t)ar * br - (int32_t)ai * bi;
    return ac_sat16(((int64_t)x + (1 << 14)) >> 15);
}
static inline int16_t mul_im(int16_t ar, int16_t ai, int16_t br, int16_t bi)
{
    int32_t x = ac_sat32((int64_t)ac_sat32(2 * (int64_t)ar * bi) + ac_sat32(2 * (int64_t)ai * br));
    return ac_sat16(((int64_t)x + (1 << 15)) >> 16);
}

#if AC_NEON
static inline void mul8(int16x8_t ar, int16x8_t ai, int16x8_t br, int16x8_t bi, int16x8_t *cr,
                        int16x8_t *ci)
{
    int32x4_t rl = vmlsl_s16(vmull_s16(vget_low_s16(ar), vget_low_s16(br)), vget_low_s16(ai),
                             vget_low_s16(bi));
    int32x4_t rh = vmlsl_high_s16(vmull_high_s16(ar, br), ai, bi);
    int32x4_t il = vqdmlal_s16(vqdmull_s16(vget_low_s16(ar), vget_low_s16(bi)), vget_low_s16(ai),
                               vget_low_s16(br));
    int32x4_t ih = vqdmlal_high_s16(vqdmull_high_s16(ar, bi), ai, br);
    *cr = vqrshrn_high_n_s32(vqrshrn_n_s32(rl, 15), rh, 15);
    *ci = vqrshrn_high_n_s32(vqrshrn_n_s32(il, 16), ih, 16);
}
#endif

armral_status armral_cmplx_vecmul_i16(uint32_t n, const armral_cmplx_int16_t *a,
                                      const armral_cmplx_int16_t *b, armral_cmplx_int16_t *c)
{
    AC_TP_USE(AC_TP_ALL, cpudsp_armral_cmplx_vecmul_i16(n, a, b, c));
    uint32_t i = 0;
#if AC_NEON
    for (; i + 8 <= n; i += 8) {
        int16x8x2_t va = vld2q_s16((const int16_t *)(a + i)), vb = vld2q_s16((const int16_t *)(b + i));
        int16x8x2_t vc;
        mul8(va.val[0], va.val[1], vb.val[0], vb.val[1], &vc.val[0], &vc.val[1]);
        vst2q_s16((int16_t *)(c + i), vc);
    }
#endif
    for (; i < n; i++) {
        armral_cmplx_int16_t x = a[i], y = b[i];
        c[i].re = mul_re(x.re, x.im, y.re, y.im);
        c[i].im = mul_im(x.re, x.im, y.re, y.im);
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecmul_i16_2(uint32_t n, const int16_t *a_re, const int16_t *a_im,
                                        const int16_t *b_re, const int16_t *b_im, int16_t *c_re,
                                        int16_t *c_im)
{
    uint32_t i = 0;
#if AC_NEON
    for (; i + 8 <= n; i += 8) {
        int16x8_t cr, ci;
        mul8(vld1q_s16(a_re + i), vld1q_s16(a_im + i), vld1q_s16(b_re + i), vld1q_s16(b_im + i),
             &cr, &ci);
        vst1q_s16(c_re + i, cr);
        vst1q_s16(c_im + i, ci);
    }
#endif
    for (; i < n; i++) {
        int16_t ar = a_re[i], ai = a_im[i], br = b_re[i], bi = b_im[i];
        c_re[i] = mul_re(ar, ai, br, bi);
        c_im[i] = mul_im(ar, ai, br, bi);
    }
    return ARMRAL_SUCCESS;
}

/* ---- float vecmul ---- */
armral_status armral_cmplx_vecmul_f32(uint32_t n, const armral_cmplx_f32_t *a,
                                      const armral_cmplx_f32_t *b, armral_cmplx_f32_t *c)
{
    AC_TP_USE(AC_TP_ALL, cpudsp_armral_cmplx_vecmul_f32(n, a, b, c));
    uint32_t i = 0;
#if AC_NEON
    for (; i + 4 <= n; i += 4) {
        float32x4x2_t x = vld2q_f32((const float *)(a + i)), y = vld2q_f32((const float *)(b + i)), z;
        z.val[0] = vfmsq_f32(vmulq_f32(x.val[0], y.val[0]), x.val[1], y.val[1]);
        z.val[1] = vfmaq_f32(vmulq_f32(x.val[0], y.val[1]), x.val[1], y.val[0]);
        vst2q_f32((float *)(c + i), z);
    }
#endif
    for (; i < n; i++) {
        float ar = a[i].re, ai = a[i].im, br = b[i].re, bi = b[i].im;
        c[i].re = ar * br - ai * bi;
        c[i].im = ar * bi + ai * br;
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecmul_f32_2(uint32_t n, const float32_t *a_re, const float32_t *a_im,
                                        const float32_t *b_re, const float32_t *b_im,
                                        float32_t *c_re, float32_t *c_im)
{
    uint32_t i = 0;
#if AC_NEON
    for (; i + 4 <= n; i += 4) {
        float32x4_t ar = vld1q_f32(a_re + i), ai = vld1q_f32(a_im + i);
        float32x4_t br = vld1q_f32(b_re + i), bi = vld1q_f32(b_im + i);
        vst1q_f32(c_re + i, vfmsq_f32(vmulq_f32(ar, br), ai, bi));
        vst1q_f32(c_im + i, vfmaq_f32(vmulq_f32(ar, bi), ai, br));
    }
#endif
    for (; i < n; i++) {
        float ar = a_re[i], ai = a_im[i], br = b_re[i], bi = b_im[i];
        c_re[i] = ar * br - ai * bi;
        c_im[i] = ar * bi + ai * br;
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecmul_f16(uint32_t n, const armral_cmplx_f16_t *a,
                                      const armral_cmplx_f16_t *b, armral_cmplx_f16_t *c)
{
    uint32_t i = 0;
#if AC_NEON
    for (; i + 4 <= n; i += 4) {
        float16x4x2_t x = vld2_f16((const __fp16 *)(a + i)), y = vld2_f16((const __fp16 *)(b + i));
        float32x4_t ar = vcvt_f32_f16(x.val[0]), ai = vcvt_f32_f16(x.val[1]);
        float32x4_t br = vcvt_f32_f16(y.val[0]), bi = vcvt_f32_f16(y.val[1]);
        float16x4x2_t z;
        z.val[0] = vcvt_f16_f32(vfmsq_f32(vmulq_f32(ar, br), ai, bi));
        z.val[1] = vcvt_f16_f32(vfmaq_f32(vmulq_f32(ar, bi), ai, br));
        vst2_f16((__fp16 *)(c + i), z);
    }
#endif
    for (; i < n; i++) {
        float ar = ac_h2f(a[i].re), ai = ac_h2f(a[i].im), br = ac_h2f(b[i].re), bi = ac_h2f(b[i].im);
        c[i].re = ac_f2h(ar * br - ai * bi);
        c[i].im = ac_f2h(ar * bi + ai * br);
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecmul_f16_2(uint32_t n, const armral_half *a_re, const armral_half *a_im,
                                        const armral_half *b_re, const armral_half *b_im,
                                        armral_half *c_re, armral_half *c_im)
{
    uint32_t i = 0;
#if AC_NEON
    for (; i + 4 <= n; i += 4) {
        float32x4_t ar = vcvt_f32_f16(vld1_f16((const __fp16 *)a_re + i));
        float32x4_t ai = vcvt_f32_f16(vld1_f16((const __fp16 *)a_im + i));
        float32x4_t br = vcvt_f32_f16(vld1_f16((const __fp16 *)b_re + i));
        float32x4_t bi = vcvt_f32_f16(vld1_f16((const __fp16 *)b_im + i));
        vst1_f16((__fp16 *)c_re + i, vcvt_f16_f32(vfmsq_f32(vmulq_f32(ar, br), ai, bi)));
        vst1_f16((__fp16 *)c_im + i, vcvt_f16_f32(vfmaq_f32(vmulq_f32(ar, bi), ai, br)));
    }
#endif
    for (; i < n; i++) {
        float ar = ac_h2f(a_re[i]), ai = ac_h2f(a_im[i]), br = ac_h2f(b_re[i]), bi = ac_h2f(b_im[i]);
        c_re[i] = ac_f2h(ar * br - ai * bi);
        c_im[i] = ac_f2h(ar * bi + ai * br);
    }
    return ARMRAL_SUCCESS;
}

/* ---- float dot products ---- */
armral_status armral_cmplx_vecdot_f32(uint32_t n, const armral_cmplx_f32_t *a,
                                      const armral_cmplx_f32_t *b, armral_cmplx_f32_t *c)
{
    AC_TP_USE(AC_TP_A55, cpudsp_armral_cmplx_vecdot_f32(n, a, b, c));
    uint32_t i = 0;
    float sr = 0, si = 0;
#if AC_NEON
    float32x4_t r0 = vdupq_n_f32(0), r1 = r0, i0 = r0, i1 = r0;
    for (; i + 8 <= n; i += 8) {
        float32x4x2_t x0 = vld2q_f32((const float *)(a + i)), y0 = vld2q_f32((const float *)(b + i));
        float32x4x2_t x1 = vld2q_f32((const float *)(a + i + 4)), y1 = vld2q_f32((const float *)(b + i + 4));
        r0 = vfmaq_f32(r0, x0.val[0], y0.val[0]);
        r1 = vfmaq_f32(r1, x1.val[0], y1.val[0]);
        i0 = vfmaq_f32(i0, x0.val[0], y0.val[1]);
        i1 = vfmaq_f32(i1, x1.val[0], y1.val[1]);
        r0 = vfmsq_f32(r0, x0.val[1], y0.val[1]);
        r1 = vfmsq_f32(r1, x1.val[1], y1.val[1]);
        i0 = vfmaq_f32(i0, x0.val[1], y0.val[0]);
        i1 = vfmaq_f32(i1, x1.val[1], y1.val[0]);
    }
    sr = vaddvq_f32(vaddq_f32(r0, r1));
    si = vaddvq_f32(vaddq_f32(i0, i1));
#endif
    for (; i < n; i++) {
        sr += a[i].re * b[i].re - a[i].im * b[i].im;
        si += a[i].re * b[i].im + a[i].im * b[i].re;
    }
    c->re = sr;
    c->im = si;
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecdot_f32_2(uint32_t n, const float32_t *a_re, const float32_t *a_im,
                                        const float32_t *b_re, const float32_t *b_im,
                                        float32_t *c_re, float32_t *c_im)
{
    uint32_t i = 0;
    float sr = 0, si = 0;
#if AC_NEON
    float32x4_t r0 = vdupq_n_f32(0), r1 = r0, i0 = r0, i1 = r0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t ar0 = vld1q_f32(a_re + i), ar1 = vld1q_f32(a_re + i + 4);
        float32x4_t ai0 = vld1q_f32(a_im + i), ai1 = vld1q_f32(a_im + i + 4);
        float32x4_t br0 = vld1q_f32(b_re + i), br1 = vld1q_f32(b_re + i + 4);
        float32x4_t bi0 = vld1q_f32(b_im + i), bi1 = vld1q_f32(b_im + i + 4);
        r0 = vfmaq_f32(r0, ar0, br0);
        r1 = vfmaq_f32(r1, ar1, br1);
        i0 = vfmaq_f32(i0, ar0, bi0);
        i1 = vfmaq_f32(i1, ar1, bi1);
        r0 = vfmsq_f32(r0, ai0, bi0);
        r1 = vfmsq_f32(r1, ai1, bi1);
        i0 = vfmaq_f32(i0, ai0, br0);
        i1 = vfmaq_f32(i1, ai1, br1);
    }
    sr = vaddvq_f32(vaddq_f32(r0, r1));
    si = vaddvq_f32(vaddq_f32(i0, i1));
#endif
    for (; i < n; i++) {
        sr += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        si += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
    *c_re = sr;
    *c_im = si;
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecdot_f16(uint32_t n, const armral_cmplx_f16_t *a,
                                      const armral_cmplx_f16_t *b, armral_cmplx_f16_t *dst)
{
    uint32_t i = 0;
    float sr = 0, si = 0;
#if AC_NEON
    float32x4_t r0 = vdupq_n_f32(0), i0 = r0;
    for (; i + 4 <= n; i += 4) {
        float16x4x2_t x = vld2_f16((const __fp16 *)(a + i)), y = vld2_f16((const __fp16 *)(b + i));
        float32x4_t ar = vcvt_f32_f16(x.val[0]), ai = vcvt_f32_f16(x.val[1]);
        float32x4_t br = vcvt_f32_f16(y.val[0]), bi = vcvt_f32_f16(y.val[1]);
        r0 = vfmsq_f32(vfmaq_f32(r0, ar, br), ai, bi);
        i0 = vfmaq_f32(vfmaq_f32(i0, ar, bi), ai, br);
    }
    sr = vaddvq_f32(r0);
    si = vaddvq_f32(i0);
#endif
    for (; i < n; i++) {
        float ar = ac_h2f(a[i].re), ai = ac_h2f(a[i].im), br = ac_h2f(b[i].re), bi = ac_h2f(b[i].im);
        sr += ar * br - ai * bi;
        si += ar * bi + ai * br;
    }
    dst->re = ac_f2h(sr);
    dst->im = ac_f2h(si);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecdot_f16_2(uint32_t n, const armral_half *a_re, const armral_half *a_im,
                                        const armral_half *b_re, const armral_half *b_im,
                                        armral_half *dst_re, armral_half *dst_im)
{
    uint32_t i = 0;
    float sr = 0, si = 0;
#if AC_NEON
    float32x4_t r0 = vdupq_n_f32(0), i0 = r0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t ar = vcvt_f32_f16(vld1_f16((const __fp16 *)a_re + i));
        float32x4_t ai = vcvt_f32_f16(vld1_f16((const __fp16 *)a_im + i));
        float32x4_t br = vcvt_f32_f16(vld1_f16((const __fp16 *)b_re + i));
        float32x4_t bi = vcvt_f32_f16(vld1_f16((const __fp16 *)b_im + i));
        r0 = vfmsq_f32(vfmaq_f32(r0, ar, br), ai, bi);
        i0 = vfmaq_f32(vfmaq_f32(i0, ar, bi), ai, br);
    }
    sr = vaddvq_f32(r0);
    si = vaddvq_f32(i0);
#endif
    for (; i < n; i++) {
        float ar = ac_h2f(a_re[i]), ai = ac_h2f(a_im[i]), br = ac_h2f(b_re[i]), bi = ac_h2f(b_im[i]);
        sr += ar * br - ai * bi;
        si += ar * bi + ai * br;
    }
    *dst_re = ac_f2h(sr);
    *dst_im = ac_f2h(si);
    return ARMRAL_SUCCESS;
}

/* ---- int16 dot products, 64-bit ---- */
static void dot64(uint32_t n, const int16_t *ar, const int16_t *ai, const int16_t *br,
                  const int16_t *bi, int stride, int wrap, int16_t *cr, int16_t *ci)
{
    int64_t sr = 0, si = 0;
    uint32_t i = 0;
#if AC_NEON
    int64x2_t r = vdupq_n_s64(0), im = r;
    if (stride == 2) {
        for (; i + 8 <= n; i += 8) {
            int16x8x2_t x = vld2q_s16(ar + 2 * i), y = vld2q_s16(br + 2 * i);
            int32x4_t rl = vmlsl_s16(vmull_s16(vget_low_s16(x.val[0]), vget_low_s16(y.val[0])),
                                     vget_low_s16(x.val[1]), vget_low_s16(y.val[1]));
            int32x4_t rh = vmlsl_high_s16(vmull_high_s16(x.val[0], y.val[0]), x.val[1], y.val[1]);
            /* re fits in 32 bits; im = 2^31 is possible: add its products apart */
            r = vpadalq_s32(r, rl);
            r = vpadalq_s32(r, rh);
            im = vpadalq_s32(im, vmull_s16(vget_low_s16(x.val[0]), vget_low_s16(y.val[1])));
            im = vpadalq_s32(im, vmull_high_s16(x.val[0], y.val[1]));
            im = vpadalq_s32(im, vmull_s16(vget_low_s16(x.val[1]), vget_low_s16(y.val[0])));
            im = vpadalq_s32(im, vmull_high_s16(x.val[1], y.val[0]));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            int16x8_t xr = vld1q_s16(ar + i), xi = vld1q_s16(ai + i);
            int16x8_t yr = vld1q_s16(br + i), yi = vld1q_s16(bi + i);
            int32x4_t rl = vmlsl_s16(vmull_s16(vget_low_s16(xr), vget_low_s16(yr)), vget_low_s16(xi),
                                     vget_low_s16(yi));
            int32x4_t rh = vmlsl_high_s16(vmull_high_s16(xr, yr), xi, yi);
            r = vpadalq_s32(r, rl);
            r = vpadalq_s32(r, rh);
            im = vpadalq_s32(im, vmull_s16(vget_low_s16(xr), vget_low_s16(yi)));
            im = vpadalq_s32(im, vmull_high_s16(xr, yi));
            im = vpadalq_s32(im, vmull_s16(vget_low_s16(xi), vget_low_s16(yr)));
            im = vpadalq_s32(im, vmull_high_s16(xi, yr));
        }
    }
    sr = vaddvq_s64(r);
    si = vaddvq_s64(im);
#endif
    for (; i < n; i++) {
        int32_t xr = ar[stride * i], xi = ai[stride * i], yr = br[stride * i], yi = bi[stride * i];
        sr += (int64_t)xr * yr - (int64_t)xi * yi;
        si += (int64_t)xr * yi + (int64_t)xi * yr;
    }
    /* vecdot: ArmRAL narrows to int32 (wrapping) before saturating;
     * mat-vec saturates throughout */
    sr >>= 15;
    si >>= 15;
    if (wrap) {
        sr = (int32_t)(uint32_t)(uint64_t)sr;
        si = (int32_t)(uint32_t)(uint64_t)si;
    }
    *cr = ac_sat16(sr);
    *ci = ac_sat16(si);
}

void ac_dot_i16_sat(uint32_t n, const armral_cmplx_int16_t *a, const armral_cmplx_int16_t *b,
                    armral_cmplx_int16_t *c)
{
    dot64(n, &a->re, &a->im, &b->re, &b->im, 2, 0, &c->re, &c->im);
}

armral_status armral_cmplx_vecdot_i16(uint32_t n, const armral_cmplx_int16_t *a,
                                      const armral_cmplx_int16_t *b, armral_cmplx_int16_t *c)
{
    dot64(n, &a->re, &a->im, &b->re, &b->im, 2, 1, &c->re, &c->im);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecdot_i16_2(uint32_t n, const int16_t *a_re, const int16_t *a_im,
                                        const int16_t *b_re, const int16_t *b_im, int16_t *c_re,
                                        int16_t *c_im)
{
    dot64(n, a_re, a_im, b_re, b_im, 1, 1, c_re, c_im);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecdot_i16_sme(uint32_t n, const armral_cmplx_int16_t *a,
                                          const armral_cmplx_int16_t *b, armral_cmplx_int16_t *c)
{
    (void)n; (void)a; (void)b; (void)c;
    return ARMRAL_SME_NOT_ENABLED;
}

/* ---- int16 dot products, Q31 saturating (ArmRAL lane order) ---- */
static inline int32_t qadd(int32_t a, int64_t b) { return ac_sat32((int64_t)a + b); }
static inline int32_t qdm(int16_t a, int16_t b) { return ac_sat32(2 * (int64_t)a * b); }

static void dot32(uint32_t n, const int16_t *ar, const int16_t *ai, const int16_t *br,
                  const int16_t *bi, int stride, int16_t *cr, int16_t *ci)
{
    int32_t rl[4] = {0}, rh[4] = {0}, il[4] = {0}, ih[4] = {0};
    uint32_t i = 0;
#if AC_NEON
    int32x4_t vrl = vdupq_n_s32(0), vrh = vrl, vil = vrl, vih = vrl;
    for (; i + 8 <= n; i += 8) {
        int16x8_t xr, xi, yr, yi;
        if (stride == 2) {
            int16x8x2_t x = vld2q_s16(ar + 2 * i), y = vld2q_s16(br + 2 * i);
            xr = x.val[0]; xi = x.val[1]; yr = y.val[0]; yi = y.val[1];
        } else {
            xr = vld1q_s16(ar + i); xi = vld1q_s16(ai + i);
            yr = vld1q_s16(br + i); yi = vld1q_s16(bi + i);
        }
        vrh = vqdmlal_high_s16(vrh, xr, yr);
        vrl = vqdmlal_s16(vrl, vget_low_s16(xr), vget_low_s16(yr));
        vrh = vqdmlsl_high_s16(vrh, xi, yi);
        vrl = vqdmlsl_s16(vrl, vget_low_s16(xi), vget_low_s16(yi));
        vih = vqdmlal_high_s16(vih, xi, yr);
        vil = vqdmlal_s16(vil, vget_low_s16(xi), vget_low_s16(yr));
        vih = vqdmlal_high_s16(vih, xr, yi);
        vil = vqdmlal_s16(vil, vget_low_s16(xr), vget_low_s16(yi));
    }
    vst1q_s32(rl, vrl); vst1q_s32(rh, vrh); vst1q_s32(il, vil); vst1q_s32(ih, vih);
#else
    for (; i + 8 <= n; i += 8)
        for (int h = 0; h < 2; h++)
            for (int l = 0; l < 4; l++) {
                uint32_t j = (i + 4 * h + l) * stride;
                int32_t *R = h ? &rh[l] : &rl[l], *I = h ? &ih[l] : &il[l];
                *R = qadd(*R, qdm(ar[j], br[j]));
                *R = qadd(*R, -(int64_t)qdm(ai[j], bi[j]));
                *I = qadd(*I, qdm(ai[j], br[j]));
                *I = qadd(*I, qdm(ar[j], bi[j]));
            }
#endif
    int32_t sr = 0, si = 0;
    for (int l = 0; l < 4; l++) {
        int32_t r = (int32_t)(((int64_t)rh[l] + rl[l]) >> 1), m = (int32_t)(((int64_t)ih[l] + il[l]) >> 1);
        sr = l ? qadd(sr, r) : r;
        si = l ? qadd(si, m) : m;
    }
    for (; i < n; i++) {
        uint32_t j = i * stride;
        int32_t xr = ar[j], xi = ai[j], yr = br[j], yi = bi[j];
        sr = qadd(sr, xr * yr);
        si = qadd(si, xr * yi);
        sr = qadd(sr, -(int64_t)(xi * yi));
        si = qadd(si, xi * yr);
    }
    *cr = ac_sat16(sr >> 16);
    *ci = ac_sat16(si >> 16);
}

armral_status armral_cmplx_vecdot_i16_32bit(uint32_t n, const armral_cmplx_int16_t *a,
                                            const armral_cmplx_int16_t *b, armral_cmplx_int16_t *c)
{
    AC_TP_USE(AC_TP_ALL, cpudsp_armral_cmplx_vecdot_i16_32bit(n, a, b, c));
    dot32(n, &a->re, &a->im, &b->re, &b->im, 2, &c->re, &c->im);
    return ARMRAL_SUCCESS;
}

armral_status armral_cmplx_vecdot_i16_2_32bit(uint32_t n, const int16_t *a_re, const int16_t *a_im,
                                              const int16_t *b_re, const int16_t *b_im,
                                              int16_t *c_re, int16_t *c_im)
{
    dot32(n, a_re, a_im, b_re, b_im, 1, c_re, c_im);
    return ARMRAL_SUCCESS;
}
