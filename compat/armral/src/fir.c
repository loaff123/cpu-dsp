/* Complex FIR filters y[n] = sum_i b[i] x[n + i] (cf32, cf16, cs16; plain
 * and decimating by two: y[k] = sum_i b[i] x[2k + i], size / 2 outputs).
 *
 * cs16 follows ArmRAL's arithmetic: the plain filter accumulates
 * saturating doubled products (re: +xr br, -xi bi; im: +xr bi, +xi br,
 * tap by tap) and rounds by 2^16; the decimating filter accumulates plain
 * products in wrapping int32 and truncates by 2^16, i.e. its output is
 * scaled by 1/2 relative to the plain one, as in ArmRAL. cf16 computes in
 * float32 and rounds once. */
#include "compat_int.h"
#ifdef ARMRAL_COMPAT_HAVE_DSP_FILTER
#include "dsp/filter.h"
#endif

static void fir_f32(uint32_t nout, uint32_t step, uint32_t taps, const armral_cmplx_f32_t *x,
                    const armral_cmplx_f32_t *b, armral_cmplx_f32_t *y)
{
    uint32_t n = 0;
#if AC_NEON
    if (step == 1)
        for (; n + 8 <= nout; n += 8) {
            float32x4_t r0 = vdupq_n_f32(0), i0 = r0, r1 = r0, i1 = r0;
            for (uint32_t t = 0; t < taps; t++) {
                float32x4x2_t v0 = vld2q_f32((const float *)(x + n + t));
                float32x4x2_t v1 = vld2q_f32((const float *)(x + n + t + 4));
                float br = b[t].re, bi = b[t].im;
                r0 = vfmsq_n_f32(vfmaq_n_f32(r0, v0.val[0], br), v0.val[1], bi);
                i0 = vfmaq_n_f32(vfmaq_n_f32(i0, v0.val[1], br), v0.val[0], bi);
                r1 = vfmsq_n_f32(vfmaq_n_f32(r1, v1.val[0], br), v1.val[1], bi);
                i1 = vfmaq_n_f32(vfmaq_n_f32(i1, v1.val[1], br), v1.val[0], bi);
            }
            vst2q_f32((float *)(y + n), (float32x4x2_t){{r0, i0}});
            vst2q_f32((float *)(y + n + 4), (float32x4x2_t){{r1, i1}});
        }
    else {
        for (; n + 8 <= nout; n += 8) {
            float32x4_t r0 = vdupq_n_f32(0), i0 = r0, r1 = r0, i1 = r0;
            for (uint32_t t = 0; t < taps; t++) {
                float32x4x4_t v = vld4q_f32((const float *)(x + 2 * n + t));
                float32x4x4_t u = vld4q_f32((const float *)(x + 2 * n + 8 + t));
                float br = b[t].re, bi = b[t].im;
                r0 = vfmsq_n_f32(vfmaq_n_f32(r0, v.val[0], br), v.val[1], bi);
                i0 = vfmaq_n_f32(vfmaq_n_f32(i0, v.val[1], br), v.val[0], bi);
                r1 = vfmsq_n_f32(vfmaq_n_f32(r1, u.val[0], br), u.val[1], bi);
                i1 = vfmaq_n_f32(vfmaq_n_f32(i1, u.val[1], br), u.val[0], bi);
            }
            vst2q_f32((float *)(y + n), (float32x4x2_t){{r0, i0}});
            vst2q_f32((float *)(y + n + 4), (float32x4x2_t){{r1, i1}});
        }
        for (; n + 4 <= nout; n += 4) {
            float32x4_t r0 = vdupq_n_f32(0), i0 = r0;
            for (uint32_t t = 0; t < taps; t++) {
                /* x[2n + t], x[2n + 2 + t], ...: every second complex value */
                float32x4x4_t v = vld4q_f32((const float *)(x + 2 * n + t));
                float br = b[t].re, bi = b[t].im;
                r0 = vfmsq_n_f32(vfmaq_n_f32(r0, v.val[0], br), v.val[1], bi);
                i0 = vfmaq_n_f32(vfmaq_n_f32(i0, v.val[1], br), v.val[0], bi);
            }
            vst2q_f32((float *)(y + n), (float32x4x2_t){{r0, i0}});
        }
    }
#endif
    for (; n < nout; n++) {
        float sr = 0, si = 0;
        for (uint32_t t = 0; t < taps; t++) {
            armral_cmplx_f32_t v = x[step * n + t];
            sr += v.re * b[t].re - v.im * b[t].im;
            si += v.re * b[t].im + v.im * b[t].re;
        }
        y[n].re = sr;
        y[n].im = si;
    }
}

armral_status armral_fir_filter_cf32(uint32_t size, uint32_t taps, const armral_cmplx_f32_t *input,
                                     const armral_cmplx_f32_t *coeffs, armral_cmplx_f32_t *output)
{
#ifdef ARMRAL_COMPAT_HAVE_DSP_FILTER
    /* cpu-dsp filter/ streaming FIR, y'[m] = sum_k h[k] x[m - k] with
     * h[k] = b[taps - 1 - k]: ArmRAL's y[n] is y'[n + taps - 1], so the
     * first taps - 1 inputs only fill the history. */
    if (taps >= 1 && taps <= DSP_FILT_FIR_MAX_TAPS && size >= 1) {
        size_t fs = dsp_filt_fir_size(DSP_FILT_CF32_CTAPS, (int)taps);
        uint8_t *mem = ac_scratch(1, fs + 2 * sizeof(float) * 2 * taps + 64);
        if (mem) {
            float *h = (float *)(mem + ((fs + 63) & ~(size_t)63));
            float *junk = h + 2 * taps;
            for (uint32_t k = 0; k < taps; k++) {
                h[2 * k] = coeffs[taps - 1 - k].re;
                h[2 * k + 1] = coeffs[taps - 1 - k].im;
            }
            dsp_filt_fir *f = dsp_filt_fir_init(mem, DSP_FILT_CF32_CTAPS, h, (int)taps);
            if (f) {
                if (taps > 1)
                    dsp_filt_fir_cf32(f, (const float *)input, junk, taps - 1);
                dsp_filt_fir_cf32(f, (const float *)(input + taps - 1), (float *)output, size);
                return ARMRAL_SUCCESS;
            }
        }
    }
#endif
    fir_f32(size, 1, taps, input, coeffs, output);
    return ARMRAL_SUCCESS;
}

armral_status armral_fir_filter_cf32_decimate_2(uint32_t size, uint32_t taps,
                                                const armral_cmplx_f32_t *input,
                                                const armral_cmplx_f32_t *coeffs,
                                                armral_cmplx_f32_t *output)
{
    fir_f32(size / 2, 2, taps, input, coeffs, output);
    return ARMRAL_SUCCESS;
}

static void fir_f16(uint32_t nout, uint32_t step, uint32_t taps, const armral_cmplx_f16_t *x,
                    const armral_cmplx_f16_t *b, armral_cmplx_f16_t *y)
{
    uint32_t n = 0;
#if AC_NEON
    for (; n + 4 <= nout; n += 4) {
        float32x4_t r0 = vdupq_n_f32(0), i0 = r0;
        for (uint32_t t = 0; t < taps; t++) {
            float32x4_t vr, vi;
            if (step == 1) {
                float16x4x2_t v = vld2_f16((const __fp16 *)(x + n + t));
                vr = vcvt_f32_f16(v.val[0]);
                vi = vcvt_f32_f16(v.val[1]);
            } else {
                float16x4x4_t v = vld4_f16((const __fp16 *)(x + 2 * n + t));
                vr = vcvt_f32_f16(v.val[0]);
                vi = vcvt_f32_f16(v.val[1]);
            }
            float br = ac_h2f(b[t].re), bi = ac_h2f(b[t].im);
            r0 = vfmsq_n_f32(vfmaq_n_f32(r0, vr, br), vi, bi);
            i0 = vfmaq_n_f32(vfmaq_n_f32(i0, vi, br), vr, bi);
        }
        float16x4x2_t o = {{vcvt_f16_f32(r0), vcvt_f16_f32(i0)}};
        vst2_f16((__fp16 *)(y + n), o);
    }
#endif
    for (; n < nout; n++) {
        float sr = 0, si = 0;
        for (uint32_t t = 0; t < taps; t++) {
            float vr = ac_h2f(x[step * n + t].re), vi = ac_h2f(x[step * n + t].im);
            float br = ac_h2f(b[t].re), bi = ac_h2f(b[t].im);
            sr += vr * br - vi * bi;
            si += vr * bi + vi * br;
        }
        y[n].re = ac_f2h(sr);
        y[n].im = ac_f2h(si);
    }
}

armral_status armral_fir_filter_cf16(uint32_t size, uint32_t taps, const armral_cmplx_f16_t *input,
                                     const armral_cmplx_f16_t *coeffs, armral_cmplx_f16_t *output)
{
    fir_f16(size, 1, taps, input, coeffs, output);
    return ARMRAL_SUCCESS;
}

armral_status armral_fir_filter_cf16_decimate_2(uint32_t size, uint32_t taps,
                                                const armral_cmplx_f16_t *input,
                                                const armral_cmplx_f16_t *coeffs,
                                                armral_cmplx_f16_t *output)
{
    fir_f16(size / 2, 2, taps, input, coeffs, output);
    return ARMRAL_SUCCESS;
}

static inline int32_t qadd(int32_t a, int64_t b) { return ac_sat32((int64_t)a + b); }

armral_status armral_fir_filter_cs16(uint32_t size, uint32_t taps, const armral_cmplx_int16_t *x,
                                     const armral_cmplx_int16_t *b, armral_cmplx_int16_t *y)
{
    AC_TP_USE(AC_TP_A55, cpudsp_armral_fir_filter_cs16(size, taps, x, b, y));
    uint32_t n = 0;
#if AC_NEON
    for (; n + 16 <= size; n += 16) {
        int32x4_t r0 = vdupq_n_s32(0), r1 = r0, r2 = r0, r3 = r0, i0 = r0, i1 = r0, i2 = r0, i3 = r0;
        uint32_t t = 0;
        /* eight taps per block: three LD2 of the input cover all eight
         * windows (EXT), the taps load as planes and are used by lane;
         * the per-tap order of the saturating sums is unchanged */
        for (; t + 8 <= taps; t += 8) {
            int16x8x2_t p0 = vld2q_s16((const int16_t *)(x + n + t));
            int16x8x2_t p1 = vld2q_s16((const int16_t *)(x + n + t + 8));
            int16x8x2_t p2 = vld2q_s16((const int16_t *)(x + n + t + 16));
            int16x8x2_t bb = vld2q_s16((const int16_t *)(b + t));
#define FIR16_TAP(U)                                                                         \
    do {                                                                                     \
        int16x8_t vr = vextq_s16(p0.val[0], p1.val[0], U), vi = vextq_s16(p0.val[1], p1.val[1], U); \
        int16x8_t ur = vextq_s16(p1.val[0], p2.val[0], U), ui = vextq_s16(p1.val[1], p2.val[1], U); \
        r0 = vqdmlal_laneq_s16(r0, vget_low_s16(vr), bb.val[0], U);                          \
        r1 = vqdmlal_high_laneq_s16(r1, vr, bb.val[0], U);                                   \
        r2 = vqdmlal_laneq_s16(r2, vget_low_s16(ur), bb.val[0], U);                          \
        r3 = vqdmlal_high_laneq_s16(r3, ur, bb.val[0], U);                                   \
        i0 = vqdmlal_laneq_s16(i0, vget_low_s16(vr), bb.val[1], U);                          \
        i1 = vqdmlal_high_laneq_s16(i1, vr, bb.val[1], U);                                   \
        i2 = vqdmlal_laneq_s16(i2, vget_low_s16(ur), bb.val[1], U);                          \
        i3 = vqdmlal_high_laneq_s16(i3, ur, bb.val[1], U);                                   \
        r0 = vqdmlsl_laneq_s16(r0, vget_low_s16(vi), bb.val[1], U);                          \
        r1 = vqdmlsl_high_laneq_s16(r1, vi, bb.val[1], U);                                   \
        r2 = vqdmlsl_laneq_s16(r2, vget_low_s16(ui), bb.val[1], U);                          \
        r3 = vqdmlsl_high_laneq_s16(r3, ui, bb.val[1], U);                                   \
        i0 = vqdmlal_laneq_s16(i0, vget_low_s16(vi), bb.val[0], U);                          \
        i1 = vqdmlal_high_laneq_s16(i1, vi, bb.val[0], U);                                   \
        i2 = vqdmlal_laneq_s16(i2, vget_low_s16(ui), bb.val[0], U);                          \
        i3 = vqdmlal_high_laneq_s16(i3, ui, bb.val[0], U);                                   \
    } while (0)
            FIR16_TAP(0);
            FIR16_TAP(1);
            FIR16_TAP(2);
            FIR16_TAP(3);
            FIR16_TAP(4);
            FIR16_TAP(5);
            FIR16_TAP(6);
            FIR16_TAP(7);
#undef FIR16_TAP
        }
        for (; t < taps; t++) {
            int16x8x2_t v = vld2q_s16((const int16_t *)(x + n + t));
            int16x8x2_t u = vld2q_s16((const int16_t *)(x + n + 8 + t));
            int16_t br = b[t].re, bi = b[t].im;
            r0 = vqdmlal_n_s16(r0, vget_low_s16(v.val[0]), br);
            r1 = vqdmlal_high_n_s16(r1, v.val[0], br);
            r2 = vqdmlal_n_s16(r2, vget_low_s16(u.val[0]), br);
            r3 = vqdmlal_high_n_s16(r3, u.val[0], br);
            i0 = vqdmlal_n_s16(i0, vget_low_s16(v.val[0]), bi);
            i1 = vqdmlal_high_n_s16(i1, v.val[0], bi);
            i2 = vqdmlal_n_s16(i2, vget_low_s16(u.val[0]), bi);
            i3 = vqdmlal_high_n_s16(i3, u.val[0], bi);
            r0 = vqdmlsl_n_s16(r0, vget_low_s16(v.val[1]), bi);
            r1 = vqdmlsl_high_n_s16(r1, v.val[1], bi);
            r2 = vqdmlsl_n_s16(r2, vget_low_s16(u.val[1]), bi);
            r3 = vqdmlsl_high_n_s16(r3, u.val[1], bi);
            i0 = vqdmlal_n_s16(i0, vget_low_s16(v.val[1]), br);
            i1 = vqdmlal_high_n_s16(i1, v.val[1], br);
            i2 = vqdmlal_n_s16(i2, vget_low_s16(u.val[1]), br);
            i3 = vqdmlal_high_n_s16(i3, u.val[1], br);
        }
        vst2q_s16((int16_t *)(y + n), (int16x8x2_t){{vqrshrn_high_n_s32(vqrshrn_n_s32(r0, 16), r1, 16),
                                                     vqrshrn_high_n_s32(vqrshrn_n_s32(i0, 16), i1, 16)}});
        vst2q_s16((int16_t *)(y + n + 8), (int16x8x2_t){{vqrshrn_high_n_s32(vqrshrn_n_s32(r2, 16), r3, 16),
                                                         vqrshrn_high_n_s32(vqrshrn_n_s32(i2, 16), i3, 16)}});
    }
    for (; n + 8 <= size; n += 8) {
        int32x4_t rl = vdupq_n_s32(0), rh = rl, il = rl, ih = rl;
        for (uint32_t t = 0; t < taps; t++) {
            int16x8x2_t v = vld2q_s16((const int16_t *)(x + n + t));
            int16_t br = b[t].re, bi = b[t].im;
            rl = vqdmlsl_n_s16(vqdmlal_n_s16(rl, vget_low_s16(v.val[0]), br), vget_low_s16(v.val[1]), bi);
            il = vqdmlal_n_s16(vqdmlal_n_s16(il, vget_low_s16(v.val[0]), bi), vget_low_s16(v.val[1]), br);
            rh = vqdmlsl_high_n_s16(vqdmlal_high_n_s16(rh, v.val[0], br), v.val[1], bi);
            ih = vqdmlal_high_n_s16(vqdmlal_high_n_s16(ih, v.val[0], bi), v.val[1], br);
        }
        int16x8x2_t o = {{vqrshrn_high_n_s32(vqrshrn_n_s32(rl, 16), rh, 16),
                          vqrshrn_high_n_s32(vqrshrn_n_s32(il, 16), ih, 16)}};
        vst2q_s16((int16_t *)(y + n), o);
    }
#endif
    for (; n < size; n++) {
        int32_t re = 0, im = 0;
        for (uint32_t t = 0; t < taps; t++) {
            armral_cmplx_int16_t v = x[n + t];
            re = qadd(re, 2 * (int64_t)v.re * b[t].re);
            re = qadd(re, -2 * (int64_t)v.im * b[t].im);
            im = qadd(im, 2 * (int64_t)v.re * b[t].im);
            im = qadd(im, 2 * (int64_t)v.im * b[t].re);
        }
        y[n].re = ac_sat16(((int64_t)re + (1 << 15)) >> 16);
        y[n].im = ac_sat16(((int64_t)im + (1 << 15)) >> 16);
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_fir_filter_cs16_decimate_2(uint32_t size, uint32_t taps,
                                                const armral_cmplx_int16_t *x,
                                                const armral_cmplx_int16_t *b,
                                                armral_cmplx_int16_t *y)
{
    const uint32_t nout = size / 2;
    uint32_t n = 0;
#if AC_NEON
    for (; n + 4 <= nout; n += 4) {
        int32x4_t re = vdupq_n_s32(0), im = re;
        for (uint32_t t = 0; t < taps; t++) {
            int16x4x4_t v = vld4_s16((const int16_t *)(x + 2 * n + t));
            int16_t br = b[t].re, bi = b[t].im;
            re = vmlsl_n_s16(vmlal_n_s16(re, v.val[0], br), v.val[1], bi);
            im = vmlal_n_s16(vmlal_n_s16(im, v.val[0], bi), v.val[1], br);
        }
        int16x4x2_t o = {{vqshrn_n_s32(re, 16), vqshrn_n_s32(im, 16)}};
        vst2_s16((int16_t *)(y + n), o);
    }
#endif
    for (; n < nout; n++) {
        uint32_t re = 0, im = 0;
        for (uint32_t t = 0; t < taps; t++) {
            armral_cmplx_int16_t v = x[2 * n + t];
            re += (uint32_t)((int32_t)v.re * b[t].re) - (uint32_t)((int32_t)v.im * b[t].im);
            im += (uint32_t)((int32_t)v.re * b[t].im) + (uint32_t)((int32_t)v.im * b[t].re);
        }
        y[n].re = ac_sat16((int32_t)re >> 16);
        y[n].im = ac_sat16((int32_t)im >> 16);
    }
    return ARMRAL_SUCCESS;
}
