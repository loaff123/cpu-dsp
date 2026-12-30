/* MIMO solve x = G y per subcarrier (ArmRAL armral_solve_*): y int16 per
 * receive antenna with its own fixed-point format, G float planes (one
 * matrix per num_sc_per_g subcarriers, element (l, a) at plane offset
 * (l * nant + a) * gstride), x int16 in num_fract_bits_x. Strides of y and
 * x count int16 values. The products use ArmRAL's FMA order (re: +yr gr,
 * -yi gi; im: +yr gi, +yi gr, antenna by antenna); conversion out
 * truncates toward zero and saturates. */
/* ARMRAL_DEFINES: armral_solve_2x2_f32 armral_solve_2x4_f32 armral_solve_4x4_f32
 * ARMRAL_DEFINES: armral_solve_1x2_f32 armral_solve_1x4_f32 */
#include <math.h>
#include "compat_int.h"

static inline int16_t to_q(float v, float mult)
{
    float x = v * mult;
    if (x != x)
        return 0;
    if (x >= 2147483520.0f)
        return 32767;
    if (x <= -2147483648.0f)
        return -32768;
    return ac_sat16((int32_t)x);
}

static armral_status solve(uint32_t nl, uint32_t na, uint32_t nsc, uint32_t per_g,
                           const armral_cmplx_int16_t *p_y, uint32_t ystride,
                           const armral_fixed_point_index *yfb, const float *gr, const float *gi,
                           uint32_t gstride, armral_cmplx_int16_t *p_x, uint32_t xstride,
                           armral_fixed_point_index xfb)
{
    if (per_g != 1 && per_g != 4 && per_g != 6)
        return ARMRAL_ARGUMENT_ERROR;
    const int16_t *y = (const int16_t *)p_y;
    int16_t *x = (int16_t *)p_x;
    const float mult = (float)(1u << xfb);
    float ys[4];
    for (uint32_t a = 0; a < na; a++)
        ys[a] = 1.0f / (float)(1u << yfb[a]);
    uint32_t sc = 0;
#if AC_NEON
    for (; sc + 4 <= nsc; sc += 4) {
        float32x4_t yr[4], yi[4];
        for (uint32_t a = 0; a < na; a++) {
            int16x4x2_t v = vld2_s16(y + a * ystride + 2 * sc);
            yr[a] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(v.val[0])), ys[a]);
            yi[a] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(v.val[1])), ys[a]);
        }
        if (per_g == 4) {
            /* one G per four subcarriers: scalar loads used by element
             * (64-bit loads pair with the FMAs; LD1R would block ASIMD) */
            const float *pr = gr + sc / 4, *pi = gi + sc / 4;
            float32x4_t ar[4], ai[4];
            /* antenna outer, layers inner: 2 nl independent FMA chains */
            for (uint32_t a = 0; a < na; a++)
                for (uint32_t l = 0; l < nl; l++) {
                    const uint32_t e = (l * na + a) * gstride;
                    float32x2_t g = vset_lane_f32(pi[e], vld1_dup_f32(pr + e), 1);
                    if (a == 0) {
                        ar[l] = vfmsq_lane_f32(vmulq_lane_f32(yr[0], g, 0), yi[0], g, 1);
                        ai[l] = vfmaq_lane_f32(vmulq_lane_f32(yr[0], g, 1), yi[0], g, 0);
                    } else {
                        ar[l] = vfmsq_lane_f32(vfmaq_lane_f32(ar[l], yr[a], g, 0), yi[a], g, 1);
                        ai[l] = vfmaq_lane_f32(vfmaq_lane_f32(ai[l], yr[a], g, 1), yi[a], g, 0);
                    }
                }
            for (uint32_t l = 0; l < nl; l++) {
                int16x4x2_t o = {{vqmovn_s32(vcvtq_s32_f32(vmulq_n_f32(ar[l], mult))),
                                  vqmovn_s32(vcvtq_s32_f32(vmulq_n_f32(ai[l], mult)))}};
                vst2_s16(x + l * xstride + 2 * sc, o);
            }
            continue;
        }
        for (uint32_t l = 0; l < nl; l++) {
            float32x4_t ar = vdupq_n_f32(0), ai = ar;
            for (uint32_t a = 0; a < na; a++) {
                const uint32_t e = (l * na + a) * gstride;
                float32x4_t g_r, g_i;
                if (per_g == 1) {
                    g_r = vld1q_f32(gr + e + sc);
                    g_i = vld1q_f32(gi + e + sc);
                } else if (per_g == 4) {
                    g_r = vdupq_n_f32(gr[e + sc / 4]);
                    g_i = vdupq_n_f32(gi[e + sc / 4]);
                } else {
                    float tr[4], ti[4];
                    for (int k = 0; k < 4; k++) {
                        tr[k] = gr[e + (sc + k) / 6];
                        ti[k] = gi[e + (sc + k) / 6];
                    }
                    g_r = vld1q_f32(tr);
                    g_i = vld1q_f32(ti);
                }
                if (a == 0) {
                    ar = vfmsq_f32(vmulq_f32(yr[0], g_r), yi[0], g_i);
                    ai = vfmaq_f32(vmulq_f32(yr[0], g_i), yi[0], g_r);
                } else {
                    ar = vfmsq_f32(vfmaq_f32(ar, yr[a], g_r), yi[a], g_i);
                    ai = vfmaq_f32(vfmaq_f32(ai, yr[a], g_i), yi[a], g_r);
                }
            }
            int16x4x2_t o = {{vqmovn_s32(vcvtq_s32_f32(vmulq_n_f32(ar, mult))),
                              vqmovn_s32(vcvtq_s32_f32(vmulq_n_f32(ai, mult)))}};
            vst2_s16(x + l * xstride + 2 * sc, o);
        }
    }
#endif
    for (; sc < nsc; sc++) {
        const uint32_t gidx = sc / per_g;
        float yr[4], yi[4];
        for (uint32_t a = 0; a < na; a++) {
            yr[a] = (float)y[a * ystride + 2 * sc] * ys[a];
            yi[a] = (float)y[a * ystride + 2 * sc + 1] * ys[a];
        }
        for (uint32_t l = 0; l < nl; l++) {
            float ar = 0, ai = 0;
            for (uint32_t a = 0; a < na; a++) {
                const uint32_t e = (l * na + a) * gstride + gidx;
                float g_r = gr[e], g_i = gi[e];
                if (a == 0) {
                    ar = __builtin_fmaf(-yi[0], g_i, yr[0] * g_r);
                    ai = __builtin_fmaf(yi[0], g_r, yr[0] * g_i);
                } else {
                    ar = __builtin_fmaf(-yi[a], g_i, __builtin_fmaf(yr[a], g_r, ar));
                    ai = __builtin_fmaf(yi[a], g_r, __builtin_fmaf(yr[a], g_i, ai));
                }
            }
            x[l * xstride + 2 * sc] = to_q(ar, mult);
            x[l * xstride + 2 * sc + 1] = to_q(ai, mult);
        }
    }
    return ARMRAL_SUCCESS;
}

#define SOLVE(NL, NA)                                                                          \
    armral_status armral_solve_##NL##x##NA##_f32(                                              \
        uint32_t num_sub_carrier, uint32_t num_sc_per_g, const armral_cmplx_int16_t *p_y,     \
        uint32_t p_ystride, const armral_fixed_point_index *p_y_num_fract_bits,                \
        const float32_t *p_g_real, const float32_t *p_g_imag, uint32_t p_gstride,              \
        armral_cmplx_int16_t *p_x, uint32_t p_xstride, armral_fixed_point_index num_fract_bits_x) \
    {                                                                                          \
        AC_TP_USE(NL == 4 && NA == 4 && num_sc_per_g == 4,                                     \
                  cpudsp_armral_solve_4x4_f32(num_sub_carrier, num_sc_per_g, p_y, p_ystride,     \
                                              p_y_num_fract_bits, p_g_real, p_g_imag, p_gstride, \
                                              p_x, p_xstride, num_fract_bits_x));                \
        return solve(NL, NA, num_sub_carrier, num_sc_per_g, p_y, p_ystride, p_y_num_fract_bits, \
                     p_g_real, p_g_imag, p_gstride, p_x, p_xstride, num_fract_bits_x);         \
    }
SOLVE(2, 2)
SOLVE(2, 4)
SOLVE(4, 4)

#define SOLVE1(NA)                                                                             \
    armral_status armral_solve_1x##NA##_f32(                                                   \
        uint32_t num_sub_carrier, uint32_t num_sc_per_g, const armral_cmplx_int16_t *p_y,     \
        uint32_t p_ystride, const armral_fixed_point_index *p_y_num_fract_bits,                \
        const float32_t *p_g_real, const float32_t *p_g_imag, uint32_t p_gstride,              \
        armral_cmplx_int16_t *p_x, armral_fixed_point_index num_fract_bits_x)                  \
    {                                                                                          \
        return solve(1, NA, num_sub_carrier, num_sc_per_g, p_y, p_ystride, p_y_num_fract_bits,  \
                     p_g_real, p_g_imag, p_gstride, p_x, 0, num_fract_bits_x);                 \
    }
SOLVE1(2)
SOLVE1(4)
