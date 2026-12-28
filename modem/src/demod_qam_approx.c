/* Approximate square-QAM soft demapper (the _approx entry points).
 *
 * The usual "simplified" max-log demapper: plane 0 takes LLR = f y, plane
 * k >= 1 takes LLR = -f z_k with z_k = |z_{k-1}| - 2^(m-k) d. That is the
 * exact max-log function on the slope-1 segment of each plane (around its
 * decision boundaries) and keeps slope 1 elsewhere, where exact max-log
 * grows with slope 2, 3, ... (ArmRAL and most PHYs use this form). One
 * absolute value, one subtraction and one multiply per plane.
 *
 * Same scale and conventions as the exact demapper (4 x natural LLR,
 * absolute, int8 or int16); QPSK and BPSK are exact either way. cs16 input
 * is processed at full scale (Q2.13, no 2z term to overflow); the scalar
 * code is the model, the NEON kernels are bit-identical.
 */
#include <math.h>
#include "modem_internal.h"

#ifdef DSP_MODEM_NEON
#include <arm_neon.h>
#endif

static inline int16_t sat16(int32_t v) { return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v); }
static inline int16_t qsub(int16_t a, int16_t b) { return sat16((int32_t)a - b); }
static inline int16_t qabs(int16_t a) { return a == -32768 ? 32767 : (int16_t)(a < 0 ? -a : a); }
static inline int16_t qrdmulh(int16_t a, int16_t b) { return sat16((int32_t)(((int64_t)2 * a * b + 32768) >> 16)); }
static inline int16_t qshl(int16_t a, int e) { return sat16((int32_t)a * (1 << e)); }

static inline int8_t out8(int16_t g, int16_t M, int e)
{
    int16_t v = qrdmulh(qshl(g, e), M);
    v = v > 127 ? 127 : v;
    return (int8_t)(v < -127 ? -127 : v);
}

static inline int16_t out16(int16_t g, int16_t M, int e)
{
    int16_t v = qshl(qrdmulh(g, M), e);
    return v < -32767 ? -32767 : v;
}

/* fold thresholds at full scale: C[k] = 2^(m-k) d in Q2.13 */
static void approx_c(int m, int16_t *C)
{
    for (int k = 1; k < m; k++)
        C[k] = (int16_t)lrint((1 << (m - k)) * (double)dsp_qam_d[m] * 8192);
}

void dsp_qam_approx_sym16(int m, const int16_t *C, const dsp_cs16_t *x, struct qscale sc, void *llr, size_t k,
                          int o16)
{
    int16_t z[2] = {x->re, x->im};
    for (int pl = 0; pl < m; pl++) {
        if (pl)
            for (int c = 0; c < 2; c++)
                z[c] = qsub(qabs(z[c]), C[pl]);
        int16_t M = pl ? (int16_t)-sc.M : sc.M;
        for (int c = 0; c < 2; c++) {
            size_t idx = k * 2 * m + 2 * pl + c;
            if (o16)
                ((int16_t *)llr)[idx] = out16(z[c], M, sc.e);
            else
                ((int8_t *)llr)[idx] = out8(z[c], M, sc.e);
        }
    }
}

static inline void store_f(void *llr, size_t idx, float v, int o16)
{
    float r = rintf(v);
    if (o16)
        ((int16_t *)llr)[idx] = (int16_t)(r > 32767 ? 32767 : r < -32767 ? -32767 : r);
    else
        ((int8_t *)llr)[idx] = (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r);
}

#ifdef DSP_MODEM_NEON
static inline void scale_vec(const float *sinr, float c, int16x8_t *M, int16x8_t *E)
{
    float32x4_t f = vmaxq_f32(vmulq_n_f32(vld1q_f32(sinr), c), vdupq_n_f32(0));
    int32x4_t ex = vsubq_s32(vshrq_n_s32(vreinterpretq_s32_f32(f), 23), vdupq_n_s32(126));
    ex = vminq_s32(vmaxq_s32(ex, vdupq_n_s32(0)), vdupq_n_s32(16));
    float32x4_t pw = vreinterpretq_f32_s32(vshlq_n_s32(vsubq_s32(vdupq_n_s32(142), ex), 23));
    int32x4_t mm = vminq_s32(vcvtnq_s32_f32(vmulq_f32(f, pw)), vdupq_n_s32(32767));
    int16x4_t m4 = vmovn_s32(mm), e4 = vmovn_s32(ex);
    *M = vcombine_s16(vzip1_s16(m4, m4), vzip2_s16(m4, m4));
    *E = vcombine_s16(vzip1_s16(e4, e4), vzip2_s16(e4, e4));
}

static inline void st_planes8(int8_t *o, int m, const int8x16_t *P)
{
    switch (m) {
    case 2: { uint16x8x2_t t = {{vreinterpretq_u16_s8(P[0]), vreinterpretq_u16_s8(P[1])}};
              vst2q_u16((uint16_t *)o, t); break; }
    case 3: { uint16x8x3_t t = {{vreinterpretq_u16_s8(P[0]), vreinterpretq_u16_s8(P[1]),
                                 vreinterpretq_u16_s8(P[2])}};
              vst3q_u16((uint16_t *)o, t); break; }
    default: { uint16x8x4_t t = {{vreinterpretq_u16_s8(P[0]), vreinterpretq_u16_s8(P[1]),
                                  vreinterpretq_u16_s8(P[2]), vreinterpretq_u16_s8(P[3])}};
               vst4q_u16((uint16_t *)o, t); break; }
    }
}

static inline void st_planes16(int16_t *o, int m, const int16x8_t *P /* [m][2] */)
{
    for (int h = 0; h < 2; h++, o += 8 * m) {
        switch (m) {
        case 2: { uint32x4x2_t t = {{vreinterpretq_u32_s16(P[h]), vreinterpretq_u32_s16(P[2 + h])}};
                  vst2q_u32((uint32_t *)o, t); break; }
        case 3: { uint32x4x3_t t = {{vreinterpretq_u32_s16(P[h]), vreinterpretq_u32_s16(P[2 + h]),
                                     vreinterpretq_u32_s16(P[4 + h])}};
                  vst3q_u32((uint32_t *)o, t); break; }
        default: { uint32x4x4_t t = {{vreinterpretq_u32_s16(P[h]), vreinterpretq_u32_s16(P[2 + h]),
                                      vreinterpretq_u32_s16(P[4 + h]), vreinterpretq_u32_s16(P[6 + h])}};
                   vst4q_u32((uint32_t *)o, t); break; }
        }
    }
}

static inline __attribute__((always_inline)) void
approx_neon16(const int16_t *C, const dsp_cs16_t *restrict x, size_t n, struct qscale sc, const float *sinr,
              float fq, void *restrict llr, int o16, const int m, const int persym, const int U)
{
    int16x8_t Mv = vdupq_n_s16(sc.M), Ev = vdupq_n_s16(sc.e);
    const int shl = persym || sc.e;
    KLOOP8(U,
        int16x8_t M2[2] = {Mv, Mv}, E2[2] = {Ev, Ev};
        if (persym) {
            scale_vec(sinr + k, fq, &M2[0], &E2[0]);
            scale_vec(sinr + k + 4, fq, &M2[1], &E2[1]);
        }
        int16x8_t z[2] = {vld1q_s16((const int16_t *)(x + k)), vld1q_s16((const int16_t *)(x + k + 4))};
        int8x16_t P8[4];
        int16x8_t P16[8];
        _Pragma("GCC unroll 8")
        for (int pl = 0; pl < m; pl++) {
            int16x8_t r[2];
            _Pragma("GCC unroll 2")
            for (int h = 0; h < 2; h++) {
                if (pl)
                    z[h] = vqsubq_s16(vqabsq_s16(z[h]), vdupq_n_s16(C[pl]));
                int16x8_t Mh = pl ? vnegq_s16(M2[h]) : M2[h];
                int16x8_t g = z[h];
                if (o16) {
                    g = vqrdmulhq_s16(g, Mh);
                    if (shl)
                        g = vqshlq_s16(g, E2[h]);
                    r[h] = vmaxq_s16(g, vdupq_n_s16(-32767));
                } else {
                    if (shl)
                        g = vqshlq_s16(g, E2[h]);
                    r[h] = vqrdmulhq_s16(g, Mh);
                }
            }
            if (o16) {
                P16[2 * pl] = r[0];
                P16[2 * pl + 1] = r[1];
            } else {
                P8[pl] = vmaxq_s8(vqmovn_high_s16(vqmovn_s16(r[0]), r[1]), vdupq_n_s8(-127));
            }
        }
        if (o16)
            st_planes16((int16_t *)llr + k * 2 * m, m, P16);
        else
            st_planes8((int8_t *)llr + k * 2 * m, m, P8);
        );
}

static inline __attribute__((always_inline)) void
approx_neonf(const float *Cf, const dsp_cf32_t *restrict x, size_t n, float f, const float *sinr, float fc,
             void *restrict llr, int o16, const int m, const int persym)
{
    KLOOP8(2,
        float32x4_t F[4];
        if (persym) {
            float32x4_t s0 = vmulq_n_f32(vld1q_f32(sinr + k), fc), s1 = vmulq_n_f32(vld1q_f32(sinr + k + 4), fc);
            F[0] = vzip1q_f32(s0, s0); F[1] = vzip2q_f32(s0, s0);
            F[2] = vzip1q_f32(s1, s1); F[3] = vzip2q_f32(s1, s1);
        } else {
            F[0] = F[1] = F[2] = F[3] = vdupq_n_f32(f);
        }
        float32x4_t z[4];
        for (int h = 0; h < 4; h++)
            z[h] = vld1q_f32((const float *)(x + k + 2 * h));
        int8x16_t P8[4];
        int16x8_t P16[8];
        _Pragma("GCC unroll 8")
        for (int pl = 0; pl < m; pl++) {
            int32x4_t r[4];
            for (int h = 0; h < 4; h++) {
                if (pl)
                    z[h] = vsubq_f32(vabsq_f32(z[h]), vdupq_n_f32(Cf[pl]));
                float32x4_t v = vmulq_f32(z[h], F[h]);
                r[h] = vcvtnq_s32_f32(pl ? vnegq_f32(v) : v);
            }
            int16x8_t a = vqmovn_high_s32(vqmovn_s32(r[0]), r[1]);
            int16x8_t b = vqmovn_high_s32(vqmovn_s32(r[2]), r[3]);
            if (o16) {
                P16[2 * pl] = vmaxq_s16(a, vdupq_n_s16(-32767));
                P16[2 * pl + 1] = vmaxq_s16(b, vdupq_n_s16(-32767));
            } else {
                P8[pl] = vmaxq_s8(vqmovn_high_s16(vqmovn_s16(a), b), vdupq_n_s8(-127));
            }
        }
        if (o16)
            st_planes16((int16_t *)llr + k * 2 * m, m, P16);
        else
            st_planes8((int8_t *)llr + k * 2 * m, m, P8);
        );
}

#define AP16(O16, PS)                                                                  \
    switch (m) {                                                                       \
    case 2: approx_neon16(C, x, n, sc, sinr, fq, llr, O16, 2, PS, 4); break;           \
    case 3: approx_neon16(C, x, n, sc, sinr, fq, llr, O16, 3, PS, 2); break;           \
    case 4: approx_neon16(C, x, n, sc, sinr, fq, llr, O16, 4, PS, 2); break;           \
    default: break;   /* 1024QAM: scalar */                                     \
    }
#define APF(O16, PS)                                                                   \
    switch (m) {                                                                       \
    case 2: approx_neonf(Cf, x, n, f, sinr, fc, llr, O16, 2, PS); break;               \
    case 3: approx_neonf(Cf, x, n, f, sinr, fc, llr, O16, 3, PS); break;               \
    case 4: approx_neonf(Cf, x, n, f, sinr, fc, llr, O16, 4, PS); break;               \
    default: break;                                                              \
    }
#endif

void dsp_qam_approx_cs16(const struct dsp_mod *md, const dsp_cs16_t *x, size_t n, float n0, const float *sinr,
                         void *llr, int o16)
{
    const int m = md->m;
    int16_t C[6] = {0};
    approx_c(m, C);
    const float fq = dsp_qam_d[m] / 512.0f;
    struct qscale sc = dsp_qscale(sinr ? 0 : fq / n0);
    size_t k = 0;
#ifdef DSP_MODEM_NEON
#ifdef DSP_MODEM_A55ASM
    if (!sinr && !o16) {
        size_t done = dsp_qam_a55(m, 0, x, n, sc, C, (int8_t *)llr);
        x += done;
        llr = (int8_t *)llr + done * md->bits;
        n -= done;
    }
#endif
    if (sinr) {
        if (o16) { AP16(1, 1) } else { AP16(0, 1) }
    } else {
        if (o16) { AP16(1, 0) } else { AP16(0, 0) }
    }
    if (m <= 4)
        k = n & ~(size_t)7;
#endif
    for (; k < n; k++) {
        if (sinr)
            sc = dsp_qscale(fq * sinr[k]);
        dsp_qam_approx_sym16(m, C, x + k, sc, llr, k, o16);
    }
}

void dsp_qam_approx_cf32(const struct dsp_mod *md, const dsp_cf32_t *x, size_t n, float n0, const float *sinr,
                         void *llr, int o16)
{
    const int m = md->m;
    float Cf[6] = {0};
    for (int k = 1; k < m; k++)
        Cf[k] = (float)(1 << (m - k)) * dsp_qam_d[m];
    const float fc = 16.0f * dsp_qam_d[m];
    const float f = sinr ? 0 : fc / n0;
    size_t k = 0;
#ifdef DSP_MODEM_NEON
    if (sinr) {
        if (o16) { APF(1, 1) } else { APF(0, 1) }
    } else {
        if (o16) { APF(1, 0) } else { APF(0, 0) }
    }
    if (m <= 4)
        k = n & ~(size_t)7;
#endif
    for (; k < n; k++) {
        float fk = sinr ? fc * sinr[k] : f;
        float z[2] = {x[k].re, x[k].im};
        for (int pl = 0; pl < m; pl++) {
            for (int c = 0; c < 2; c++) {
                if (pl)
                    z[c] = fabsf(z[c]) - Cf[pl];
                float v = z[c] * fk;
                store_f(llr, k * 2 * m + 2 * pl + c, pl ? -v : v, o16);
            }
        }
    }
}
