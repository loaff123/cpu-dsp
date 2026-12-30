/* O-RAN block floating point compression (12 complex samples per PRB,
 * shared exponent), 8/9/12/14-bit mantissas, as ArmRAL:
 *   exp = max(0, 16 - min(cls) - w) over the PRB's 24 values (cls: leading
 *   sign bits), mantissa = value >> exp, packed w bits each, MSB first;
 *   decompression: sign-extend, << exp (16-bit wrap).
 * The optional complex scale multiplies with ArmRAL's "combined" rounding
 * (saturating doubled products, truncated to the high half) when
 * compressing and decompressing. */
#include "compat_int.h"
#ifdef ARMRAL_COMPAT_HAVE_DSP_FILTER
#include "dsp/filter.h"
#endif

static inline int cls16(int16_t v)
{
    uint16_t u = (uint16_t)(v ^ (v >> 15));   /* leading sign bits excl. sign */
    return u ? __builtin_clz((uint32_t)u) - 17 : 15;
}

/* (re, im) * scale, truncating (ArmRAL cmplx_mul_combined_re_im) */
static inline void scale_comb(int16_t *re, int16_t *im, const armral_cmplx_int16_t *s)
{
    int32_t r = *re, i = *im;
    int16_t nsi = s->im == -32768 ? 32767 : (int16_t)-s->im;
    int32_t a = ac_sat32((int64_t)ac_sat32(2 * (int64_t)r * s->re) + ac_sat32(2 * (int64_t)i * nsi));
    int32_t b = ac_sat32((int64_t)ac_sat32(2 * (int64_t)i * s->re) + ac_sat32(2 * (int64_t)r * s->im));
    *re = (int16_t)(a >> 16);
    *im = (int16_t)(b >> 16);
}

#ifdef ARMRAL_COMPAT_HAVE_DSP_FILTER
/* cpu-dsp filter/ library (byte-identical to ArmRAL): optional scale first */
static void fh_compress(int mulaw, uint32_t n_prb, const armral_cmplx_int16_t *src, int8_t *dst, int w,
                        const armral_cmplx_int16_t *scale)
{
    const int16_t *in = (const int16_t *)src;
    int16_t buf[24 * 64];
    for (uint32_t p = 0; p < n_prb;) {
        uint32_t np = n_prb - p < 64 ? n_prb - p : 64;
        if (scale) {
            memcpy(buf, src + 12 * p, sizeof(int16_t) * 24 * np);
            for (uint32_t k = 0; k < 12 * np; k++)
                scale_comb(&buf[2 * k], &buf[2 * k + 1], scale);
            in = buf;
        } else {
            in = (const int16_t *)(src + 12 * p);
        }
        uint8_t *o = (uint8_t *)dst + (size_t)p * dsp_fh_prb_bytes(w);
        if (mulaw)
            dsp_fh_mulaw_compress(in, o, np, w);
        else
            dsp_fh_bfp_compress(in, o, np, w);
        p += np;
    }
}

static void fh_decompress(int mulaw, uint32_t n_prb, const int8_t *src, int w, armral_cmplx_int16_t *dst,
                          const armral_cmplx_int16_t *scale)
{
    if (mulaw)
        dsp_fh_mulaw_decompress((const uint8_t *)src, (int16_t *)dst, n_prb, w);
    else
        dsp_fh_bfp_decompress((const uint8_t *)src, (int16_t *)dst, n_prb, w);
    if (!scale)
        return;
    if (!mulaw) {
        for (uint32_t k = 0; k < 12 * n_prb; k++)
            scale_comb(&dst[k].re, &dst[k].im, scale);
        return;
    }
    /* ArmRAL's mu-law decompression scales with rounding (vecmul arithmetic) */
    for (uint32_t k = 0; k < 12 * n_prb; k++) {
        int32_t ar = dst[k].re, ai = dst[k].im, br = scale->re, bi = scale->im;
        int32_t re = ar * br - ai * bi;
        int32_t im = ac_sat32((int64_t)ac_sat32(2 * (int64_t)ar * bi) + ac_sat32(2 * (int64_t)ai * br));
        dst[k].re = ac_sat16(((int64_t)re + (1 << 14)) >> 15);
        dst[k].im = ac_sat16(((int64_t)im + (1 << 15)) >> 16);
    }
}
#endif

static void bf_compress(uint32_t n_prb, const armral_cmplx_int16_t *src, int8_t *dst, uint32_t stride,
                        int w, const armral_cmplx_int16_t *scale)
{
#ifdef ARMRAL_COMPAT_HAVE_DSP_FILTER
    {
        fh_compress(0, n_prb, src, dst, w, scale);
        return;
    }
#endif
    for (uint32_t p = 0; p < n_prb; p++, dst += stride) {
        int16_t v[24];
        memcpy(v, src + 12 * p, sizeof v);
        if (scale)
            for (int k = 0; k < 12; k++)
                scale_comb(&v[2 * k], &v[2 * k + 1], scale);
        int mc = 15;
#if AC_NEON
        int16x8_t a = vld1q_s16(v), b = vld1q_s16(v + 8), c = vld1q_s16(v + 16);
        mc = vminvq_s16(vminq_s16(vminq_s16(vclsq_s16(a), vclsq_s16(b)), vclsq_s16(c)));
#else
        for (int k = 0; k < 24; k++) {
            int l = cls16(v[k]);
            mc = l < mc ? l : mc;
        }
#endif
        int e = 16 - mc - w;
        e = e < 0 ? 0 : e;
        dst[0] = (int8_t)e;
        uint8_t *m = (uint8_t *)dst + 1;
        if (w == 8) {
            for (int k = 0; k < 24; k++)
                m[k] = (uint8_t)(v[k] >> e);
            continue;
        }
        memset(m, 0, (size_t)(24 * w / 8));
        uint32_t bit = 0;
        for (int k = 0; k < 24; k++) {
            uint32_t x = (uint32_t)(uint16_t)(v[k] >> e);
            for (int j = w - 1; j >= 0; j--, bit++)
                if (x >> j & 1)
                    m[bit >> 3] |= (uint8_t)(0x80u >> (bit & 7));
        }
    }
}

static void bf_decompress(uint32_t n_prb, const int8_t *src, uint32_t stride, int w,
                          armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale)
{
#ifdef ARMRAL_COMPAT_HAVE_DSP_FILTER
    {
        fh_decompress(0, n_prb, src, w, dst, scale);
        return;
    }
#endif
    for (uint32_t p = 0; p < n_prb; p++, src += stride) {
        uint16_t e = (uint16_t)(int16_t)src[0];
        const uint8_t *m = (const uint8_t *)src + 1;
        int16_t v[24];
        uint32_t bit = 0;
        for (int k = 0; k < 24; k++) {
            int32_t x;
            if (w == 8) {
                x = (int8_t)m[k];
            } else {
                uint32_t u = 0;
                for (int j = 0; j < w; j++, bit++)
                    u = u << 1 | (uint32_t)((m[bit >> 3] >> (7 - (bit & 7))) & 1);
                x = (int32_t)(u << (32 - w)) >> (32 - w);
            }
            v[k] = e >= 16 ? 0 : (int16_t)(uint16_t)((uint32_t)x << e);
        }
        if (scale)
            for (int k = 0; k < 12; k++)
                scale_comb(&v[2 * k], &v[2 * k + 1], scale);
        memcpy(dst + 12 * p, v, sizeof v);
    }
}

#define BFP(W)                                                                                  \
    armral_status armral_block_float_compr_##W##bit(uint32_t n_prb, const armral_cmplx_int16_t *src, \
                                                   armral_compressed_data_##W##bit *dst,         \
                                                   const armral_cmplx_int16_t *scale)           \
    {                                                                                           \
        bf_compress(n_prb, src, &dst->exp, sizeof *dst, W, scale);                              \
        return ARMRAL_SUCCESS;                                                                  \
    }                                                                                           \
    armral_status armral_block_float_decompr_##W##bit(uint32_t n_prb,                           \
                                                     const armral_compressed_data_##W##bit *src, \
                                                     armral_cmplx_int16_t *dst,                  \
                                                     const armral_cmplx_int16_t *scale)         \
    {                                                                                           \
        bf_decompress(n_prb, &src->exp, sizeof *src, W, dst, scale);                            \
        return ARMRAL_SUCCESS;                                                                  \
    }
/* ARMRAL_DEFINES: armral_block_float_compr_8bit armral_block_float_decompr_8bit */
/* ARMRAL_DEFINES: armral_block_float_compr_9bit armral_block_float_decompr_9bit */
/* ARMRAL_DEFINES: armral_block_float_compr_12bit armral_block_float_decompr_12bit */
/* ARMRAL_DEFINES: armral_block_float_compr_14bit armral_block_float_decompr_14bit */
BFP(8)
BFP(9)
BFP(12)
BFP(14)

/* ---- block scaling (ArmRAL's formulation):
 * 8 bit: s = sat_s8((255 + max|x|) >> 8), inv = 128 / s, m = sat8((x inv + r) >> 8);
 * 9 bit: s = min(ceil(max / 2^9), 127), inv = 64 / s, m = (x inv + r) >> 7;
 * 14 bit: s = min(ceil(max / 2^14), 127), inv = 2 / s, m = (x inv + r) >> 2;
 * r rounds negative values toward zero (2^k - 1 added); s = 0 is stored as
 * 1. Products wrap in 16 bits. Decompression: 8 bit m * 2s, 9 bit m * s,
 * 14 bit (m s + r) >> 5. ---- */
static inline int16_t qabs16(int16_t v) { return v == -32768 ? 32767 : (int16_t)(v < 0 ? -v : v); }

/* m = (x inv + r) >> sh with r rounding negative values toward zero,
 * 16-bit wrapping product; 8 bit saturates */
static void bs_mantissas(const int16_t *v, int inv, int w, int16_t *m)
{
#if AC_NEON
    for (int q = 0; q < 3; q++) {
        int16x8_t x = vld1q_s16(v + 8 * q);
        uint16x8_t prod = vreinterpretq_u16_s16(vmulq_n_s16(x, (int16_t)inv));
        uint16x8_t sg = vreinterpretq_u16_s16(vshrq_n_s16(x, 15));
        int16x8_t t;
        if (w == 8)
            t = vmovl_s8(vqmovn_s16(vshrq_n_s16(vreinterpretq_s16_u16(vsraq_n_u16(prod, sg, 8)), 8)));
        else if (w == 9)
            t = vshrq_n_s16(vreinterpretq_s16_u16(vsraq_n_u16(prod, sg, 9)), 7);
        else
            t = vshrq_n_s16(vreinterpretq_s16_u16(vsraq_n_u16(prod, sg, 14)), 2);
        vst1q_s16(m + 8 * q, t);
    }
#else
    const int sh = w == 8 ? 8 : w == 9 ? 7 : 2;
    for (int k = 0; k < 24; k++) {
        uint16_t prod = (uint16_t)((int32_t)v[k] * inv);
        uint16_t r = v[k] < 0 ? (uint16_t)(0xffffu >> (16 - sh)) : 0;
        int x = (int16_t)(uint16_t)(prod + r) >> sh;
        if (w == 8)
            x = x > 127 ? 127 : x < -128 ? -128 : x;
        m[k] = (int16_t)x;
    }
#endif
}

static void bs_compress(uint32_t n_prb, const armral_cmplx_int16_t *src, int8_t *dst, uint32_t stride,
                        int w, const armral_cmplx_int16_t *scale)
{
    for (uint32_t p = 0; p < n_prb; p++, dst += stride) {
        int16_t v[24], mx = 0;
        memcpy(v, src + 12 * p, sizeof v);
        if (scale)
            for (int k = 0; k < 12; k++)
                scale_comb(&v[2 * k], &v[2 * k + 1], scale);
#if AC_NEON
        mx = vmaxvq_s16(vmaxq_s16(vqabsq_s16(vld1q_s16(v)),
                                  vmaxq_s16(vqabsq_s16(vld1q_s16(v + 8)), vqabsq_s16(vld1q_s16(v + 16)))));
#else
        for (int k = 0; k < 24; k++) {
            int16_t a = qabs16(v[k]);
            mx = a > mx ? a : mx;
        }
#endif
        int sf;
        if (w == 8) {
            sf = (255 + mx) >> 8;
            sf = sf > 127 ? 127 : sf;
        } else {
            int bound = 1 << (w == 9 ? 9 : 14);
            sf = (mx + bound - 1) / bound;
            sf = sf < 127 ? sf : 127;
        }
        int e = sf ? sf : 1;
        dst[0] = (int8_t)e;
        const int num = w == 8 ? 128 : w == 9 ? 64 : 2;
        const int inv = num / e;
        int16_t m[24];
        bs_mantissas(v, inv, w, m);
        uint8_t *o = (uint8_t *)dst + 1;
        if (w == 8) {
            for (int k = 0; k < 24; k++)
                o[k] = (uint8_t)m[k];
            continue;
        }
        memset(o, 0, (size_t)(24 * w / 8));
        uint32_t bit = 0;
        for (int k = 0; k < 24; k++) {
            uint32_t x = (uint16_t)m[k];
            for (int j = w - 1; j >= 0; j--, bit++)
                if (x >> j & 1)
                    o[bit >> 3] |= (uint8_t)(0x80u >> (bit & 7));
        }
    }
}

static void bs_decompress(uint32_t n_prb, const int8_t *src, uint32_t stride, int w,
                          armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale)
{
    for (uint32_t p = 0; p < n_prb; p++, src += stride) {
        const int e = src[0];
        const uint8_t *m = (const uint8_t *)src + 1;
        int16_t v[24];
        uint32_t bit = 0;
        for (int k = 0; k < 24; k++) {
            int32_t x;
            if (w == 8) {
                x = (int8_t)m[k];
            } else {
                uint32_t u = 0;
                for (int j = 0; j < w; j++, bit++)
                    u = u << 1 | (uint32_t)((m[bit >> 3] >> (7 - (bit & 7))) & 1);
                x = (int32_t)(u << (32 - w)) >> (32 - w);
            }
            if (w == 8) {
                v[k] = (int16_t)(uint16_t)(x * (int16_t)(e * 2));
            } else if (w == 9) {
                v[k] = (int16_t)(uint16_t)(x * e);
            } else {
                uint16_t t = (uint16_t)(x * e) + (x < 0 ? 31 : 0);
                v[k] = (int16_t)((int16_t)t >> 5);
            }
        }
        if (scale)
            for (int k = 0; k < 12; k++)
                scale_comb(&v[2 * k], &v[2 * k + 1], scale);
        memcpy(dst + 12 * p, v, sizeof v);
    }
}

#define BSC(W)                                                                                  \
    armral_status armral_block_scaling_compr_##W##bit(uint32_t n_prb, const armral_cmplx_int16_t *src, \
                                                     armral_compressed_data_##W##bit *dst,       \
                                                     const armral_cmplx_int16_t *scale)         \
    {                                                                                           \
        AC_TP_USE(W == 8, cpudsp_armral_block_scaling_compr_8bit(n_prb, src,                    \
                                                      (armral_compressed_data_8bit *)dst, scale)); \
        bs_compress(n_prb, src, &dst->exp, sizeof *dst, W, scale);                              \
        return ARMRAL_SUCCESS;                                                                  \
    }                                                                                           \
    armral_status armral_block_scaling_decompr_##W##bit(uint32_t n_prb,                         \
                                                       const armral_compressed_data_##W##bit *src, \
                                                       armral_cmplx_int16_t *dst,                \
                                                       const armral_cmplx_int16_t *scale)       \
    {                                                                                           \
        bs_decompress(n_prb, &src->exp, sizeof *src, W, dst, scale);                            \
        return ARMRAL_SUCCESS;                                                                  \
    }
/* ARMRAL_DEFINES: armral_block_scaling_compr_8bit armral_block_scaling_decompr_8bit */
/* ARMRAL_DEFINES: armral_block_scaling_compr_9bit armral_block_scaling_decompr_9bit */
/* ARMRAL_DEFINES: armral_block_scaling_compr_14bit armral_block_scaling_decompr_14bit */
BSC(8)
BSC(9)
BSC(14)

/* ---- mu-law (O-RAN WG4 Annex A.2) ---- */
#ifdef ARMRAL_COMPAT_HAVE_DSP_FILTER
#define MULAW(W)                                                                                \
    armral_status armral_mu_law_compr_##W##bit(uint32_t n_prb, const armral_cmplx_int16_t *src,  \
                                              armral_compressed_data_##W##bit *dst,             \
                                              const armral_cmplx_int16_t *scale)                \
    {                                                                                           \
        fh_compress(1, n_prb, src, &dst->exp, W, scale);                                        \
        return ARMRAL_SUCCESS;                                                                  \
    }                                                                                           \
    armral_status armral_mu_law_decompr_##W##bit(uint32_t n_prb,                                \
                                                const armral_compressed_data_##W##bit *src,     \
                                                armral_cmplx_int16_t *dst,                      \
                                                const armral_cmplx_int16_t *scale)              \
    {                                                                                           \
        fh_decompress(1, n_prb, &src->exp, W, dst, scale);                                      \
        return ARMRAL_SUCCESS;                                                                  \
    }
#else
#define MULAW(W)                                                                                \
    armral_status armral_mu_law_compr_##W##bit(uint32_t n_prb, const armral_cmplx_int16_t *src,  \
                                              armral_compressed_data_##W##bit *dst,             \
                                              const armral_cmplx_int16_t *scale)                \
    {                                                                                           \
        (void)n_prb; (void)src; (void)dst; (void)scale;                                         \
        return ARMRAL_UNSUPPORTED;                                                              \
    }                                                                                           \
    armral_status armral_mu_law_decompr_##W##bit(uint32_t n_prb,                                \
                                                const armral_compressed_data_##W##bit *src,     \
                                                armral_cmplx_int16_t *dst,                      \
                                                const armral_cmplx_int16_t *scale)              \
    {                                                                                           \
        (void)n_prb; (void)src; (void)dst; (void)scale;                                         \
        return ARMRAL_UNSUPPORTED;                                                              \
    }
#endif
/* ARMRAL_DEFINES: armral_mu_law_compr_8bit armral_mu_law_decompr_8bit */
/* ARMRAL_DEFINES: armral_mu_law_compr_9bit armral_mu_law_decompr_9bit */
/* ARMRAL_DEFINES: armral_mu_law_compr_14bit armral_mu_law_decompr_14bit */
MULAW(8)
MULAW(9)
MULAW(14)
