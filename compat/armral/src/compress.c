/* O-RAN block floating point compression (12 complex samples per PRB,
 * shared exponent), 8/9/12/14-bit mantissas, as ArmRAL:
 *   exp = max(0, 16 - min(cls) - w) over the PRB's 24 values (cls: leading
 *   sign bits), mantissa = value >> exp, packed w bits each, MSB first;
 *   decompression: sign-extend, << exp (16-bit wrap).
 * The optional complex scale multiplies with ArmRAL's "combined" rounding
 * (saturating doubled products, truncated to the high half) when
 * compressing and decompressing. */
#include "compat_int.h"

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

static void bf_compress(uint32_t n_prb, const armral_cmplx_int16_t *src, int8_t *dst, uint32_t stride,
                        int w, const armral_cmplx_int16_t *scale)
{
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
