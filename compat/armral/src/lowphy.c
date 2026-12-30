/* Gold sequence (TS 38.211 5.2.1), scrambling, modulation (TS 38.211 5.1),
 * soft demodulation and the correlation coefficient, in ArmRAL's
 * conventions and fixed-point arithmetic. */
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include "compat_int.h"
#ifdef ARMRAL_COMPAT_HAVE_DSP_OFDM
#include "dsp/ofdm.h"
#endif

/* ---- Gold sequence: x1, x2 windows hold x(k .. k + 30) in bits 0..30;
 * a step of j <= 28 bits produces x(k + 31 .. k + 30 + j) at once. ---- */
static inline uint32_t step1(uint32_t w, int j, uint32_t *out)
{
    uint32_t m = j == 32 ? ~0u : (1u << j) - 1;
    uint32_t nb = ((w >> 3) ^ w) & m;
    *out = w & m;
    return (w >> j) | (nb << (31 - j));
}
static inline uint32_t step2(uint32_t w, int j, uint32_t *out)
{
    uint32_t m = (1u << j) - 1;
    uint32_t nb = ((w >> 3) ^ (w >> 2) ^ (w >> 1) ^ w) & m;
    *out = w & m;
    return (w >> j) | (nb << (31 - j));
}

static uint8_t rev8(uint8_t b)
{
    b = (uint8_t)((b & 0xf0) >> 4 | (b & 0x0f) << 4);
    b = (uint8_t)((b & 0xcc) >> 2 | (b & 0x33) << 2);
    return (uint8_t)((b & 0xaa) >> 1 | (b & 0x55) << 1);
}

armral_status armral_seq_generator(uint32_t sequence_len, uint32_t seed, uint8_t *p_dst)
{
    if (!p_dst)
        return ARMRAL_ARGUMENT_ERROR;
#ifdef ARMRAL_COMPAT_HAVE_DSP_OFDM
    /* cpu-dsp ofdm/ Gold generator; ArmRAL writes whole bytes of sequence,
     * so ask for the length rounded up to a byte */
    dsp_seq_gold_packed(seed & 0x7fffffff, 0, p_dst, ((size_t)sequence_len + 7) & ~(size_t)7);
    return ARMRAL_SUCCESS;
#endif
    uint32_t w1 = 1, w2 = seed & 0x7fffffff, o1, o2;
    for (int i = 0; i < 1600 / 25; i++) {        /* Nc = 1600 */
        w1 = step1(w1, 25, &o1);
        w2 = step2(w2, 25, &o2);
    }
    /* whole bytes: 24 bits per step (3 bytes), LSB = earliest */
    const uint32_t nbytes = (sequence_len + 7) / 8;
    uint32_t i = 0;
    for (; i + 3 <= nbytes; i += 3) {
        w1 = step1(w1, 24, &o1);
        w2 = step2(w2, 24, &o2);
        uint32_t c = o1 ^ o2;
        p_dst[i] = rev8((uint8_t)c);
        p_dst[i + 1] = rev8((uint8_t)(c >> 8));
        p_dst[i + 2] = rev8((uint8_t)(c >> 16));
    }
    for (; i < nbytes; i++) {
        w1 = step1(w1, 8, &o1);
        w2 = step2(w2, 8, &o2);
        p_dst[i] = rev8((uint8_t)(o1 ^ o2));
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_scramble_code_block(const uint8_t *src, const uint8_t *seq, uint32_t num_bits,
                                         uint8_t *dst)
{
    if (!src || !seq || !dst)
        return ARMRAL_ARGUMENT_ERROR;
    const uint32_t n = (num_bits + 7) / 8;
    uint32_t i = 0;
#if AC_NEON
    for (; i + 32 <= n; i += 32) {
        uint8x16_t a = vld1q_u8(src + i), b = vld1q_u8(src + i + 16);
        uint8x16_t c = vld1q_u8(seq + i), d = vld1q_u8(seq + i + 16);
        vst1q_u8(dst + i, veorq_u8(a, c));
        vst1q_u8(dst + i + 16, veorq_u8(b, d));
    }
    for (; i + 16 <= n; i += 16)
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(src + i), vld1q_u8(seq + i)));
#endif
    for (; i < n; i++)
        dst[i] = src[i] ^ seq[i];
    return ARMRAL_SUCCESS;
}

/* ---- modulation: Q2.13 levels round(k 2^13 / sqrt(norm)) ---- */
static armral_cmplx_int16_t con16[16], con64[64], con256[256];
static int16_t qpsk_a;
static pthread_once_t mod_once = PTHREAD_ONCE_INIT;

/* amplitude of one axis from bits b[0] (sign), b[1], b[2], ... (TS 38.211) */
static int level(const int *b, int q)
{
    int v = 1;                           /* (1-2b0)(2^(q-1) - (1-2b1)(... (2 - (1-2b_{q-1})))) */
    for (int i = q - 1; i >= 1; i--)
        v = (1 << (q - i)) - (1 - 2 * b[i]) * v;
    return (1 - 2 * b[0]) * v;
}
static void mod_init(void)
{
    qpsk_a = (int16_t)lrint(8192 / sqrt(2.0));
    static const struct { armral_cmplx_int16_t *t; int bits; double norm; } c[3] = {
        {con16, 4, 10}, {con64, 6, 42}, {con256, 8, 170}};
    for (int k = 0; k < 3; k++) {
        int q = c[k].bits / 2;
        for (int s = 0; s < 1 << c[k].bits; s++) {
            int bre[4], bim[4];
            for (int i = 0; i < q; i++) {   /* bits b0 b1 b2 ...: even to re, odd to im */
                bre[i] = (s >> (c[k].bits - 1 - 2 * i)) & 1;
                bim[i] = (s >> (c[k].bits - 2 - 2 * i)) & 1;
            }
            c[k].t[s].re = (int16_t)lrint(level(bre, q) * 8192 / sqrt(c[k].norm));
            c[k].t[s].im = (int16_t)lrint(level(bim, q) * 8192 / sqrt(c[k].norm));
        }
    }
}

armral_status armral_modulation(uint32_t nbits, armral_modulation_type mod_type, const uint8_t *p_src,
                                armral_cmplx_int16_t *p_dst)
{
    AC_TP_USE(mod_type == ARMRAL_MOD_256QAM && p_src && p_dst && AC_TP_A55,
              cpudsp_armral_modulation(nbits, mod_type, p_src, p_dst));
    if ((unsigned)mod_type > ARMRAL_MOD_256QAM || !p_src || !p_dst)
        return ARMRAL_ARGUMENT_ERROR;
    const uint32_t qm = 2 + 2 * (uint32_t)mod_type;
    if (nbits % qm)
        return ARMRAL_ARGUMENT_ERROR;
    pthread_once(&mod_once, mod_init);
    const uint32_t ns = nbits / qm;
    switch (mod_type) {
    case ARMRAL_MOD_QPSK: {
        const int16_t a = qpsk_a;
        uint32_t i = 0;
#if AC_NEON
        /* 8 symbols per byte pair: bits to +-a */
        const int16x8_t pa = vdupq_n_s16(a), na = vdupq_n_s16((int16_t)-a);
        static const uint16_t bm[8] = {0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1};
        const uint16x8_t m = vld1q_u16(bm);
        for (; i + 8 <= ns; i += 8) {
            uint16x8_t b0 = vdupq_n_u16(p_src[i / 4]), b1 = vdupq_n_u16(p_src[i / 4 + 1]);
            uint16x8_t t0 = vtstq_u16(b0, m), t1 = vtstq_u16(b1, m);
            vst1q_s16((int16_t *)(p_dst + i), vbslq_s16(t0, na, pa));
            vst1q_s16((int16_t *)(p_dst + i + 4), vbslq_s16(t1, na, pa));
        }
#endif
        for (; i < ns; i++) {
            p_dst[i].re = ac_getbit(p_src, 2 * i) ? (int16_t)-a : a;
            p_dst[i].im = ac_getbit(p_src, 2 * i + 1) ? (int16_t)-a : a;
        }
        break;
    }
    case ARMRAL_MOD_16QAM: {
        uint32_t t[16], *o = (uint32_t *)p_dst;
        memcpy(t, con16, sizeof t);
        uint32_t i = 0;
        for (; i + 2 <= ns; i += 2) {
            uint8_t b = p_src[i / 2];
            o[i] = t[b >> 4];
            o[i + 1] = t[b & 15];
        }
        if (i < ns)
            o[i] = t[p_src[i / 2] >> 4];
        break;
    }
    case ARMRAL_MOD_64QAM:
        for (uint32_t i = 0; i < ns; i += 4) {
            uint32_t w = (uint32_t)p_src[3 * (i / 4)] << 16 | (uint32_t)p_src[3 * (i / 4) + 1] << 8 |
                         p_src[3 * (i / 4) + 2];
            for (uint32_t j = 0; j < 4 && i + j < ns; j++)
                p_dst[i + j] = con64[(w >> (18 - 6 * j)) & 63];
        }
        break;
    case ARMRAL_MOD_256QAM: {
        const uint32_t *t = (const uint32_t *)con256;
        uint32_t *o = (uint32_t *)p_dst;
        uint32_t i = 0;
        for (; i + 4 <= ns; i += 4) {
            uint32_t b;
            memcpy(&b, p_src + i, 4);
            o[i] = t[b & 255];
            o[i + 1] = t[(b >> 8) & 255];
            o[i + 2] = t[(b >> 16) & 255];
            o[i + 3] = t[b >> 24];
        }
        for (; i < ns; i++)
            o[i] = t[p_src[i]];
        break;
    }
    }
    return ARMRAL_SUCCESS;
}

/* ---- demodulation: LLR = sat8(qrdmulh(t, +-2^15 / ulp)) per threshold
 * level t (ArmRAL's piecewise-linear max-log approximation) ---- */
static inline int16_t qrdmulh(int16_t a, int16_t b)
{
    return ac_sat16((2 * (int32_t)a * b + (1 << 15)) >> 16);
}
static inline int8_t q8(int32_t v) { return v > 127 ? 127 : v < -128 ? -128 : (int8_t)v; }

armral_status armral_demodulation(uint32_t n_symbols, uint16_t ulp, armral_modulation_type mod_type,
                                  const armral_cmplx_int16_t *p_src, int8_t *p_dst)
{
    AC_TP_USE(mod_type == ARMRAL_MOD_16QAM && p_src && p_dst,
              cpudsp_armral_demodulation(n_symbols, ulp, mod_type, p_src, p_dst));
    static const int16_t thr[4][3] = {{0, 0, 0}, {-5181, 0, 0}, {-5056, -2528, 0}, {-5026, -2513, -1257}};
    if ((unsigned)mod_type > ARMRAL_MOD_256QAM)
        return ARMRAL_ARGUMENT_ERROR;
    if (ulp < 2)
        ulp = 2;
    if (ulp > 32768)
        ulp = 32768;
    const int16_t w = (int16_t)((1 << 15) / ulp), nw = (int16_t)-w;
    const int nl = (int)mod_type;        /* threshold levels */
    const int q = 2 + 2 * nl;
    const int16_t *x = (const int16_t *)p_src;
    uint32_t i = 0;
#if AC_NEON
    /* 8 symbols per step: 16 int16 values (re, im pairs) -> per level 16
     * LLRs; levels interleave per symbol as 16-bit (re, im) units */
    const int16x8_t z = vdupq_n_s16(0);
    const int16x8_t t1 = vdupq_n_s16(thr[nl][0]), t2 = vdupq_n_s16(thr[nl][1]), t3 = vdupq_n_s16(thr[nl][2]);
    for (; i + 8 <= n_symbols; i += 8) {
        int16x8_t ra = vld1q_s16(x + 2 * i), rb = vld1q_s16(x + 2 * i + 8);
        uint16x8_t l0 = vreinterpretq_u16_s8(vqmovn_high_s16(vqmovn_s16(vqrdmulhq_n_s16(ra, w)),
                                                             vqrdmulhq_n_s16(rb, w)));
        int8_t *o = p_dst + (size_t)i * q;
        if (nl == 0) {
            vst1q_u16((uint16_t *)o, l0);
            continue;
        }
        ra = vabaq_s16(t1, ra, z);
        rb = vabaq_s16(t1, rb, z);
        uint16x8_t l1 = vreinterpretq_u16_s8(vqmovn_high_s16(vqmovn_s16(vqrdmulhq_n_s16(ra, nw)),
                                                             vqrdmulhq_n_s16(rb, nw)));
        if (nl == 1) {
            vst2q_u16((uint16_t *)o, (uint16x8x2_t){{l0, l1}});
            continue;
        }
        ra = vabaq_s16(t2, ra, z);
        rb = vabaq_s16(t2, rb, z);
        uint16x8_t l2 = vreinterpretq_u16_s8(vqmovn_high_s16(vqmovn_s16(vqrdmulhq_n_s16(ra, nw)),
                                                             vqrdmulhq_n_s16(rb, nw)));
        if (nl == 2) {
            vst3q_u16((uint16_t *)o, (uint16x8x3_t){{l0, l1, l2}});
            continue;
        }
        ra = vabaq_s16(t3, ra, z);
        rb = vabaq_s16(t3, rb, z);
        uint16x8_t l3 = vreinterpretq_u16_s8(vqmovn_high_s16(vqmovn_s16(vqrdmulhq_n_s16(ra, nw)),
                                                             vqrdmulhq_n_s16(rb, nw)));
        vst4q_u16((uint16_t *)o, (uint16x8x4_t){{l0, l1, l2, l3}});
    }
#endif
    for (; i < n_symbols; i++) {
        int8_t *o = p_dst + (size_t)i * q;
        for (int c = 0; c < 2; c++) {
            int16_t r = x[2 * i + c];
            o[c] = q8(qrdmulh(r, w));
            for (int k = 0; k < nl; k++) {
                r = (int16_t)(abs(r) + thr[nl][k]);
                o[2 * (k + 1) + c] = q8(qrdmulh(r, nw));
            }
        }
    }
    return ARMRAL_SUCCESS;
}

/* ---- correlation coefficient (ArmRAL's fixed-point formulation) ---- */
static inline int32_t qadd32(int32_t a, int64_t b) { return ac_sat32((int64_t)a + b); }
static inline int64_t qadd64(int64_t a, int64_t b)
{
    int64_t r;
    if (__builtin_add_overflow(a, b, &r))
        return b > 0 ? INT64_MAX : INT64_MIN;
    return r;
}

armral_status armral_corr_coeff_i16(uint32_t n, const armral_cmplx_int16_t *a,
                                    const armral_cmplx_int16_t *b, armral_cmplx_int16_t *c)
{
    if (n > INT32_MAX)
        return ARMRAL_ARGUMENT_ERROR;
    const int16_t *x = (const int16_t *)a, *y = (const int16_t *)b;
    int32_t xm[4] = {0}, ym[4] = {0};
    int32_t xr = 0, xi = 0, yr = 0, yi = 0;
    int64_t pr = 0, pi = 0;
    uint32_t i = 0;
    /* blocks of 8: per-lane saturating Q31 power sums (lane l: elements l
     * and l + 4), per-block saturating Q31 products */
#if AC_NEON
    {
        int32x4_t vxm = vdupq_n_s32(0), vym = vxm, vxr = vxm, vxi = vxm, vyr = vxm, vyi = vxm;
        int64x2_t vpr = vdupq_n_s64(0), vpi = vpr;
        for (; i + 8 <= n; i += 8) {
            int16x8x2_t p = vld2q_s16(x + 2 * i), q = vld2q_s16(y + 2 * i);
            vxr = vpadalq_s16(vxr, p.val[0]);
            vxi = vpadalq_s16(vxi, p.val[1]);
            vyr = vpadalq_s16(vyr, q.val[0]);
            vyi = vpadalq_s16(vyi, q.val[1]);
            int32x4_t ar = vqdmull_high_s16(p.val[0], q.val[0]);
            ar = vqdmlal_s16(ar, vget_low_s16(p.val[0]), vget_low_s16(q.val[0]));
            ar = vqdmlal_high_s16(ar, p.val[1], q.val[1]);
            ar = vqdmlal_s16(ar, vget_low_s16(p.val[1]), vget_low_s16(q.val[1]));
            int32x4_t ai = vqdmull_high_s16(p.val[1], q.val[0]);
            ai = vqdmlal_s16(ai, vget_low_s16(p.val[1]), vget_low_s16(q.val[0]));
            ai = vqdmlsl_high_s16(ai, p.val[0], q.val[1]);
            ai = vqdmlsl_s16(ai, vget_low_s16(p.val[0]), vget_low_s16(q.val[1]));
            vpr = vpadalq_s32(vpr, ar);
            vpi = vpadalq_s32(vpi, ai);
            vxm = vqdmlal_high_s16(vxm, p.val[0], p.val[0]);
            vxm = vqdmlal_s16(vxm, vget_low_s16(p.val[0]), vget_low_s16(p.val[0]));
            vxm = vqdmlal_high_s16(vxm, p.val[1], p.val[1]);
            vxm = vqdmlal_s16(vxm, vget_low_s16(p.val[1]), vget_low_s16(p.val[1]));
            vym = vqdmlal_high_s16(vym, q.val[0], q.val[0]);
            vym = vqdmlal_s16(vym, vget_low_s16(q.val[0]), vget_low_s16(q.val[0]));
            vym = vqdmlal_high_s16(vym, q.val[1], q.val[1]);
            vym = vqdmlal_s16(vym, vget_low_s16(q.val[1]), vget_low_s16(q.val[1]));
        }
        vst1q_s32(xm, vxm);
        vst1q_s32(ym, vym);
        xr = vaddvq_s32(vxr); xi = vaddvq_s32(vxi); yr = vaddvq_s32(vyr); yi = vaddvq_s32(vyi);
        pr = vaddvq_s64(vpr);
        pi = vaddvq_s64(vpi);
    }
#endif
    for (; i + 8 <= n; i += 8) {
        const int16_t *p = x + 2 * i, *q = y + 2 * i;
        for (int l = 0; l < 4; l++) {
            const int h = l + 4;
            xm[l] = qadd32(xm[l], 2 * (int64_t)p[2 * h] * p[2 * h]);
            xm[l] = qadd32(xm[l], 2 * (int64_t)p[2 * l] * p[2 * l]);
            xm[l] = qadd32(xm[l], 2 * (int64_t)p[2 * h + 1] * p[2 * h + 1]);
            xm[l] = qadd32(xm[l], 2 * (int64_t)p[2 * l + 1] * p[2 * l + 1]);
            ym[l] = qadd32(ym[l], 2 * (int64_t)q[2 * h] * q[2 * h]);
            ym[l] = qadd32(ym[l], 2 * (int64_t)q[2 * l] * q[2 * l]);
            ym[l] = qadd32(ym[l], 2 * (int64_t)q[2 * h + 1] * q[2 * h + 1]);
            ym[l] = qadd32(ym[l], 2 * (int64_t)q[2 * l + 1] * q[2 * l + 1]);
            int32_t ar = ac_sat32(2 * (int64_t)p[2 * h] * q[2 * h]);
            ar = qadd32(ar, 2 * (int64_t)p[2 * l] * q[2 * l]);
            ar = qadd32(ar, 2 * (int64_t)p[2 * h + 1] * q[2 * h + 1]);
            ar = qadd32(ar, 2 * (int64_t)p[2 * l + 1] * q[2 * l + 1]);
            int32_t ai = ac_sat32(2 * (int64_t)p[2 * h + 1] * q[2 * h]);
            ai = qadd32(ai, 2 * (int64_t)p[2 * l + 1] * q[2 * l]);
            ai = qadd32(ai, -2 * (int64_t)p[2 * h] * q[2 * h + 1]);
            ai = qadd32(ai, -2 * (int64_t)p[2 * l] * q[2 * l + 1]);
            pr += ar;
            pi += ai;
        }
        for (int k = 0; k < 8; k++) {
            xr += p[2 * k]; xi += p[2 * k + 1];
            yr += q[2 * k]; yi += q[2 * k + 1];
        }
    }
    pr >>= 1;
    pi >>= 1;
    int64_t xs = ((int64_t)xm[0] + xm[1] + xm[2] + xm[3]) >> 1;
    int64_t ys = ((int64_t)ym[0] + ym[1] + ym[2] + ym[3]) >> 1;
    for (; i < n; i++) {
        int32_t a0 = x[2 * i], a1 = x[2 * i + 1], b0 = y[2 * i], b1 = y[2 * i + 1];
        xr += a0; xi += a1; yr += b0; yi += b1;
        pr = qadd64(pr, a0 * b0);
        pi = qadd64(pi, -(int64_t)(a0 * b1));
        pr = qadd64(pr, a1 * b1);
        pi = qadd64(pi, a1 * b0);
        xs += (int64_t)(a0 * a0);
        xs += (int64_t)(a1 * a1);
        ys += (int64_t)(b0 * b0);
        ys += (int64_t)(b1 * b1);
    }
    if (n == 0)
        return ARMRAL_ARGUMENT_ERROR;
    xr /= (int32_t)n; xi /= (int32_t)n; yr /= (int32_t)n; yi /= (int32_t)n;
    int64_t tr = (int64_t)n * (int64_t)(int32_t)((uint32_t)(xr * yr) - (uint32_t)(xi * yi));
    int64_t ti = (int64_t)n * (int64_t)(int32_t)((uint32_t)(xi * yr) + (uint32_t)(xr * yi));
    int64_t nr = pr - tr, ni = pi - ti;
    int32_t xam = (int32_t)((uint32_t)(xr * xr) + (uint32_t)(xi * xi));
    int32_t yam = (int32_t)((uint32_t)(yr * yr) + (uint32_t)(yi * yi));
    int64_t dx = (xs - (int64_t)n * xam) >> 15, dy = (ys - (int64_t)n * yam) >> 15;
    double sq = sqrt((double)(dx * dy) * (1.0 / (32768.0 * 32768.0))) * 32768.0 + 0.5;
    /* double -> int32 as AArch64 FCVTZS (NaN 0, saturating), then int16 */
    int32_t sq32 = !(sq == sq) ? 0 : sq >= 2147483647.0 ? INT32_MAX : (int32_t)sq;
    int16_t den = (int16_t)sq32;
    /* ArmRAL narrows the quotient to int32 before saturating to int16 */
    c->re = den ? ac_sat16((int32_t)(uint32_t)(uint64_t)(nr / den)) : 0;
    c->im = den ? ac_sat16((int32_t)(uint32_t)(uint64_t)(ni / den)) : 0;
    return ARMRAL_SUCCESS;
}
