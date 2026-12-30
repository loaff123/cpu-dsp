/* LTE tail-biting convolutional code (TS 36.212 5.1.3.1): rate 1/3,
 * constraint length 7, generators 133, 171, 165 (octal).
 *
 * Decoder: wrap-around Viterbi (WAVA). State s = last six inputs, bit 5
 * the newest; the butterfly from states (2j, 2j+1) to (j, j+32) uses one
 * branch metric m_j = sum_i (1 - 2 c_i) llr_i of the code word of
 * (state 2j, input 0): every generator taps both the input and the oldest
 * bit, so the other three branches carry +-m_j. Path metrics are int16,
 * renormalised every 16 steps; each state also carries the state its
 * survivor started from, so the best tail-biting path is known after every
 * pass without tracing back all 64 survivors. NEON and scalar paths use the
 * same arithmetic and give identical results. */
#include <pthread.h>
#include <stdlib.h>
#include "compat_int.h"

#define G0 0133
#define G1 0171
#define G2 0165

static inline unsigned par7(unsigned x) { return (unsigned)__builtin_parity(x); }

/* 64 bits of the circularly extended input starting at bit o (bit 0 of the
 * extension is x[k - 6]): big-endian window of the byte buffer e. */
static inline uint64_t win64(const uint8_t *e, uint32_t o)
{
    const uint8_t *p = e + (o >> 3);
    uint64_t hi, lo;
    memcpy(&hi, p, 8);
    hi = __builtin_bswap64(hi);
    lo = p[8];
    unsigned sh = o & 7;
    return sh ? (hi << sh) | (lo >> (8 - sh)) : hi;
}

static armral_status tbcc_encode(const uint8_t *src, uint32_t k, uint8_t *dst0, uint8_t *dst1,
                                 uint8_t *dst2);

armral_status armral_tail_biting_convolutional_encode_block(const uint8_t *src, uint32_t k,
                                                            uint8_t *dst0, uint8_t *dst1,
                                                            uint8_t *dst2)
{
    if (!src || !dst0 || !dst1 || !dst2 || k < 6)
        return ARMRAL_ARGUMENT_ERROR;
    AC_TP_USE(k >= 16 && ac_tp_pmull(),
              cpudsp_armral_tail_biting_convolutional_encode_block(src, k, dst0, dst1, dst2));
    return tbcc_encode(src, k, dst0, dst1, dst2);
}

/* kept out of line so the call above needs no frame for the buffers below */
static __attribute__((noinline)) armral_status tbcc_encode(const uint8_t *src, uint32_t k,
                                                           uint8_t *dst0, uint8_t *dst1,
                                                           uint8_t *dst2)
{
    /* e = x[k-6..k-1] followed by x[0..k-1], packed: the input shifted
     * right by 6 bits behind the six last bits */
    uint8_t ebuf[512];
    const uint32_t eb = (k + 6 + 7) / 8 + 16, sb = (k + 7) / 8;
    uint8_t *e = eb <= sizeof ebuf ? ebuf : ac_scratch(0, eb);
    if (!e)
        return ARMRAL_FAIL;
    unsigned t6 = 0;
    for (uint32_t j = 0; j < 6; j++)
        t6 = t6 << 1 | (unsigned)ac_getbit(src, k - 6 + j);
    unsigned prev = t6;                  /* 6 bits not yet written */
    for (uint32_t j = 0; j < eb; j++) {
        unsigned cur = j < sb ? src[j] : 0;
        e[j] = (uint8_t)(prev << 2 | cur >> 6);
        prev = cur & 63;
    }
    /* output bit i = XOR over taps d of x[i - d] = e[i + 6 - d]; tap d is
     * generator bit 6 - d (bit 6: the current input) */
    static const unsigned g[3] = {G0, G1, G2};
    uint8_t *dst[3] = {dst0, dst1, dst2};
    for (uint32_t i = 0; i < k; i += 64) {
        uint64_t w[7];
        for (int d = 0; d <= 6; d++)
            w[d] = win64(e, i + 6 - (uint32_t)d);
        uint32_t nb = k - i < 64 ? k - i : 64;
        uint64_t keep = nb == 64 ? ~0ull : ~(~0ull >> nb);
        for (int s = 0; s < 3; s++) {
            uint64_t o = 0;
            for (int d = 0; d <= 6; d++)
                if (g[s] >> (6 - d) & 1)
                    o ^= w[d];
            o &= keep;
            uint8_t bytes[8];
            uint64_t be = __builtin_bswap64(o);
            memcpy(bytes, &be, 8);
            memcpy(dst[s] + i / 8, bytes, (nb + 7) / 8);
        }
    }
    return ARMRAL_SUCCESS;
}

/* sign patterns of the code word of (state 2j, input 0), j = 0..31 */
static int16_t pat[3][32];
static void init_pat(void)
{
    static const unsigned g[3] = {G0, G1, G2};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 32; j++)
            pat[i][j] = par7((unsigned)(2 * j) & g[i]) ? -1 : 1;
}

/* One forward pass over k steps from metrics pm; decisions dec[t][64]
 * (0xff: survivor came from the odd predecessor), orig[64] start states. */
static void forward(const int8_t *s0, const int8_t *s1, const int8_t *s2, uint32_t k,
                    int16_t *pm, uint8_t *dec, uint8_t *orig)
{
#if AC_NEON
    int16x8_t p[8], A0[4], A1[4], A2[4];
    uint8x16_t o[4];
    for (int i = 0; i < 8; i++)
        p[i] = vld1q_s16(pm + 8 * i);
    for (int i = 0; i < 4; i++) {
        A0[i] = vld1q_s16(pat[0] + 8 * i);
        A1[i] = vld1q_s16(pat[1] + 8 * i);
        A2[i] = vld1q_s16(pat[2] + 8 * i);
        o[i] = vld1q_u8(orig + 16 * i);
    }
    for (uint32_t t = 0; t < k; t++) {
        int16x8_t lo[4], hi[4];
        uint16x8_t dl[4], dh[4];
        for (int v = 0; v < 4; v++) {
            int16x8_t m = vmulq_n_s16(A0[v], s0[t]);
            m = vmlaq_n_s16(m, A1[v], s1[t]);
            m = vmlaq_n_s16(m, A2[v], s2[t]);
            int16x8_t ev = vuzp1q_s16(p[2 * v], p[2 * v + 1]);
            int16x8_t od = vuzp2q_s16(p[2 * v], p[2 * v + 1]);
            int16x8_t a = vaddq_s16(ev, m), b = vsubq_s16(od, m);
            int16x8_t c = vsubq_s16(ev, m), d = vaddq_s16(od, m);
            lo[v] = vmaxq_s16(a, b);
            hi[v] = vmaxq_s16(c, d);
            dl[v] = vcgtq_s16(b, a);
            dh[v] = vcgtq_s16(d, c);
        }
        uint8x16_t d0 = vcombine_u8(vmovn_u16(dl[0]), vmovn_u16(dl[1]));
        uint8x16_t d1 = vcombine_u8(vmovn_u16(dl[2]), vmovn_u16(dl[3]));
        uint8x16_t d2 = vcombine_u8(vmovn_u16(dh[0]), vmovn_u16(dh[1]));
        uint8x16_t d3 = vcombine_u8(vmovn_u16(dh[2]), vmovn_u16(dh[3]));
        uint8_t *dt = dec + (size_t)t * 64;
        vst1q_u8(dt, d0);
        vst1q_u8(dt + 16, d1);
        vst1q_u8(dt + 32, d2);
        vst1q_u8(dt + 48, d3);
        /* start states follow the survivors */
        uint8x16_t oe0 = vuzp1q_u8(o[0], o[1]), oo0 = vuzp2q_u8(o[0], o[1]);
        uint8x16_t oe1 = vuzp1q_u8(o[2], o[3]), oo1 = vuzp2q_u8(o[2], o[3]);
        o[0] = vbslq_u8(d0, oo0, oe0);
        o[1] = vbslq_u8(d1, oo1, oe1);
        o[2] = vbslq_u8(d2, oo0, oe0);
        o[3] = vbslq_u8(d3, oo1, oe1);
        for (int v = 0; v < 4; v++) {
            p[v] = lo[v];
            p[v + 4] = hi[v];
        }
        if ((t & 15) == 15) {
            int16x8_t r = vdupq_laneq_s16(p[0], 0);
            for (int i = 0; i < 8; i++)
                p[i] = vsubq_s16(p[i], r);
        }
    }
    for (int i = 0; i < 8; i++)
        vst1q_s16(pm + 8 * i, p[i]);
    for (int i = 0; i < 4; i++)
        vst1q_u8(orig + 16 * i, o[i]);
#else
    int16_t nm[64];
    uint8_t no[64];
    for (uint32_t t = 0; t < k; t++) {
        uint8_t *dt = dec + (size_t)t * 64;
        for (int j = 0; j < 32; j++) {
            int16_t m = (int16_t)(pat[0][j] * s0[t] + pat[1][j] * s1[t] + pat[2][j] * s2[t]);
            int16_t ev = pm[2 * j], od = pm[2 * j + 1];
            int16_t a = (int16_t)(ev + m), b = (int16_t)(od - m);
            int16_t c = (int16_t)(ev - m), d = (int16_t)(od + m);
            dt[j] = b > a ? 0xff : 0;
            dt[j + 32] = d > c ? 0xff : 0;
            nm[j] = b > a ? b : a;
            nm[j + 32] = d > c ? d : c;
            no[j] = orig[2 * j + (b > a)];
            no[j + 32] = orig[2 * j + (d > c)];
        }
        memcpy(pm, nm, sizeof nm);
        memcpy(orig, no, sizeof no);
        if ((t & 15) == 15) {
            int16_t r = pm[0];
            for (int i = 0; i < 64; i++)
                pm[i] = (int16_t)(pm[i] - r);
        }
    }
#endif
}

static armral_status decode(const int8_t *s0, const int8_t *s1, const int8_t *s2, uint32_t k,
                            uint32_t iter_max, uint8_t *dst, void *buf)
{
    if (!s0 || !s1 || !s2 || !dst || k < 6)
        return ARMRAL_ARGUMENT_ERROR;
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, init_pat);
    uint8_t *dec = buf ? buf : ac_scratch(0, (size_t)k * 64);
    if (!dec)
        return ARMRAL_FAIL;
    int16_t pm[64] = {0}, init[64];
    uint8_t orig[64];
    int best = 0, tb = -1;
    if (iter_max == 0)
        iter_max = 1;
    for (uint32_t it = 0; it < iter_max; it++) {
        memcpy(init, pm, sizeof pm);
        for (int i = 0; i < 64; i++)
            orig[i] = (uint8_t)i;
        forward(s0, s1, s2, k, pm, dec, orig);
        int32_t bm = INT32_MIN, tbm = INT32_MIN;
        best = 0;
        tb = -1;
        for (int i = 0; i < 64; i++) {
            int32_t v = (int32_t)pm[i] - init[orig[i]];
            if (v > bm) {
                bm = v;
                best = i;
            }
            if (orig[i] == i && v > tbm) {
                tbm = v;
                tb = i;
            }
        }
        if (tb == best)
            break;                       /* the best survivor is tail-biting */
    }
    int s = tb >= 0 ? tb : best;
    memset(dst, 0, (k + 7) / 8);
    for (uint32_t t = k; t-- > 0;) {
        if (s & 32)
            dst[t >> 3] |= (uint8_t)(0x80u >> (t & 7));
        s = ((s & 31) << 1) | (dec[(size_t)t * 64 + s] & 1);
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_tail_biting_convolutional_decode_block(const int8_t *src0, const int8_t *src1,
                                                            const int8_t *src2, uint32_t k,
                                                            uint32_t iter_max, uint8_t *dst)
{
    return decode(src0, src1, src2, k, iter_max, dst, NULL);
}

armral_status armral_tail_biting_convolutional_decode_block_noalloc(
    const int8_t *src0, const int8_t *src1, const int8_t *src2, uint32_t k, uint32_t iter_max,
    uint8_t *dst, void *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    return decode(src0, src1, src2, k, iter_max, dst, buffer);
}

uint32_t armral_tail_biting_convolutional_decode_block_noalloc_buffer_size(uint32_t k,
                                                                           uint32_t iter_max)
{
    (void)iter_max;
    return 64 * k + 1024;
}
