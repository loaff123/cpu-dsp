/* LTE turbo code in ArmRAL conventions: cpu-fec encoder and max-log-MAP
 * decoder; rate matching / recovery (TS 36.212 5.1.4.1, Ncb = Kw, no
 * filler) on packed bits here. */
#include <stdlib.h>
#include "compat_int.h"
#include "lte/lte.h"
#include "nr5g/nr5g.h"
#include "lte/tables.h"

static int qpp(uint32_t k)
{
    int lo = 0, hi = LTE_TURBO_NK - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (lte_qpp_tab[m].K == k)
            return m;
        if (lte_qpp_tab[m].K < k)
            lo = m + 1;
        else
            hi = m - 1;
    }
    return -1;
}

armral_status armral_turbo_perm_idx_init(uint16_t *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    /* For every K in Table 5.1.3-3 order: (pi(i), pi(i) / 8, pi(i) % 8). */
    uint16_t *p = buffer;
    for (int t = 0; t < LTE_TURBO_NK; t++) {
        uint64_t K = lte_qpp_tab[t].K, f1 = lte_qpp_tab[t].f1, f2 = lte_qpp_tab[t].f2;
        for (uint64_t i = 0; i < K; i++, p += 3) {
            uint16_t pi = (uint16_t)((f1 * i + f2 * i * i) % K);
            p[0] = pi;
            p[1] = pi / 8;
            p[2] = pi % 8;
        }
    }
    return ARMRAL_SUCCESS;
}

/* ---- encoder ---- */
static armral_status encode(const uint8_t *src, uint32_t k, uint8_t *d0, uint8_t *d1, uint8_t *d2)
{
    if (!src || !d0 || !d1 || !d2 || qpp(k) < 0)
        return ARMRAL_ARGUMENT_ERROR;
    uint8_t *c = ac_scratch(0, 4 * (k + 4) + 64), *d = c + k;
    if (!c)
        return ARMRAL_FAIL;
    nr5g_unpack(src, c, k);
    lte_turbo_encode((int)k, c, d);
    nr5g_pack(d, d0, k + 4);
    nr5g_pack(d + k + 4, d1, k + 4);
    nr5g_pack(d + 2 * (k + 4), d2, k + 4);
    return ARMRAL_SUCCESS;
}

armral_status armral_turbo_encode_block(const uint8_t *src, uint32_t k, uint8_t *dst0,
                                        uint8_t *dst1, uint8_t *dst2)
{
    return encode(src, k, dst0, dst1, dst2);
}

armral_status armral_turbo_encode_block_noalloc(const uint8_t *src, uint32_t k, uint8_t *dst0,
                                                uint8_t *dst1, uint8_t *dst2, void *buffer)
{
    (void)buffer;
    return encode(src, k, dst0, dst1, dst2);
}

/* ---- decoder ---- */
/* Stop when the hard decisions repeat from one iteration to the next
 * (ArmRAL stops when they no longer change, too). */
struct conv {
    uint8_t *prev;
    int have;
};
static int conv_fn(const uint8_t *c, int K, void *ctx)
{
    struct conv *x = ctx;
    int same = x->have && memcmp(x->prev, c, (size_t)K) == 0;
    memcpy(x->prev, c, (size_t)K);
    x->have = 1;
    return same;
}

static armral_status decode1(const int8_t *sys, const int8_t *par, const int8_t *itl, uint32_t k,
                             uint8_t *dst, uint32_t max_iter)
{
    struct lte_turbo_dec *td = ac_turbo_dec();
    int8_t *w = ac_scratch(0, 3 * (k + 4) + 2 * k + 64);
    if (!td || !w)
        return ARMRAL_FAIL;
    uint8_t *c = (uint8_t *)w + 3 * (k + 4), *prev = c + k;
    memcpy(w, sys, k + 4);
    memcpy(w + k + 4, par, k + 4);
    memcpy(w + 2 * (k + 4), itl, k + 4);
    for (uint32_t i = 0; i < 3 * (k + 4); i++)
        if (w[i] == -128)
            w[i] = -127;
    struct conv x = {prev, 0};
    lte_turbo_decode(td, (int)k, w, (int)(max_iter ? max_iter : 1), conv_fn, &x, c);
    nr5g_pack(c, dst, k);
    return ARMRAL_SUCCESS;
}

armral_status armral_turbo_decode_block(const int8_t *sys, const int8_t *par, const int8_t *itl,
                                        uint32_t k, uint8_t *dst, uint32_t max_iter,
                                        uint16_t *perm_idxs)
{
    (void)perm_idxs;
    if (!sys || !par || !itl || !dst || qpp(k) < 0)
        return ARMRAL_ARGUMENT_ERROR;
    return decode1(sys, par, itl, k, dst, max_iter);
}

armral_status armral_turbo_decode_block_noalloc(const int8_t *sys, const int8_t *par,
                                                const int8_t *itl, uint32_t k, uint8_t *dst,
                                                uint32_t max_iter, uint16_t *perm_idxs,
                                                void *buffer)
{
    (void)buffer;
    return armral_turbo_decode_block(sys, par, itl, k, dst, max_iter, perm_idxs);
}

uint32_t armral_turbo_decode_block_noalloc_buffer_size(uint32_t k)
{
    return 5 * (k + 4) + 64;
}

armral_status armral_turbo_decode_batch(uint32_t num_blocks, const int8_t *sys, const int8_t *par,
                                        const int8_t *itl, uint32_t k, uint8_t *dst,
                                        uint32_t max_iter, uint16_t *perm_idxs)
{
    (void)perm_idxs;
    if (!sys || !par || !itl || !dst || qpp(k) < 0)
        return ARMRAL_ARGUMENT_ERROR;
    for (uint32_t b = 0; b < num_blocks; b++) {
        size_t o = (size_t)b * (k + 4);
        armral_status s = decode1(sys + o, par + o, itl + o, k, dst + (size_t)b * (k / 8), max_iter);
        if (s)
            return s;
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_turbo_decode_batch_noalloc(uint32_t num_blocks, const int8_t *sys,
                                                const int8_t *par, const int8_t *itl, uint32_t k,
                                                uint8_t *dst, uint32_t max_iter,
                                                uint16_t *perm_idxs, void *buffer)
{
    (void)buffer;
    return armral_turbo_decode_batch(num_blocks, sys, par, itl, k, dst, max_iter, perm_idxs);
}

uint32_t armral_turbo_decode_batch_noalloc_buffer_size(uint32_t k)
{
    return 5 * (k + 4) + 64;
}

/* ---- rate matching ---- */
struct trm {
    uint32_t D, R, Kpi, Kw, k0, ND;
};

static int trm_setup(uint32_t d, uint32_t rv, struct trm *t)
{
    if (d < 44 || qpp(d - 4) < 0 || rv > 3)
        return -1;
    t->D = d;
    t->R = (d + 31) / 32;
    t->Kpi = 32 * t->R;
    t->Kw = 3 * t->Kpi;
    t->ND = t->Kpi - d;
    uint32_t c8r = (t->Kw + 8 * t->R - 1) / (8 * t->R);
    t->k0 = t->R * (2 * c8r * rv + 2);
    return 0;
}

/* Circular-buffer position m < Kw -> stream * D + j, or -1 for a dummy. */
static inline int32_t tmap(const struct trm *t, uint32_t m)
{
    const uint32_t R = t->R, Kpi = t->Kpi;
    if (m < Kpi) {
        uint32_t y = 32 * (m % R) + lte_subblock_pi[m / R];
        return y < t->ND ? -1 : (int32_t)(y - t->ND);
    }
    uint32_t q = (m - Kpi) / 2, c = q / R, r = q % R;
    uint32_t y = 32 * r + lte_subblock_pi[c];
    if ((m - Kpi) & 1) {
        y = y + 1 == Kpi ? 0 : y + 1;
        return y < t->ND ? -1 : (int32_t)(2 * t->D + y - t->ND);
    }
    return y < t->ND ? -1 : (int32_t)(t->D + y - t->ND);
}

/* map[m] for every circular-buffer position, without divisions */
static void tmap_all(const struct trm *t, int32_t *map)
{
    const uint32_t R = t->R, Kpi = t->Kpi, D = t->D, ND = t->ND;
    for (uint32_t c = 0; c < 32; c++)
        for (uint32_t r = 0; r < R; r++) {
            uint32_t y = 32 * r + lte_subblock_pi[c], m = c * R + r;
            uint32_t y2 = y + 1 == Kpi ? 0 : y + 1;
            map[m] = y < ND ? -1 : (int32_t)(y - ND);
            map[Kpi + 2 * m] = y < ND ? -1 : (int32_t)(D + y - ND);
            map[Kpi + 2 * m + 1] = y2 < ND ? -1 : (int32_t)(2 * D + y2 - ND);
        }
}

static armral_status rate_match(uint32_t d, uint32_t e, uint32_t rv, const uint8_t *s0,
                                const uint8_t *s1, const uint8_t *s2, uint8_t *dst)
{
    struct trm t;
    if (!s0 || !s1 || !s2 || !dst || e == 0 || trm_setup(d, rv, &t))
        return ARMRAL_ARGUMENT_ERROR;
    /* cpu-fec's byte-domain rate matcher between NEON unpack / pack */
    uint8_t *buf = ac_scratch(1, 3 * (size_t)d + e + 64);
    if (!buf)
        return ARMRAL_FAIL;
    struct lte_rm rm;
    if (lte_turbo_rm_params((int)d - 4, 0, (int)rv, e, 0, &rm))
        return ARMRAL_ARGUMENT_ERROR;
    nr5g_unpack(s0, buf, d);
    nr5g_unpack(s1, buf + d, d);
    nr5g_unpack(s2, buf + 2 * d, d);
    lte_turbo_rate_match(&rm, buf, buf + 3 * d);
    nr5g_pack(buf + 3 * d, dst, e);
    return ARMRAL_SUCCESS;
}

armral_status armral_turbo_rate_matching(uint32_t d, uint32_t e, uint32_t rv, const uint8_t *src0,
                                         const uint8_t *src1, const uint8_t *src2, uint8_t *dst)
{
    return rate_match(d, e, rv, src0, src1, src2, dst);
}

armral_status armral_turbo_rate_matching_noalloc(uint32_t d, uint32_t e, uint32_t rv,
                                                 const uint8_t *src0, const uint8_t *src1,
                                                 const uint8_t *src2, uint8_t *dst, void *buffer)
{
    (void)buffer;
    return rate_match(d, e, rv, src0, src1, src2, dst);
}

uint32_t armral_turbo_rate_matching_noalloc_buffer_size(uint32_t d, uint32_t e, uint32_t rv)
{
    (void)d; (void)e; (void)rv;
    return 16;
}

static armral_status rate_recover(uint32_t d, uint32_t e, uint32_t rv, const int8_t *src,
                                  int8_t *d0, int8_t *d1, int8_t *d2)
{
    struct trm t;
    if (!src || !d0 || !d1 || !d2 || e == 0 || trm_setup(d, rv, &t))
        return ARMRAL_ARGUMENT_ERROR;
    /* As ArmRAL: repetitions combine (saturating) in the circular buffer
     * first, then the buffer is added (saturating) to the d streams. */
    int8_t *w = ac_scratch(1, t.Kw * 5 + 64);
    if (!w)
        return ARMRAL_FAIL;
    int32_t *map = (int32_t *)(w + ((t.Kw + 63) & ~63u));
    tmap_all(&t, map);
    memset(w, 0, t.Kw);
    uint32_t m = t.k0 % t.Kw;
    for (uint32_t q = 0; q < e;) {
        if (map[m] >= 0) {
            w[m] = ac_sat8(w[m] + src[q]);
            q++;
        }
        if (++m == t.Kw)
            m = 0;
    }
    int8_t *s[3] = {d0, d1, d2};
    for (m = 0; m < t.Kw; m++) {
        int32_t j = map[m];
        if (j >= 0) {
            uint32_t st = (uint32_t)j >= 2 * d ? 2 : (uint32_t)j >= d ? 1 : 0;
            int8_t *p = s[st] + (uint32_t)j - st * d;
            *p = ac_sat8(*p + w[m]);
        }
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_turbo_rate_recovery(uint32_t d, uint32_t e, uint32_t rv, const int8_t *src,
                                         int8_t *dst0, int8_t *dst1, int8_t *dst2)
{
    return rate_recover(d, e, rv, src, dst0, dst1, dst2);
}

armral_status armral_turbo_rate_recovery_noalloc(uint32_t d, uint32_t e, uint32_t rv,
                                                 const int8_t *src, int8_t *dst0, int8_t *dst1,
                                                 int8_t *dst2, void *buffer)
{
    (void)buffer;
    return rate_recover(d, e, rv, src, dst0, dst1, dst2);
}

uint32_t armral_turbo_rate_recovery_noalloc_buffer_size(uint32_t d, uint32_t e, uint32_t rv)
{
    (void)d; (void)e; (void)rv;
    return 16;
}
