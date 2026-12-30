/* Status strings, bit helpers, per-thread decoder contexts. */
#include <pthread.h>
#include <stdlib.h>
#include "compat_int.h"
#include "nr5g/nr5g.h"
#include "lte/lte.h"

const char *armral_status_to_string(armral_status status)
{
    switch (status) {
    case ARMRAL_SUCCESS: return "ARMRAL_SUCCESS";
    case ARMRAL_ARGUMENT_ERROR: return "ARMRAL_ARGUMENT_ERROR";
    case ARMRAL_FAIL: return "ARMRAL_FAIL";
    case ARMRAL_UNSUPPORTED: return "ARMRAL_UNSUPPORTED";
    case ARMRAL_SME_NOT_ENABLED: return "ARMRAL_SME_NOT_ENABLED";
    case ARMRAL_FP16_NOT_ENABLED: return "ARMRAL_FP16_NOT_ENABLED";
    }
    return "ARMRAL_STATUS_UNKNOWN";
}

void ac_copy_bits(uint8_t *dst, uint32_t d0, const uint8_t *src, uint32_t s0, uint32_t nbits)
{
    if (((d0 | s0) & 7) == 0) {
        uint32_t nb = nbits >> 3;
        memcpy(dst + (d0 >> 3), src + (s0 >> 3), nb);
        d0 += nb * 8;
        s0 += nb * 8;
        nbits -= nb * 8;
    } else if ((d0 & 7) == 0) {
        /* destination byte-aligned: assemble whole bytes from two sources */
        const unsigned sh = s0 & 7;
        const uint8_t *s = src + (s0 >> 3);
        uint8_t *d = dst + (d0 >> 3);
        uint32_t nb = nbits >> 3;
        for (uint32_t i = 0; i < nb; i++)
            d[i] = (uint8_t)((s[i] << sh) | (s[i + 1] >> (8 - sh)));
        d0 += nb * 8;
        s0 += nb * 8;
        nbits -= nb * 8;
    }
    for (uint32_t i = 0; i < nbits; i++)
        ac_setbit(dst, d0 + i, ac_getbit(src, s0 + i));
}

#ifdef ARMRAL_COMPAT_HALF_IS_UINT16
float ac_h2f(armral_half h)
{
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (!m) {
            u = s;
        } else {                         /* subnormal */
            e = 113;
            while (!(m & 1024)) { m <<= 1; e--; }
            u = s | e << 23 | (m & 1023) << 13;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | m << 13;
    } else {
        u = s | (e + 112) << 23 | m << 13;
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}
armral_half ac_f2h(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000, e = (u >> 23) & 255, m = u & 0x7fffff;
    if (e == 255)
        return (armral_half)(s | 0x7c00 | (m ? 0x200 : 0));
    int ee = (int)e - 112;
    if (ee >= 31)
        return (armral_half)(s | 0x7c00);
    if (ee <= 0) {                       /* subnormal or zero, round to nearest even */
        if (ee < -10)
            return (armral_half)s;
        m |= 0x800000;
        unsigned sh = (unsigned)(14 - ee);
        uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1)))
            r++;
        return (armral_half)(s | r);
    }
    uint32_t r = (uint32_t)ee << 10 | m >> 13, rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1)))
        r++;
    return (armral_half)(s | r);
}
#endif

/* ---- per-thread contexts: allocated on first use in each thread, freed at
 * thread exit. ArmRAL's *_noalloc functions take all memory from the
 * caller; cpu-dsp's decoders keep larger tables, so the first call in a
 * thread allocates once (documented in docs/compatibility.md). ---- */
#define NSCRATCH 4
struct tctx {
    struct nr5g_ldpc_dec *ldpc;
    struct nr5g_polar_dec *polar[6];     /* L = 1, 2, 4, 8, 16, 32 */
    struct lte_turbo_dec *turbo;
    void *scratch[NSCRATCH];
    size_t scratch_n[NSCRATCH];
};
static pthread_key_t key;
static pthread_once_t key_once = PTHREAD_ONCE_INIT;

static void tctx_free(void *p)
{
    struct tctx *t = p;
    if (!t)
        return;
    nr5g_ldpc_dec_free(t->ldpc);
    for (int i = 0; i < 6; i++)
        nr5g_polar_dec_free(t->polar[i]);
    lte_turbo_dec_free(t->turbo);
    for (int i = 0; i < NSCRATCH; i++)
        free(t->scratch[i]);
    free(t);
}
static void key_init(void) { pthread_key_create(&key, tctx_free); }

static struct tctx *tctx(void)
{
    static __thread struct tctx *cur;
    if (AC_LIKELY(cur != NULL))
        return cur;
    pthread_once(&key_once, key_init);
    cur = calloc(1, sizeof *cur);
    if (cur)
        pthread_setspecific(key, cur);
    return cur;
}

struct nr5g_ldpc_dec *ac_ldpc_dec(void)
{
    struct tctx *t = tctx();
    if (!t)
        return NULL;
    if (!t->ldpc)
        t->ldpc = nr5g_ldpc_dec_new();
    return t->ldpc;
}

struct nr5g_polar_dec *ac_polar_dec(int L)
{
    struct tctx *t = tctx();
    int i = 0;
    while ((1 << i) < L)
        i++;
    if (!t || i > 5)
        return NULL;
    if (!t->polar[i])
        t->polar[i] = nr5g_polar_dec_new(1 << i);
    return t->polar[i];
}

struct lte_turbo_dec *ac_turbo_dec(void)
{
    struct tctx *t = tctx();
    if (!t)
        return NULL;
    if (!t->turbo)
        t->turbo = lte_turbo_dec_new();
    return t->turbo;
}

void *ac_scratch(int slot, size_t n)
{
    struct tctx *t = tctx();
    if (!t || slot < 0 || slot >= NSCRATCH)
        return NULL;
    if (t->scratch_n[slot] < n) {
        free(t->scratch[slot]);
        size_t sz = (n + 4095) & ~(size_t)4095;
        t->scratch[slot] = aligned_alloc(64, sz);
        t->scratch_n[slot] = t->scratch[slot] ? sz : 0;
    }
    return t->scratch[slot];
}

#if AC_TP
#include <sys/auxv.h>
#ifndef HWCAP_PMULL
#define HWCAP_PMULL (1 << 4)
#endif
int ac_tp_pmull(void)
{
    static int have = -1;
    if (have < 0)
        have = (getauxval(AT_HWCAP) & HWCAP_PMULL) != 0;
    return have;
}
#endif
