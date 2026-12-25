/* LSD radix sorts with 8-bit digits (256 buckets: the scatter writes 256
 * streams, 16 KB of open cache lines, which an A55's 32 KB L1D holds; 11-bit
 * digits would save a pass but open 2048 streams). One read pass builds all
 * digit histograms; a digit that is the same for every key is skipped, so
 * narrow-range keys (metrics, small indices) take fewer passes. Keys are
 * unsigned; callers map signed and float keys with order-preserving bit
 * transforms. Stable, so pairs keep their input order on equal keys. */
#include "internal.h"

/* Prefix sums of h[256] into offsets; returns 1 if the digit is constant. */
static int offsets(uint32_t *h, size_t n)
{
    uint32_t s = 0;
    for (int b = 0; b < 256; b++) {
        if (h[b] == n)
            return 1;
        uint32_t c = h[b];
        h[b] = s;
        s += c;
    }
    return 0;
}

/* sgn: the top digit is taken ^ 0x80, which sorts two's complement keys
 * without a transform pass */
#define RADIX_BODY(KT, ND, KEYOF, MOVE) \
    uint32_t h[ND][256]; \
    memset(h, 0, sizeof h); \
    for (size_t i = 0; i < n; i++) { \
        KT x = KEYOF(i); \
        for (int d = 0; d < ND; d++) \
            h[d][((x >> (8 * d)) & 255) ^ (d == ND - 1 ? sgn : 0)]++; \
    } \
    int odd = 0; \
    for (int d = 0; d < ND; d++) { \
        if (offsets(h[d], n)) \
            continue; \
        uint32_t *o = h[d]; \
        const unsigned sh = 8 * d; \
        const unsigned dx = d == ND - 1 ? sgn : 0; \
        MOVE; \
        odd ^= 1; \
    }

void dsp_radix32(uint32_t *a, size_t n, uint32_t *tmp, unsigned sgn)
{
    uint32_t *src = a, *dst = tmp;
#define KO(i) src[i]
    RADIX_BODY(uint32_t, 4, KO, {
        for (size_t i = 0; i < n; i++) {
            uint32_t x = src[i];
            dst[o[((x >> sh) & 255) ^ dx]++] = x;
        }
        uint32_t *t = src; src = dst; dst = t;
    })
#undef KO
    if (odd)
        memcpy(a, src, n * sizeof *a);
}

void dsp_radix64(uint64_t *a, size_t n, uint64_t *tmp, unsigned sgn)
{
    uint64_t *src = a, *dst = tmp;
#define KO(i) src[i]
    RADIX_BODY(uint64_t, 8, KO, {
        for (size_t i = 0; i < n; i++) {
            uint64_t x = src[i];
            dst[o[((x >> sh) & 255) ^ dx]++] = x;
        }
        uint64_t *t = src; src = dst; dst = t;
    })
#undef KO
    if (odd)
        memcpy(a, src, n * sizeof *a);
}

void dsp_radix16(uint16_t *a, size_t n, uint16_t *tmp)
{
    const unsigned sgn = 0;
    uint16_t *src = a, *dst = tmp;
#define KO(i) src[i]
    RADIX_BODY(uint16_t, 2, KO, {
        for (size_t i = 0; i < n; i++) {
            uint16_t x = src[i];
            dst[o[((x >> sh) & 255) ^ dx]++] = x;
        }
        uint16_t *t = src; src = dst; dst = t;
    })
#undef KO
    if (odd)
        memcpy(a, src, n * sizeof *a);
}

#define RADIX_PAIRS(NAME, KT, VT, ND) \
void NAME(KT *k, VT *v, size_t n, KT *tk, VT *tv) \
{ \
    const unsigned sgn = 0; \
    KT *sk = k, *dk = tk; \
    VT *sv = v, *dv = tv; \
    RADIX_BODY(KT, ND, KO, { \
        for (size_t i = 0; i < n; i++) { \
            KT x = sk[i]; \
            uint32_t p = o[((x >> sh) & 255) ^ dx]++; \
            dk[p] = x; \
            dv[p] = sv[i]; \
        } \
        KT *t = sk; sk = dk; dk = t; \
        VT *u = sv; sv = dv; dv = u; \
    }) \
    if (odd) { \
        memcpy(k, sk, n * sizeof *k); \
        memcpy(v, sv, n * sizeof *v); \
    } \
}
#define KO(i) sk[i]
RADIX_PAIRS(dsp_radix32_pairs32, uint32_t, uint32_t, 4)
RADIX_PAIRS(dsp_radix32_pairs64, uint32_t, uint64_t, 4)
RADIX_PAIRS(dsp_radix64_pairs32, uint64_t, uint32_t, 8)
RADIX_PAIRS(dsp_radix64_pairs64, uint64_t, uint64_t, 8)
#undef KO

/* Counting sort of bytes. */
void dsp_count8(uint8_t *a, size_t n)
{
    uint32_t h[4][256];
    memset(h, 0, sizeof h);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {      /* four tables: no store-to-load chains */
        h[0][a[i]]++;
        h[1][a[i + 1]]++;
        h[2][a[i + 2]]++;
        h[3][a[i + 3]]++;
    }
    for (; i < n; i++)
        h[0][a[i]]++;
    uint8_t *p = a;
    for (int b = 0; b < 256; b++) {
        uint32_t c = h[0][b] + h[1][b] + h[2][b] + h[3][b];
        memset(p, b, c);
        p += c;
    }
}
