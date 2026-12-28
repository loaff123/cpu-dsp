/* Public sorting API: maps every key type and order onto the signed
 * ascending kernels (or the unsigned radix sorts) with order-preserving
 * xor transforms, and picks the algorithm by size. */
#include "internal.h"
#include <stdlib.h>

#define M32 0x80000000u
#define M64 0x8000000000000000ull

/* kind 0 signed, 1 unsigned, 2 float. y = x ^ fm(x) ^ C maps keys into the
 * signed (tou = 0) or unsigned (tou = 1) ascending domain; the inverse is
 * z = y ^ C, x = z ^ fm(z) (fm keeps the sign bit). */
static uint32_t c32(int kind, int desc, int tou)
{
    return (desc ? 0xffffffffu : 0) ^ (tou ? M32 : 0) ^ (kind == 1 ? M32 : 0);
}

void dsp_xform32(int32_t *a, size_t n, int kind, int desc, int inverse)
{
    dsp_xform32u((uint32_t *)a, n, kind, desc, inverse, 0);
}

void dsp_xform32u(uint32_t *a, size_t n, int kind, int desc, int inverse, int tou)
{
    uint32_t C = c32(kind, desc, tou);
    if (kind == 2) {
        if (!inverse)
            for (size_t i = 0; i < n; i++) {
                uint32_t x = a[i];
                a[i] = x ^ ((uint32_t)((int32_t)x >> 31) >> 1) ^ C;
            }
        else
            for (size_t i = 0; i < n; i++) {
                uint32_t z = a[i] ^ C;
                a[i] = z ^ ((uint32_t)((int32_t)z >> 31) >> 1);
            }
    } else if (C) {
        for (size_t i = 0; i < n; i++)
            a[i] ^= C;
    }
}

static uint64_t c64(int kind, int desc, int tou)
{
    return (desc ? ~0ull : 0) ^ (tou ? M64 : 0) ^ (kind == 1 ? M64 : 0);
}

void dsp_xform64(int64_t *a, size_t n, int kind, int desc, int inverse)
{
    dsp_xform64u((uint64_t *)a, n, kind, desc, inverse, 0);
}

void dsp_xform64u(uint64_t *a, size_t n, int kind, int desc, int inverse, int tou)
{
    uint64_t C = c64(kind, desc, tou);
    if (kind == 2) {
        if (!inverse)
            for (size_t i = 0; i < n; i++) {
                uint64_t x = a[i];
                a[i] = x ^ ((uint64_t)((int64_t)x >> 63) >> 1) ^ C;
            }
        else
            for (size_t i = 0; i < n; i++) {
                uint64_t z = a[i] ^ C;
                a[i] = z ^ ((uint64_t)((int64_t)z >> 63) >> 1);
            }
    } else if (C) {
        for (size_t i = 0; i < n; i++)
            a[i] ^= C;
    }
}

size_t dsp_sort_tmp_bytes(size_t n, size_t key_bytes, size_t val_bytes)
{
    if (!val_bytes)
        return n * key_bytes + 64;
    return n * (16 + key_bytes + val_bytes) + 64;
}

/* ---- keys only ---- */

static void sort32(uint32_t *a, size_t n, int kind, unsigned flags, void *tmp)
{
    if (n < 2)
        return;
    int desc = flags & DSP_SORT_DESC;
    const struct dsp_kern *K = dsp_kern_get();
    if (n >= K->radix32_min) {
        void *own, *t = dsp_tmp_get(tmp, n * 4, &own);
        if (t) {
            /* signed or float keys: transform into the signed domain (no
             * pass for plain int32) and let the radix flip the top digit */
            if (kind || desc)
                dsp_xform32u(a, n, kind, desc, 0, 0);
            dsp_radix32(a, n, (uint32_t *)t, 0x80);
            if (kind || desc)
                dsp_xform32u(a, n, kind, desc, 1, 0);
            dsp_tmp_put(own);
            return;
        }
    }
    if (kind || desc)
        dsp_xform32u(a, n, kind, desc, 0, 0);
    K->sort32((int32_t *)a, n);
    if (kind || desc)
        dsp_xform32u(a, n, kind, desc, 1, 0);
}

static void sort64(uint64_t *a, size_t n, int kind, unsigned flags, void *tmp)
{
    if (n < 2)
        return;
    int desc = flags & DSP_SORT_DESC;
    const struct dsp_kern *K = dsp_kern_get();
    if (n >= K->radix64_min) {
        void *own, *t = dsp_tmp_get(tmp, n * 8, &own);
        if (t) {
            if (kind || desc)
                dsp_xform64u(a, n, kind, desc, 0, 0);
            dsp_radix64(a, n, (uint64_t *)t, 0x80);
            if (kind || desc)
                dsp_xform64u(a, n, kind, desc, 1, 0);
            dsp_tmp_put(own);
            return;
        }
    }
    if (kind || desc)
        dsp_xform64u(a, n, kind, desc, 0, 0);
    K->sort64((int64_t *)a, n);
    if (kind || desc)
        dsp_xform64u(a, n, kind, desc, 1, 0);
}

void dsp_sort_i32(int32_t *a, size_t n, unsigned flags, void *tmp) { sort32((uint32_t *)a, n, 0, flags, tmp); }
void dsp_sort_u32(uint32_t *a, size_t n, unsigned flags, void *tmp) { sort32(a, n, 1, flags, tmp); }
void dsp_sort_f32(float *a, size_t n, unsigned flags, void *tmp) { sort32((uint32_t *)(void *)a, n, 2, flags, tmp); }
void dsp_sort_i64(int64_t *a, size_t n, unsigned flags, void *tmp) { sort64((uint64_t *)a, n, 0, flags, tmp); }
void dsp_sort_u64(uint64_t *a, size_t n, unsigned flags, void *tmp) { sort64(a, n, 1, flags, tmp); }
void dsp_sort_f64(double *a, size_t n, unsigned flags, void *tmp) { sort64((uint64_t *)(void *)a, n, 2, flags, tmp); }

/* int16: widen to the int32 networks/quicksort when small, 2-pass radix
 * otherwise. */
#define SMALL16 256
static void sort16(uint16_t *a, size_t n, int sgn, unsigned flags, void *tmp)
{
    if (n < 2)
        return;
    uint16_t C = (uint16_t)((flags & DSP_SORT_DESC ? 0xffff : 0) ^ (sgn ? 0x8000 : 0));
    if (n <= SMALL16) {
        int32_t w[SMALL16];
        for (size_t i = 0; i < n; i++)
            w[i] = (uint16_t)(a[i] ^ C);
        dsp_kern_get()->sort32(w, n);
        for (size_t i = 0; i < n; i++)
            a[i] = (uint16_t)w[i] ^ C;
        return;
    }
    void *own, *t = dsp_tmp_get(tmp, n * 2, &own);
    for (size_t i = 0; i < n; i++)
        a[i] ^= C;
    if (t) {
        dsp_radix16(a, n, (uint16_t *)t);
    } else {                            /* no memory: counting by quicksort on int32 chunks */
        int32_t w[SMALL16];
        (void)w;
        /* in-place fallback: heap-free quicksort over widened copies is
         * not possible without memory; use insertion-free shell sort */
        for (size_t gap = n / 2; gap > 0; gap /= 2)
            for (size_t i = gap; i < n; i++) {
                uint16_t x = a[i];
                size_t j = i;
                while (j >= gap && a[j - gap] > x) {
                    a[j] = a[j - gap];
                    j -= gap;
                }
                a[j] = x;
            }
    }
    for (size_t i = 0; i < n; i++)
        a[i] ^= C;
    dsp_tmp_put(own);
}

void dsp_sort_i16(int16_t *a, size_t n, unsigned flags, void *tmp) { sort16((uint16_t *)a, n, 1, flags, tmp); }
void dsp_sort_u16(uint16_t *a, size_t n, unsigned flags, void *tmp) { sort16(a, n, 0, flags, tmp); }

#define SMALL8 64
static void sort8(uint8_t *a, size_t n, int sgn, unsigned flags)
{
    if (n < 2)
        return;
    uint8_t C = (uint8_t)((flags & DSP_SORT_DESC ? 0xff : 0) ^ (sgn ? 0x80 : 0));
    if (n <= SMALL8) {
        int32_t w[SMALL8];
        for (size_t i = 0; i < n; i++)
            w[i] = (uint8_t)(a[i] ^ C);
        dsp_kern_get()->sort32(w, n);
        for (size_t i = 0; i < n; i++)
            a[i] = (uint8_t)w[i] ^ C;
        return;
    }
    if (C)
        for (size_t i = 0; i < n; i++)
            a[i] ^= C;
    dsp_count8(a, n);
    if (C)
        for (size_t i = 0; i < n; i++)
            a[i] ^= C;
}

void dsp_sort_i8(int8_t *a, size_t n, unsigned flags, void *tmp) { (void)tmp; sort8((uint8_t *)a, n, 1, flags); }
void dsp_sort_u8(uint8_t *a, size_t n, unsigned flags, void *tmp) { (void)tmp; sort8(a, n, 0, flags); }

/* ---- pairs (stable) ----
 * 32-bit keys, small and medium n: (key, position) packed into one int64
 * makes every key distinct, so the unstable in-place kernels give the
 * stable order; values are gathered afterwards. Large n: LSD radix moving
 * keys and values (stable by construction). */
#define PAIR_RADIX_MIN 1024

static void pairs32(uint32_t *key, void *val, size_t vb, size_t n, int kind, unsigned flags, void *tmp)
{
    if (n < 2)
        return;
    int desc = flags & DSP_SORT_DESC;
    void *own;
    if (n >= PAIR_RADIX_MIN) {
        size_t o = (4 * n + 15) & ~(size_t)15;
        char *t = dsp_tmp_get(tmp, o + n * vb, &own);
        if (t) {
            dsp_xform32u(key, n, kind, desc, 0, 1);
            if (vb == 4)
                dsp_radix32_pairs32(key, (uint32_t *)val, n, (uint32_t *)(void *)t, (uint32_t *)(void *)(t + o));
            else
                dsp_radix32_pairs64(key, (uint64_t *)val, n, (uint32_t *)(void *)t, (uint64_t *)(void *)(t + o));
            dsp_xform32u(key, n, kind, desc, 1, 1);
            dsp_tmp_put(own);
            return;
        }
    }
    char *t = dsp_tmp_get(tmp, n * (8 + vb) + 32, &own);
    if (!t) {                           /* stable insertion sort, no memory */
        dsp_xform32u(key, n, kind, desc, 0, 0);
        int32_t *k = (int32_t *)key;
        for (size_t i = 1; i < n; i++) {
            int32_t x = k[i];
            uint64_t v = vb == 4 ? ((uint32_t *)val)[i] : ((uint64_t *)val)[i];
            size_t j = i;
            while (j > 0 && k[j - 1] > x) {
                k[j] = k[j - 1];
                if (vb == 4)
                    ((uint32_t *)val)[j] = ((uint32_t *)val)[j - 1];
                else
                    ((uint64_t *)val)[j] = ((uint64_t *)val)[j - 1];
                j--;
            }
            k[j] = x;
            if (vb == 4)
                ((uint32_t *)val)[j] = (uint32_t)v;
            else
                ((uint64_t *)val)[j] = v;
        }
        dsp_xform32u(key, n, kind, desc, 1, 0);
        return;
    }
    uint32_t C = c32(kind, desc, 0);
    {
        /* narrow keys (scheduler metrics, small ranges): (key - min) << b |
         * position fits in 31 bits, so the int32 kernels sort it */
        uint32_t lo = UINT32_MAX, hi = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t x = key[i];
            uint32_t s = (x ^ (kind == 2 ? (uint32_t)((int32_t)x >> 31) >> 1 : 0) ^ C) ^ M32;
            lo = s < lo ? s : lo;
            hi = s > hi ? s : hi;
        }
        unsigned b = 0;
        while (b < 31 && ((size_t)1 << b) < n)
            b++;
        uint64_t range = (uint64_t)hi - lo;
        if (b < 31 && (range >> (31 - b)) == 0) {
            int32_t *q = (int32_t *)(void *)t;
            for (size_t i = 0; i < n; i++) {
                uint32_t x = key[i];
                uint32_t s = (x ^ (kind == 2 ? (uint32_t)((int32_t)x >> 31) >> 1 : 0) ^ C) ^ M32;
                q[i] = (int32_t)((s - lo) << b | (uint32_t)i);
            }
            dsp_kern_get()->sort32(q, n);
            char *vc = t + ((4 * n + 15) & ~(size_t)15);
            memcpy(vc, val, n * vb);
            uint32_t mk = ((uint32_t)1 << b) - 1;
            for (size_t j = 0; j < n; j++) {
                uint32_t i = (uint32_t)q[j] & mk;
                uint32_t z = (((uint32_t)q[j] >> b) + lo) ^ M32 ^ C;
                key[j] = z ^ (kind == 2 ? (uint32_t)((int32_t)z >> 31) >> 1 : 0);
                if (vb == 4)
                    ((uint32_t *)val)[j] = ((const uint32_t *)(const void *)vc)[i];
                else
                    ((uint64_t *)val)[j] = ((const uint64_t *)(const void *)vc)[i];
            }
            dsp_tmp_put(own);
            return;
        }
    }
    int64_t *p = (int64_t *)(void *)t;
    for (size_t i = 0; i < n; i++) {
        uint32_t x = key[i];
        uint32_t s = x ^ (kind == 2 ? (uint32_t)((int32_t)x >> 31) >> 1 : 0) ^ C;
        p[i] = (int64_t)((uint64_t)(int64_t)(int32_t)s << 32 | (uint32_t)i);
    }
    dsp_kern_get()->sort64(p, n);
    char *vc = t + 8 * n;
    memcpy(vc, val, n * vb);
    for (size_t j = 0; j < n; j++) {
        uint32_t i = (uint32_t)p[j];
        uint32_t z = (uint32_t)((uint64_t)p[j] >> 32) ^ C;
        key[j] = z ^ (kind == 2 ? (uint32_t)((int32_t)z >> 31) >> 1 : 0);
        if (vb == 4)
            ((uint32_t *)val)[j] = ((const uint32_t *)(const void *)vc)[i];
        else
            ((uint64_t *)val)[j] = ((const uint64_t *)(const void *)vc)[i];
    }
    dsp_tmp_put(own);
}

/* 64-bit keys: insertion sort when tiny, else radix (stable). */
static void pairs64(uint64_t *key, void *val, size_t vb, size_t n, int kind, unsigned flags, void *tmp)
{
    if (n < 2)
        return;
    int desc = flags & DSP_SORT_DESC;
    void *own = NULL;
    char *t = n > 32 ? dsp_tmp_get(tmp, n * (8 + vb), &own) : NULL;
    dsp_xform64u(key, n, kind, desc, 0, 1);
    if (t) {
        if (vb == 4)
            dsp_radix64_pairs32(key, (uint32_t *)val, n, (uint64_t *)(void *)t, (uint32_t *)(void *)(t + 8 * n));
        else
            dsp_radix64_pairs64(key, (uint64_t *)val, n, (uint64_t *)(void *)t, (uint64_t *)(void *)(t + 8 * n));
    } else {
        for (size_t i = 1; i < n; i++) {
            uint64_t x = key[i];
            uint64_t v = vb == 4 ? ((uint32_t *)val)[i] : ((uint64_t *)val)[i];
            size_t j = i;
            while (j > 0 && key[j - 1] > x) {
                key[j] = key[j - 1];
                if (vb == 4)
                    ((uint32_t *)val)[j] = ((uint32_t *)val)[j - 1];
                else
                    ((uint64_t *)val)[j] = ((uint64_t *)val)[j - 1];
                j--;
            }
            key[j] = x;
            if (vb == 4)
                ((uint32_t *)val)[j] = (uint32_t)v;
            else
                ((uint64_t *)val)[j] = v;
        }
    }
    dsp_xform64u(key, n, kind, desc, 1, 1);
    dsp_tmp_put(own);
}

#define PAIRS(KN, KT, VN, VT, F, KIND) \
void dsp_sort_pairs_##KN##_##VN(KT *key, VT *val, size_t n, unsigned flags, void *tmp) \
{ F((void *)key, val, sizeof(VT), n, KIND, flags, tmp); }
PAIRS(i32, int32_t, u32, uint32_t, pairs32, 0)
PAIRS(u32, uint32_t, u32, uint32_t, pairs32, 1)
PAIRS(f32, float, u32, uint32_t, pairs32, 2)
PAIRS(i32, int32_t, u64, uint64_t, pairs32, 0)
PAIRS(u32, uint32_t, u64, uint64_t, pairs32, 1)
PAIRS(f32, float, u64, uint64_t, pairs32, 2)
PAIRS(i64, int64_t, u32, uint32_t, pairs64, 0)
PAIRS(u64, uint64_t, u32, uint32_t, pairs64, 1)
PAIRS(f64, double, u32, uint32_t, pairs64, 2)
PAIRS(i64, int64_t, u64, uint64_t, pairs64, 0)
PAIRS(u64, uint64_t, u64, uint64_t, pairs64, 1)
PAIRS(f64, double, u64, uint64_t, pairs64, 2)

/* ---- argsort ---- */
static void argsort32(const uint32_t *key, uint32_t *idx, size_t n, int kind, unsigned flags, void *tmp)
{
    for (size_t i = 0; i < n; i++)
        idx[i] = (uint32_t)i;
    if (n < 2)
        return;
    void *own;
    char *t = dsp_tmp_get(tmp, n * 16 + 16, &own);
    if (!t) {                            /* no memory: stable insertion by key */
        for (size_t i = 1; i < n; i++) {
            uint32_t x = idx[i];
            size_t j = i;
            while (j > 0) {
                uint32_t a = key[idx[j - 1]], b = key[x];
                int gt;
                if (kind == 2) {
                    int32_t ka = dsp_f2k((int32_t)a), kb = dsp_f2k((int32_t)b);
                    gt = flags & DSP_SORT_DESC ? ka < kb : ka > kb;
                } else if (kind == 1) {
                    gt = flags & DSP_SORT_DESC ? a < b : a > b;
                } else {
                    gt = flags & DSP_SORT_DESC ? (int32_t)a < (int32_t)b : (int32_t)a > (int32_t)b;
                }
                if (!gt)
                    break;
                idx[j] = idx[j - 1];
                j--;
            }
            idx[j] = x;
        }
        return;
    }
    uint32_t *k = (uint32_t *)(void *)t;
    memcpy(k, key, n * 4);
    pairs32(k, idx, 4, n, kind, flags, t + ((4 * n + 15) & ~(size_t)15));
    dsp_tmp_put(own);
}

void dsp_sort_argsort_i32(const int32_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp)
{ argsort32((const uint32_t *)key, idx, n, 0, flags, tmp); }
void dsp_sort_argsort_u32(const uint32_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp)
{ argsort32(key, idx, n, 1, flags, tmp); }
void dsp_sort_argsort_f32(const float *key, uint32_t *idx, size_t n, unsigned flags, void *tmp)
{ argsort32((const uint32_t *)(const void *)key, idx, n, 2, flags, tmp); }

void dsp_sort_argsort_i16(const int16_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp)
{
    for (size_t i = 0; i < n; i++)
        idx[i] = (uint32_t)i;
    if (n < 2)
        return;
    void *own;
    char *t = dsp_tmp_get(tmp, n * 16 + 16, &own);
    if (!t) {
        for (size_t i = 1; i < n; i++) {
            uint32_t x = idx[i];
            size_t j = i;
            while (j > 0 && (flags & DSP_SORT_DESC ? key[idx[j - 1]] < key[x] : key[idx[j - 1]] > key[x])) {
                idx[j] = idx[j - 1];
                j--;
            }
            idx[j] = x;
        }
        return;
    }
    int32_t *k = (int32_t *)(void *)t;
    for (size_t i = 0; i < n; i++)
        k[i] = key[i];
    pairs32((uint32_t *)k, idx, 4, n, 0, flags, t + ((4 * n + 15) & ~(size_t)15));
    dsp_tmp_put(own);
}

static void argsort64(const uint64_t *key, uint32_t *idx, size_t n, int kind, unsigned flags, void *tmp)
{
    for (size_t i = 0; i < n; i++)
        idx[i] = (uint32_t)i;
    if (n < 2)
        return;
    void *own;
    char *t = dsp_tmp_get(tmp, n * 20 + 64, &own);
    if (!t) {
        uint64_t C = c64(kind, flags & DSP_SORT_DESC, 1);
        for (size_t i = 1; i < n; i++) {
            uint32_t x = idx[i];
            size_t j = i;
            while (j > 0) {
                uint64_t a = key[idx[j - 1]], b = key[x];
                if (kind == 2) {
                    a ^= (uint64_t)((int64_t)a >> 63) >> 1;
                    b ^= (uint64_t)((int64_t)b >> 63) >> 1;
                }
                if (!((a ^ C) > (b ^ C)))
                    break;
                idx[j] = idx[j - 1];
                j--;
            }
            idx[j] = x;
        }
        return;
    }
    uint64_t *k = (uint64_t *)(void *)t;
    memcpy(k, key, n * 8);
    pairs64(k, idx, 4, n, kind, flags, t + 8 * n);
    dsp_tmp_put(own);
}

void dsp_sort_argsort_i64(const int64_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp)
{ argsort64((const uint64_t *)key, idx, n, 0, flags, tmp); }
void dsp_sort_argsort_f64(const double *key, uint32_t *idx, size_t n, unsigned flags, void *tmp)
{ argsort64((const uint64_t *)(const void *)key, idx, n, 2, flags, tmp); }

/* ---- merge and unique ---- */
void dsp_sort_merge_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out)
{
    dsp_kern_get()->merge32(a, na, b, nb, out);
}

void dsp_sort_merge_i64(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out)
{
    dsp_kern_get()->merge64(a, na, b, nb, out);
}

#define MERGE_SCALAR(NAME, T, KEY) \
void NAME(const T *a, size_t na, const T *b, size_t nb, T *out) \
{ \
    const T *ae = a + na, *be = b + nb; \
    while (a < ae && b < be) { \
        int ta = !(KEY(*b) < KEY(*a)); \
        *out++ = ta ? *a : *b; \
        a += ta; \
        b += !ta; \
    } \
    while (a < ae) *out++ = *a++; \
    while (b < be) *out++ = *b++; \
}
#define KEY_U(x) (x)
static inline int32_t key_f(float x) { int32_t i; memcpy(&i, &x, 4); return dsp_f2k(i); }
MERGE_SCALAR(dsp_sort_merge_u32, uint32_t, KEY_U)
MERGE_SCALAR(dsp_sort_merge_f32, float, key_f)

#define UNIQUE(NAME, T) \
size_t NAME(T *a, size_t n) \
{ \
    if (n == 0) return 0; \
    size_t w = 1; \
    for (size_t i = 1; i < n; i++) { \
        if (memcmp(&a[i], &a[w - 1], sizeof(T))) \
            a[w++] = a[i]; \
    } \
    return w; \
}
UNIQUE(dsp_sort_unique_i16, int16_t)
UNIQUE(dsp_sort_unique_i32, int32_t)
UNIQUE(dsp_sort_unique_u32, uint32_t)
UNIQUE(dsp_sort_unique_f32, float)
UNIQUE(dsp_sort_unique_i64, int64_t)
