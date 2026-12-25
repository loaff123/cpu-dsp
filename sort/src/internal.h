/* Internal declarations of the sort library. */
#ifndef DSP_SORT_INTERNAL_H
#define DSP_SORT_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "dsp/sort.h"

#if defined(__aarch64__) && !defined(DSP_SORT_NO_SIMD)
#define DSP_ARM 1          /* the library has NEON kernel variants */
#endif

#if defined(__GNUC__)
#define DSP_INLINE static inline __attribute__((always_inline))
#define DSP_NOINLINE __attribute__((noinline))
#define DSP_LIKELY(x) __builtin_expect(!!(x), 1)
#define DSP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define DSP_INLINE static inline
#define DSP_NOINLINE
#define DSP_LIKELY(x) (x)
#define DSP_UNLIKELY(x) (x)
#endif

/* Kernels compiled once per variant (a55, a78, scalar). All work on signed
 * keys in ascending order; the API layer maps other types and orders onto
 * them with order-preserving bit transforms. */
struct dsp_kern {
    const char *name;
    /* sizes from which the key-only sorts use LSD radix (when scratch
     * memory is available), chosen per variant by measurement */
    size_t radix32_min, radix64_min;
    /* in-place sorts without scratch (networks + quicksort) */
    void (*sort32)(int32_t *a, size_t n);
    void (*sort64)(int64_t *a, size_t n);
    /* nth_element: a[k] in place, smaller before, larger after */
    void (*nth32)(int32_t *a, size_t n, size_t k);
    void (*nth64)(int64_t *a, size_t n, size_t k);
    /* stable merge of ascending runs */
    void (*merge32)(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out);
    void (*merge64)(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out);
    /* SCL L-best (see dsp_sort_lbest_i32) */
    unsigned (*lbest)(const int32_t *m, unsigned n, unsigned L, uint8_t *keep, uint8_t *order);
    /* first index i >= 0 with x[i] < thr (desc = 0) or x[i] > thr (desc = 1)
     * in x[0..n-1], or n: the top-k candidate filter */
    size_t (*scan32)(const int32_t *x, size_t n, int32_t thr, int desc);
    size_t (*scan16)(const int16_t *x, size_t n, int16_t thr, int desc);
    /* float filter: first i with !(x[i] > thr) (desc = 0) or !(x[i] < thr)
     * (desc = 1): a superset of the total-order candidates (NaN passes) */
    size_t (*scanflt)(const float *x, size_t n, float thr, int desc);
    /* block filters for top-k: the first 32-key block at or after x whose
     * keys may beat thr (same tests as scan*); returns its offset (or n)
     * and the candidate bit mask of its keys (bit j: x[offset + j]) */
    size_t (*scanm32)(const int32_t *x, size_t n, int32_t thr, int desc, uint32_t *mask);
    size_t (*scanm16)(const int16_t *x, size_t n, int16_t thr, int desc, uint32_t *mask);
    size_t (*scanmf)(const float *x, size_t n, float thr, int desc, uint32_t *mask);
    /* argmax/argmin, first occurrence; dir 0 = max, 1 = min */
    size_t (*argext16)(const int16_t *x, size_t n, int dir);
    size_t (*argext32)(const int32_t *x, size_t n, int dir);
    size_t (*argextf)(const float *x, size_t n, int dir);
    /* counts of x > thr (dir 0) or x < thr (dir 1) */
    size_t (*count16)(const int16_t *x, size_t n, int16_t thr, int dir);
    size_t (*count32)(const int32_t *x, size_t n, int32_t thr, int dir);
    size_t (*countf)(const float *x, size_t n, float thr, int dir);
    /* lower_bound (strict = 0) / upper_bound (strict = 1) */
    size_t (*bound32)(const int32_t *a, size_t n, int32_t key, int upper);
    void (*bound32_batch)(const int32_t *a, size_t n, const int32_t *q, size_t m, uint32_t *out);
    size_t (*btree_lb)(const struct dsp_search_btree *t, int32_t key);
    void (*btree_lb_batch)(const struct dsp_search_btree *t, const int32_t *q, size_t m, uint32_t *out);
    /* candidate scan for peak search: indices i with x[i] > thr and local
     * maximum (non-circular rule; ends handled by the caller); returns the
     * count written to idx (capacity cap; stops early when full and
     * returns cap + 1 if more exist) */
    size_t (*peak_cand32)(const int32_t *x, size_t n, int32_t thr, uint32_t *idx, size_t cap);
    size_t (*peak_candf)(const float *x, size_t n, float thr, uint32_t *idx, size_t cap);
};

extern const struct dsp_kern dsp_kern_a55, dsp_kern_a78, dsp_kern_scalar;
const struct dsp_kern *dsp_kern_get(void);

/* Static B-tree: see dsp_search_btree_build. */
struct dsp_search_btree {
    const int32_t *a;
    size_t n;
    unsigned levels;           /* internal levels above the leaves */
    size_t off[8];             /* node offset (in nodes) of each level, top first */
    int32_t *nodes;            /* 16 keys per node */
};

/* Shared scalar helpers (radix sorts etc.), radix.c */
void dsp_radix32(uint32_t *a, size_t n, uint32_t *tmp, unsigned sgn);   /* ascending; sgn 0x80: signed keys */
void dsp_radix64(uint64_t *a, size_t n, uint64_t *tmp, unsigned sgn);
void dsp_radix32_pairs32(uint32_t *k, uint32_t *v, size_t n, uint32_t *tk, uint32_t *tv);
void dsp_radix32_pairs64(uint32_t *k, uint64_t *v, size_t n, uint32_t *tk, uint64_t *tv);
void dsp_radix64_pairs32(uint64_t *k, uint32_t *v, size_t n, uint64_t *tk, uint32_t *tv);
void dsp_radix64_pairs64(uint64_t *k, uint64_t *v, size_t n, uint64_t *tk, uint64_t *tv);
void dsp_radix16(uint16_t *a, size_t n, uint16_t *tmp);
void dsp_count8(uint8_t *a, size_t n);                                    /* counting sort */


/* ---- order-preserving key transforms (involutions) ----
 * f32 bits -> int32 with signed order equal to the total order; u32 ->
 * int32 by flipping the sign bit; descending by bitwise NOT. */
DSP_INLINE int32_t dsp_f2k(int32_t x) { return x ^ (int32_t)((uint32_t)(x >> 31) >> 1); }
DSP_INLINE int64_t dsp_d2k(int64_t x) { return x ^ (int64_t)((uint64_t)(x >> 63) >> 1); }

/* xor masks: key' = x ^ (s & (x >> 31 logical-shift-by-1 pattern)) ...:
 * kind: 0 signed, 1 unsigned, 2 float */
void dsp_xform32(int32_t *a, size_t n, int kind, int desc, int inverse);
void dsp_xform64(int64_t *a, size_t n, int kind, int desc, int inverse);
/* tou = 1: into the unsigned domain (radix) instead of the signed one */
void dsp_xform32u(uint32_t *a, size_t n, int kind, int desc, int inverse, int tou);
void dsp_xform64u(uint64_t *a, size_t n, int kind, int desc, int inverse, int tou);

void *dsp_tmp_get(void *tmp, size_t bytes, void **owned);
void dsp_tmp_put(void *owned);

#endif
