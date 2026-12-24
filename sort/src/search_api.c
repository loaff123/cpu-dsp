/* Public searching API. */
#include "internal.h"
#include <stdlib.h>

/* ---- argmax / argmin / max / min ---- */
size_t dsp_search_argmax_i16(const int16_t *x, size_t n) { return dsp_kern_get()->argext16(x, n, 0); }
size_t dsp_search_argmax_i32(const int32_t *x, size_t n) { return dsp_kern_get()->argext32(x, n, 0); }
size_t dsp_search_argmax_f32(const float *x, size_t n) { return dsp_kern_get()->argextf(x, n, 0); }
size_t dsp_search_argmin_i16(const int16_t *x, size_t n) { return dsp_kern_get()->argext16(x, n, 1); }
size_t dsp_search_argmin_i32(const int32_t *x, size_t n) { return dsp_kern_get()->argext32(x, n, 1); }
size_t dsp_search_argmin_f32(const float *x, size_t n) { return dsp_kern_get()->argextf(x, n, 1); }

#define EXT(NAME, T, F, DIR, ZERO) \
T NAME(const T *x, size_t n, size_t *idx) \
{ \
    size_t i = dsp_kern_get()->F(x, n, DIR); \
    if (idx) *idx = i; \
    return n ? x[i] : ZERO; \
}
EXT(dsp_search_max_i16, int16_t, argext16, 0, 0)
EXT(dsp_search_max_i32, int32_t, argext32, 0, 0)
EXT(dsp_search_max_f32, float, argextf, 0, 0.0f)
EXT(dsp_search_min_i16, int16_t, argext16, 1, 0)
EXT(dsp_search_min_i32, int32_t, argext32, 1, 0)
EXT(dsp_search_min_f32, float, argextf, 1, 0.0f)

/* ---- counts and crossings ---- */
size_t dsp_search_count_gt_i16(const int16_t *x, size_t n, int16_t t) { return dsp_kern_get()->count16(x, n, t, 0); }
size_t dsp_search_count_gt_i32(const int32_t *x, size_t n, int32_t t) { return dsp_kern_get()->count32(x, n, t, 0); }
size_t dsp_search_count_gt_f32(const float *x, size_t n, float t) { return dsp_kern_get()->countf(x, n, t, 0); }
size_t dsp_search_count_lt_i16(const int16_t *x, size_t n, int16_t t) { return dsp_kern_get()->count16(x, n, t, 1); }
size_t dsp_search_count_lt_i32(const int32_t *x, size_t n, int32_t t) { return dsp_kern_get()->count32(x, n, t, 1); }
size_t dsp_search_count_lt_f32(const float *x, size_t n, float t) { return dsp_kern_get()->countf(x, n, t, 1); }

#define CROSS(NAME, T) \
size_t NAME(const T *x, size_t n, T thr, uint32_t *idx, size_t max) \
{ \
    size_t c = 0; \
    for (size_t i = 1; i < n && c < max; i++) \
        if (x[i - 1] < thr && x[i] >= thr) \
            idx[c++] = (uint32_t)i; \
    return c; \
}
CROSS(dsp_search_crossings_i32, int32_t)
CROSS(dsp_search_crossings_f32, float)

void dsp_search_hist_u8(const uint8_t *x, size_t n, uint32_t hist[256])
{
    uint32_t h[4][256];
    memset(h, 0, sizeof h);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        h[0][x[i]]++;
        h[1][x[i + 1]]++;
        h[2][x[i + 2]]++;
        h[3][x[i + 3]]++;
    }
    for (; i < n; i++)
        h[0][x[i]]++;
    for (int b = 0; b < 256; b++)
        hist[b] = h[0][b] + h[1][b] + h[2][b] + h[3][b];
}

void dsp_search_hist_i16(const int16_t *x, size_t n, int32_t lo, unsigned shift, unsigned nbins, uint32_t *hist)
{
    if (nbins == 0)
        return;
    memset(hist, 0, nbins * sizeof *hist);
    int32_t top = (int32_t)nbins - 1;
    for (size_t i = 0; i < n; i++) {
        int32_t b = (x[i] - lo) >> shift;
        b = b < 0 ? 0 : b > top ? top : b;
        hist[b]++;
    }
}

/* ---- binary search ---- */
#define BOUND(NAME, T, LESS) \
size_t NAME(const T *a, size_t n, T key) \
{ \
    if (n == 0) return 0; \
    const T *base = a; \
    size_t len = n; \
    while (len > 1) { \
        size_t h = len / 2; \
        base = LESS(base[h], key) ? base + h : base; \
        len -= h; \
    } \
    return (size_t)(base - a) + LESS(*base, key); \
}
#define LT(x, y) ((x) < (y))
#define LE(x, y) ((x) <= (y))
BOUND(dsp_search_lower_bound_i16, int16_t, LT)
BOUND(dsp_search_lower_bound_u32, uint32_t, LT)
BOUND(dsp_search_lower_bound_f32, float, LT)
BOUND(dsp_search_lower_bound_i64, int64_t, LT)
BOUND(dsp_search_upper_bound_i16, int16_t, LE)
BOUND(dsp_search_upper_bound_u32, uint32_t, LE)
BOUND(dsp_search_upper_bound_f32, float, LE)
BOUND(dsp_search_upper_bound_i64, int64_t, LE)

size_t dsp_search_lower_bound_i32(const int32_t *a, size_t n, int32_t key) { return dsp_kern_get()->bound32(a, n, key, 0); }
size_t dsp_search_upper_bound_i32(const int32_t *a, size_t n, int32_t key) { return dsp_kern_get()->bound32(a, n, key, 1); }

void dsp_search_lower_bound_batch_i32(const int32_t *a, size_t n, const int32_t *q, size_t m, uint32_t *out)
{
    dsp_kern_get()->bound32_batch(a, n, q, m, out);
}

void dsp_search_lower_bound_batch_f32(const float *a, size_t n, const float *q, size_t m, uint32_t *out)
{
    size_t j = 0;
    if (n == 0) {
        for (; j < m; j++)
            out[j] = 0;
        return;
    }
    for (; j + 4 <= m; j += 4) {
        const float *b0 = a, *b1 = a, *b2 = a, *b3 = a;
        size_t len = n;
        while (len > 1) {
            size_t h = len / 2;
            b0 = b0[h] < q[j] ? b0 + h : b0;
            b1 = b1[h] < q[j + 1] ? b1 + h : b1;
            b2 = b2[h] < q[j + 2] ? b2 + h : b2;
            b3 = b3[h] < q[j + 3] ? b3 + h : b3;
            len -= h;
        }
        out[j] = (uint32_t)(b0 - a) + (*b0 < q[j]);
        out[j + 1] = (uint32_t)(b1 - a) + (*b1 < q[j + 1]);
        out[j + 2] = (uint32_t)(b2 - a) + (*b2 < q[j + 2]);
        out[j + 3] = (uint32_t)(b3 - a) + (*b3 < q[j + 3]);
    }
    for (; j < m; j++)
        out[j] = (uint32_t)dsp_search_lower_bound_f32(a, n, q[j]);
}

/* ---- static B-tree ----
 * Leaves: the array in blocks of 16. Internal level l (0 = root) node i has
 * children 17 i + c; key c of a node is the last (largest) element under
 * child c, so the child to descend into is the number of keys < query. */
static size_t btree_shape(size_t n, unsigned *levels, size_t *cnt)
{
    size_t nb = (n + 15) / 16, total = 0;
    unsigned h = 0;
    size_t c = nb;
    while (c > 1 && h < 7) {
        c = (c + 16) / 17;
        h++;
    }
    /* level sizes, top first */
    size_t s = nb;
    for (unsigned l = h; l-- > 0;) {
        s = (s + 16) / 17;
        cnt[l] = s;
        total += s;
    }
    *levels = h;
    return total;
}

size_t dsp_search_btree_bytes(size_t n)
{
    unsigned h;
    size_t cnt[8];
    return sizeof(struct dsp_search_btree) + 64 + 64 * btree_shape(n, &h, cnt);
}

dsp_search_btree *dsp_search_btree_build(void *mem, const int32_t *a, size_t n)
{
    struct dsp_search_btree *t = mem;
    size_t cnt[8];
    btree_shape(n, &t->levels, cnt);
    t->a = a;
    t->n = n;
    uintptr_t q = ((uintptr_t)mem + sizeof *t + 63) & ~(uintptr_t)63;
    t->nodes = (int32_t *)q;
    size_t off = 0;
    for (unsigned l = 0; l < t->levels; l++) {
        t->off[l] = off;
        off += cnt[l];
    }
    t->off[t->levels] = off;
    /* span of a child of a level-l node, in array elements */
    for (unsigned l = 0; l < t->levels; l++) {
        size_t span = 16;
        for (unsigned d = l + 1; d < t->levels; d++)
            span *= 17;
        for (size_t i = 0; i < cnt[l]; i++)
            for (int c = 0; c < 16; c++) {
                size_t child = 17 * i + (size_t)c, end = (child + 1) * span;
                int32_t key = INT32_MAX;
                if (child * span < n)
                    key = a[(end < n ? end : n) - 1];
                t->nodes[16 * (t->off[l] + i) + c] = key;
            }
    }
    return t;
}

size_t dsp_search_btree_lower_bound(const dsp_search_btree *t, int32_t key)
{
    return dsp_kern_get()->btree_lb(t, key);
}

void dsp_search_btree_lower_bound_batch(const dsp_search_btree *t, const int32_t *q, size_t m, uint32_t *out)
{
    dsp_kern_get()->btree_lb_batch(t, q, m, out);
}

/* ---- peaks ---- */
static int peak_end(const void *xv, size_t n, size_t i, int isf, int circ, double thr)
{
#define XV(j) (isf ? (double)((const float *)xv)[j] : (double)((const int32_t *)xv)[j])
    double v = XV(i);
    if (!(v > thr))
        return 0;
    if (n == 1)
        return 1;
    int has_l = i > 0 || circ, has_r = i + 1 < n || circ;
    size_t l = i > 0 ? i - 1 : n - 1, r = i + 1 < n ? i + 1 : 0;
    if (has_l && !(v > XV(l)))
        return 0;
    if (has_r && !(v >= XV(r)))
        return 0;
    return 1;
#undef XV
}

static size_t peaks(const void *x, size_t n, double thr, size_t min_dist, unsigned flags,
                    uint32_t *out, size_t max_peaks, int isf, int32_t ithr, float fthr)
{
    if (n == 0 || max_peaks == 0)
        return 0;
    const struct dsp_kern *K = dsp_kern_get();
    int circ = flags & DSP_SEARCH_CIRCULAR;
    uint32_t sb[256], *c = sb, *own = NULL;
    size_t cap = 256 - 2, nc;
    for (;;) {
        nc = 0;
        if (peak_end(x, n, 0, isf, circ, thr))
            c[nc++] = 0;
        size_t m = n >= 3 ? (isf ? K->peak_candf((const float *)x, n, fthr, c + nc, cap)
                                 : K->peak_cand32((const int32_t *)x, n, ithr, c + nc, cap)) : 0;
        if (m <= cap) {
            nc += m;
            break;
        }
        free(own);
        cap = n / 2 + 2;
        own = c = malloc((cap + 2) * sizeof *c);
        if (!c)
            return 0;
    }
    if (n >= 2 && peak_end(x, n, n - 1, isf, circ, thr))
        c[nc++] = (uint32_t)(n - 1);
    if (nc == 0) {
        free(own);
        return 0;
    }
    if (min_dist <= 1 && nc <= max_peaks) {
        memcpy(out, c, nc * sizeof *c);
        free(own);
        return nc;
    }
    /* greedy by height: rank (height desc, index asc) */
    int64_t pb[256], *p = nc <= 256 ? pb : malloc(nc * sizeof *p);
    uint8_t fb[256], *fl = nc <= 256 ? fb : malloc(nc);
    if (!p || !fl) {
        if (p != pb) free(p);
        if (fl != fb) free(fl);
        free(own);
        return 0;
    }
    for (size_t j = 0; j < nc; j++) {
        int32_t r;
        if (isf) {
            int32_t b;
            memcpy(&b, (const float *)x + c[j], 4);
            r = ~dsp_f2k(b);
        } else {
            r = ~((const int32_t *)x)[c[j]];
        }
        p[j] = (int64_t)((uint64_t)(int64_t)r << 32 | (uint32_t)j);
        fl[j] = 0;                     /* 0 open, 1 kept, 2 removed */
    }
    K->sort64(p, nc);
    size_t kept = 0;
    for (size_t t = 0; t < nc && kept < max_peaks; t++) {
        size_t j = (uint32_t)p[t];
        if (fl[j])
            continue;
        fl[j] = 1;
        kept++;
        if (min_dist <= 1)
            continue;
        /* remove open neighbours closer than min_dist (in index order) */
        for (size_t s = 1; s < nc; s++) {
            size_t q = j >= s ? j - s : (circ ? j + nc - s : SIZE_MAX);
            if (q == SIZE_MAX)
                break;
            size_t d = c[j] >= c[q] ? c[j] - c[q] : c[j] + n - c[q];
            if (circ && n - d < d)
                d = n - d;
            if (d >= min_dist)
                break;
            if (!fl[q])
                fl[q] = 2;
        }
        for (size_t s = 1; s < nc; s++) {
            size_t q = j + s < nc ? j + s : (circ ? j + s - nc : SIZE_MAX);
            if (q == SIZE_MAX)
                break;
            size_t d = c[q] >= c[j] ? c[q] - c[j] : c[q] + n - c[j];
            if (circ && n - d < d)
                d = n - d;
            if (d >= min_dist)
                break;
            if (!fl[q])
                fl[q] = 2;
        }
    }
    size_t w = 0;
    for (size_t j = 0; j < nc; j++)
        if (fl[j] == 1)
            out[w++] = c[j];
    if (p != pb) free(p);
    if (fl != fb) free(fl);
    free(own);
    return w;
}

size_t dsp_search_peaks_i32(const int32_t *x, size_t n, int32_t thr, size_t min_dist,
                            unsigned flags, uint32_t *idx, size_t max_peaks)
{
    return peaks(x, n, (double)thr, min_dist, flags, idx, max_peaks, 0, thr, 0.0f);
}

size_t dsp_search_peaks_f32(const float *x, size_t n, float thr, size_t min_dist,
                            unsigned flags, uint32_t *idx, size_t max_peaks)
{
    return peaks(x, n, (double)thr, min_dist, flags, idx, max_peaks, 1, 0, thr);
}
