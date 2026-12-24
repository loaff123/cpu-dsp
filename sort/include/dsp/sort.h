/* dsp/sort.h: sorting, selection and searching primitives (cpu-dsp).
 *
 * Plain C11 API. On AArch64 the NEON kernels are chosen at run time per
 * core type (Cortex-A55-class in-order cores and out-of-order cores such as
 * the Cortex-A78 get differently scheduled code); elsewhere a portable
 * scalar implementation runs. All implementations return identical
 * results.
 *
 * Conventions
 * - flags: DSP_SORT_ASC (0) or DSP_SORT_DESC.
 * - Float keys sort by a total order: -NaN < -inf < ... < -0 < +0 < ... <
 *   +inf < +NaN (NaNs by sign, then by payload bits; the default NaN of
 *   Arm and x86 arithmetic is a positive NaN and sorts last). With this
 *   order equal keys are bitwise identical, so key-only sorts have no
 *   stability question.
 * - Pair sorts and argsorts are stable: equal keys keep their input
 *   order, also for DSP_SORT_DESC.
 * - Selection and search ties go to the lower index ("first occurrence"):
 *   top-k ranks by (key, index), argmax returns the first maximum.
 * - tmp: scratch memory or NULL. Functions that take tmp need at most
 *   dsp_sort_tmp_bytes(n, key bytes, value bytes) bytes. With NULL they
 *   allocate when they need to and fall back to an in-place algorithm if
 *   allocation fails; pass a buffer (16-byte aligned) to keep allocation
 *   out of a real-time path.
 * - Lengths are size_t; index outputs are uint32_t (n < 2^32), except the
 *   streaming top-k, which counts in uint64_t.
 */
#ifndef DSP_SORT_H
#define DSP_SORT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)   /* the library builds with -fvisibility=hidden */
#endif

#define DSP_SORT_ASC  0u
#define DSP_SORT_DESC 1u

/* Scratch bytes that any function taking `tmp` needs for n elements with
 * the given key and value (payload) sizes (value 0 for key-only). */
size_t dsp_sort_tmp_bytes(size_t n, size_t key_bytes, size_t val_bytes);

/* ---- Sorting: keys only, in place ---- */
void dsp_sort_i8(int8_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_u8(uint8_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_i16(int16_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_u16(uint16_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_i32(int32_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_u32(uint32_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_f32(float *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_i64(int64_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_u64(uint64_t *a, size_t n, unsigned flags, void *tmp);
void dsp_sort_f64(double *a, size_t n, unsigned flags, void *tmp);

/* ---- Sorting: key + value pairs, stable, in place ---- */
void dsp_sort_pairs_i32_u32(int32_t *key, uint32_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_u32_u32(uint32_t *key, uint32_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_f32_u32(float *key, uint32_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_i32_u64(int32_t *key, uint64_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_u32_u64(uint32_t *key, uint64_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_f32_u64(float *key, uint64_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_i64_u32(int64_t *key, uint32_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_u64_u32(uint64_t *key, uint32_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_f64_u32(double *key, uint32_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_i64_u64(int64_t *key, uint64_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_u64_u64(uint64_t *key, uint64_t *val, size_t n, unsigned flags, void *tmp);
void dsp_sort_pairs_f64_u64(double *key, uint64_t *val, size_t n, unsigned flags, void *tmp);

/* ---- Argsort: idx[0..n-1] = the stable sorting permutation of key ---- */
void dsp_sort_argsort_i16(const int16_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp);
void dsp_sort_argsort_i32(const int32_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp);
void dsp_sort_argsort_u32(const uint32_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp);
void dsp_sort_argsort_f32(const float *key, uint32_t *idx, size_t n, unsigned flags, void *tmp);
void dsp_sort_argsort_i64(const int64_t *key, uint32_t *idx, size_t n, unsigned flags, void *tmp);
void dsp_sort_argsort_f64(const double *key, uint32_t *idx, size_t n, unsigned flags, void *tmp);

/* ---- Selection ---- */

/* Top-k: the min(k, n) smallest (DSP_SORT_ASC) or largest (DSP_SORT_DESC)
 * elements of x, best first, ranked by (key, index): equal keys report the
 * lower index first. val and/or idx may be NULL. Returns min(k, n), or 0
 * if k > 32 and memory for 2k candidates cannot be allocated. x is not
 * modified. */
size_t dsp_sort_topk_i16(const int16_t *x, size_t n, size_t k, unsigned flags, int16_t *val, uint32_t *idx);
size_t dsp_sort_topk_i32(const int32_t *x, size_t n, size_t k, unsigned flags, int32_t *val, uint32_t *idx);
size_t dsp_sort_topk_u32(const uint32_t *x, size_t n, size_t k, unsigned flags, uint32_t *val, uint32_t *idx);
size_t dsp_sort_topk_f32(const float *x, size_t n, size_t k, unsigned flags, float *val, uint32_t *idx);

/* nth_element: reorders a so that a[k] is the element a full sort would put
 * there, a[0..k-1] <= a[k] <= a[k+1..n-1]; returns a[k]. Requires k < n. */
int32_t dsp_sort_nth_i32(int32_t *a, size_t n, size_t k, unsigned flags);
float dsp_sort_nth_f32(float *a, size_t n, size_t k, unsigned flags);
int64_t dsp_sort_nth_i64(int64_t *a, size_t n, size_t k, unsigned flags);

/* Partial sort: a[0..k-1] become the k smallest (largest) in sorted order;
 * the rest is unspecified. */
void dsp_sort_partial_i32(int32_t *a, size_t n, size_t k, unsigned flags);
void dsp_sort_partial_f32(float *a, size_t n, size_t k, unsigned flags);

/* Medians and quantiles of an unmodified input (copied to tmp, or to an
 * allocation if tmp is NULL; tmp needs n elements). Integer medians are
 * the lower median a[(n-1)/2] of the sorted data; the float median is the
 * mean of the two middle elements for even n. quantile_f32 interpolates
 * linearly between order statistics (q in [0,1]; numpy's default method).
 * Floats use the total order, so NaNs count as the largest (or smallest)
 * values. n must be >= 1. */
int16_t dsp_sort_median_i16(const int16_t *x, size_t n, void *tmp);
int32_t dsp_sort_median_i32(const int32_t *x, size_t n, void *tmp);
float dsp_sort_median_f32(const float *x, size_t n, void *tmp);
float dsp_sort_quantile_f32(const float *x, size_t n, float q, void *tmp);

/* Streaming top-k over a long input pushed in blocks (correlation outputs).
 * Indices count pushed elements from 0 across all pushes. A stream holds
 * one kind of key: integer pushes (i16, i32) may be mixed, f32 pushes may
 * not be mixed with them. */
typedef struct dsp_sort_stream dsp_sort_stream;
size_t dsp_sort_stream_bytes(size_t k);
dsp_sort_stream *dsp_sort_stream_init(void *mem, size_t k, unsigned flags);
void dsp_sort_stream_reset(dsp_sort_stream *s);
void dsp_sort_stream_push_i16(dsp_sort_stream *s, const int16_t *x, size_t n);
void dsp_sort_stream_push_i32(dsp_sort_stream *s, const int32_t *x, size_t n);
void dsp_sort_stream_push_f32(dsp_sort_stream *s, const float *x, size_t n);
/* Best first, ties to the lower index; returns the count (<= k). The
 * stream stays valid and can be pushed further. */
size_t dsp_sort_stream_get_i32(dsp_sort_stream *s, int32_t *val, uint64_t *idx);
size_t dsp_sort_stream_get_f32(dsp_sort_stream *s, float *val, uint64_t *idx);

/* L-best selection for SCL list decoding: among n <= 64 metrics (n is
 * typically 2L, two children per path), keep the min(L, n) smallest,
 * ties to the lower index, L <= 32. keep (may be NULL) gets keep[j] = 1
 * for kept j and 0 otherwise; order (may be NULL) gets the kept indices
 * in ascending (metric, index) order. Returns min(L, n). */
unsigned dsp_sort_lbest_i32(const int32_t *metric, unsigned n, unsigned L, uint8_t *keep, uint8_t *order);

/* ---- Merge and deduplication ---- */

/* Merge ascending a[0..na-1] and b[0..nb-1] into out (no overlap with the
 * inputs). Stable: of equal keys, those from a come first. Floats use the
 * total order. */
void dsp_sort_merge_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out);
void dsp_sort_merge_u32(const uint32_t *a, size_t na, const uint32_t *b, size_t nb, uint32_t *out);
void dsp_sort_merge_f32(const float *a, size_t na, const float *b, size_t nb, float *out);
void dsp_sort_merge_i64(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out);

/* Remove consecutive duplicates (bitwise equal) in place; returns the new
 * length. On sorted input this leaves the distinct values. */
size_t dsp_sort_unique_i16(int16_t *a, size_t n);
size_t dsp_sort_unique_i32(int32_t *a, size_t n);
size_t dsp_sort_unique_u32(uint32_t *a, size_t n);
size_t dsp_sort_unique_f32(float *a, size_t n);
size_t dsp_sort_unique_i64(int64_t *a, size_t n);

/* ---- Searching ---- */

/* argmax / argmin: index of the first maximum (minimum); 0 for n == 0.
 * Floats compare as IEEE numbers: NaNs are ignored (index 0 if all are
 * NaN) and -0 == +0. max/min also return the value. */
size_t dsp_search_argmax_i16(const int16_t *x, size_t n);
size_t dsp_search_argmax_i32(const int32_t *x, size_t n);
size_t dsp_search_argmax_f32(const float *x, size_t n);
size_t dsp_search_argmin_i16(const int16_t *x, size_t n);
size_t dsp_search_argmin_i32(const int32_t *x, size_t n);
size_t dsp_search_argmin_f32(const float *x, size_t n);
int16_t dsp_search_max_i16(const int16_t *x, size_t n, size_t *idx);
int32_t dsp_search_max_i32(const int32_t *x, size_t n, size_t *idx);
float dsp_search_max_f32(const float *x, size_t n, size_t *idx);
int16_t dsp_search_min_i16(const int16_t *x, size_t n, size_t *idx);
int32_t dsp_search_min_i32(const int32_t *x, size_t n, size_t *idx);
float dsp_search_min_f32(const float *x, size_t n, size_t *idx);

/* Peak search: local maxima above a threshold, at least min_dist apart.
 * A candidate is i with x[i] > thr, x[i] > x[i-1] and x[i] >= x[i+1]
 * (a plateau reports its first sample; the ends compare with their one
 * neighbour, or wrap around with DSP_SEARCH_CIRCULAR). With min_dist > 1,
 * candidates are taken greedily by height (ties to the lower index) and
 * each removes the not yet taken candidates closer than min_dist (circular
 * distance with DSP_SEARCH_CIRCULAR). If more than max_peaks remain, the
 * highest max_peaks are kept. idx gets the kept peaks in index order;
 * returns their number. */
#define DSP_SEARCH_CIRCULAR 1u
size_t dsp_search_peaks_i32(const int32_t *x, size_t n, int32_t thr, size_t min_dist,
                            unsigned flags, uint32_t *idx, size_t max_peaks);
size_t dsp_search_peaks_f32(const float *x, size_t n, float thr, size_t min_dist,
                            unsigned flags, uint32_t *idx, size_t max_peaks);

/* Binary search on an ascending array: lower_bound = first i with
 * a[i] >= key, upper_bound = first i with a[i] > key (n if none).
 * Floats compare as IEEE numbers (no NaNs in a or key). */
size_t dsp_search_lower_bound_i16(const int16_t *a, size_t n, int16_t key);
size_t dsp_search_lower_bound_i32(const int32_t *a, size_t n, int32_t key);
size_t dsp_search_lower_bound_u32(const uint32_t *a, size_t n, uint32_t key);
size_t dsp_search_lower_bound_f32(const float *a, size_t n, float key);
size_t dsp_search_lower_bound_i64(const int64_t *a, size_t n, int64_t key);
size_t dsp_search_upper_bound_i16(const int16_t *a, size_t n, int16_t key);
size_t dsp_search_upper_bound_i32(const int32_t *a, size_t n, int32_t key);
size_t dsp_search_upper_bound_u32(const uint32_t *a, size_t n, uint32_t key);
size_t dsp_search_upper_bound_f32(const float *a, size_t n, float key);
size_t dsp_search_upper_bound_i64(const int64_t *a, size_t n, int64_t key);
/* m queries at once (interleaved to hide load latency): out[j] =
 * lower_bound(a, n, q[j]). */
void dsp_search_lower_bound_batch_i32(const int32_t *a, size_t n, const int32_t *q, size_t m, uint32_t *out);
void dsp_search_lower_bound_batch_f32(const float *a, size_t n, const float *q, size_t m, uint32_t *out);

/* Static B-tree index over an ascending int32 array for repeated queries:
 * 16 keys (one 64-byte line) per node, 17 children, searched with NEON
 * compares; the leaves are the array itself, which must stay unchanged
 * and alive. dsp_search_btree_bytes(n) bytes of index memory (64-byte
 * alignment is best). Answers equal dsp_search_lower_bound_i32. */
typedef struct dsp_search_btree dsp_search_btree;
size_t dsp_search_btree_bytes(size_t n);
dsp_search_btree *dsp_search_btree_build(void *mem, const int32_t *a, size_t n);
size_t dsp_search_btree_lower_bound(const dsp_search_btree *t, int32_t key);
void dsp_search_btree_lower_bound_batch(const dsp_search_btree *t, const int32_t *q, size_t m, uint32_t *out);

/* Counting and threshold crossings. count_gt: number of x[i] > thr;
 * count_lt: x[i] < thr. crossings: indices i >= 1 with x[i-1] < thr <=
 * x[i] (upward crossings), at most max written; returns the number written. */
size_t dsp_search_count_gt_i16(const int16_t *x, size_t n, int16_t thr);
size_t dsp_search_count_gt_i32(const int32_t *x, size_t n, int32_t thr);
size_t dsp_search_count_gt_f32(const float *x, size_t n, float thr);
size_t dsp_search_count_lt_i16(const int16_t *x, size_t n, int16_t thr);
size_t dsp_search_count_lt_i32(const int32_t *x, size_t n, int32_t thr);
size_t dsp_search_count_lt_f32(const float *x, size_t n, float thr);
size_t dsp_search_crossings_i32(const int32_t *x, size_t n, int32_t thr, uint32_t *idx, size_t max);
size_t dsp_search_crossings_f32(const float *x, size_t n, float thr, uint32_t *idx, size_t max);

/* Histograms (hist is overwritten). hist_i16 bins (x - lo) >> shift,
 * clamped to [0, nbins-1]. */
void dsp_search_hist_u8(const uint8_t *x, size_t n, uint32_t hist[256]);
void dsp_search_hist_i16(const int16_t *x, size_t n, int32_t lo, unsigned shift, unsigned nbins, uint32_t *hist);

/* ---- Kernel selection (AArch64) ---- */
#define DSP_SORT_VARIANT_AUTO   0
#define DSP_SORT_VARIANT_INORDER 1    /* Cortex-A55-class schedule */
#define DSP_SORT_VARIANT_OOO    2     /* Cortex-A78-class schedule */
#define DSP_SORT_VARIANT_SCALAR 3     /* portable C (reference, testing) */
/* Force a variant for all threads (AUTO = per call from the current core's
 * type). Both variants give identical results on every core. */
void dsp_sort_set_variant(int variant);
/* Name of the variant a call from this thread would use now:
 * "a55", "a78" or "scalar". */
const char *dsp_sort_variant(void);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
