/* Benchmark driver for instruction-trace cycle estimates (tools/mca_trace.py)
 * and for wall-clock timing on real hardware.
 *
 *   bench_sort <op> <n> [reps] [dist]     traced region: reps calls on fresh copies
 *   bench_sort time <op> <n> [reps] [dist] wall clock, ns per call
 *
 * The region between trace_begin() and trace_end() contains only the calls
 * (inputs are prepared before). dist: rand (default), small, sorted, few. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dsp/sort.h"
#include "internal.h"

__attribute__((noinline)) void trace_begin(void) { __asm__ volatile(""); }
__attribute__((noinline)) void trace_end(void) { __asm__ volatile(""); }

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static uint64_t gen1(const char *dist, size_t i, size_t n)
{
    uint64_t r = rnd();
    if (!strcmp(dist, "small")) return r % 64;
    if (!strcmp(dist, "sorted")) return i;
    if (!strcmp(dist, "few")) return r % 4;
    (void)n;
    return r;
}

/* polar decoder L-best (cpu-fec src/polar_dec.c keep8), as a baseline */
#if DSP_ARM
#include <arm_neon.h>
static inline void cx(int32x4_t *a, int32x4_t *b) { int32x4_t t = vminq_s32(*a, *b); *b = vmaxq_s32(*a, *b); *a = t; }
static inline int32x4_t rev4(int32x4_t v) { v = vrev64q_s32(v); return vextq_s32(v, v, 2); }
static inline void merge44(int32x4_t x, int32x4_t y, int32x4_t *lo, int32x4_t *hi)
{
    int32x4_t yr = rev4(y);
    int32x4_t l = vminq_s32(x, yr), h = vmaxq_s32(x, yr);
    int64x2_t l6 = vreinterpretq_s64_s32(l), h6 = vreinterpretq_s64_s32(h);
    int32x4_t p = vreinterpretq_s32_s64(vzip1q_s64(l6, h6)), q = vreinterpretq_s32_s64(vzip2q_s64(l6, h6));
    int32x4_t mn = vminq_s32(p, q), mx = vmaxq_s32(p, q);
    int32x4_t p2 = vtrn1q_s32(mn, mx), q2 = vtrn2q_s32(mn, mx);
    int32x4_t a = vminq_s32(p2, q2), b = vmaxq_s32(p2, q2);
    *lo = vzip1q_s32(a, b);
    *hi = vzip2q_s32(a, b);
}
__attribute__((noinline)) static void polar_keep8(const int32_t *cand, uint8_t *keep, int L)
{
    static const int32_t ix[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    int32x4_t k0 = vsliq_n_s32(vld1q_s32(ix), vld1q_s32(cand), 6);
    int32x4_t k1 = vsliq_n_s32(vld1q_s32(ix + 4), vld1q_s32(cand + 4), 6);
    int32x4_t k2 = vsliq_n_s32(vld1q_s32(ix + 8), vld1q_s32(cand + 8), 6);
    int32x4_t k3 = vsliq_n_s32(vld1q_s32(ix + 12), vld1q_s32(cand + 12), 6);
    int32x4_t v0 = k0, v1 = k1, v2 = k2, v3 = k3;
    cx(&v0, &v1); cx(&v2, &v3); cx(&v0, &v2); cx(&v1, &v3); cx(&v1, &v2);
    int32x4_t t0 = vtrn1q_s32(v0, v1), t1 = vtrn2q_s32(v0, v1), t2 = vtrn1q_s32(v2, v3), t3 = vtrn2q_s32(v2, v3);
#define TRN64(f, a, b) vreinterpretq_s32_s64(f(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
    int32x4_t r0 = TRN64(vtrn1q_s64, t0, t2), r1 = TRN64(vtrn1q_s64, t1, t3);
    int32x4_t r2 = TRN64(vtrn2q_s64, t0, t2), r3 = TRN64(vtrn2q_s64, t1, t3);
    int32x4_t alo, ahi, blo, bhi;
    merge44(r0, r1, &alo, &ahi);
    merge44(r2, r3, &blo, &bhi);
    int32x4_t m = L == 8 ? vmaxq_s32(vminq_s32(alo, rev4(bhi)), vminq_s32(ahi, rev4(blo))) : vminq_s32(alo, rev4(blo));
    int32x4_t thr = vdupq_n_s32(vmaxvq_s32(m));
    uint16x8_t c01 = vcombine_u16(vmovn_u32(vcleq_s32(k0, thr)), vmovn_u32(vcleq_s32(k1, thr)));
    uint16x8_t c23 = vcombine_u16(vmovn_u32(vcleq_s32(k2, thr)), vmovn_u32(vcleq_s32(k3, thr)));
    vst1q_u8(keep, vandq_u8(vcombine_u8(vmovn_u16(c01), vmovn_u16(c23)), vdupq_n_u8(1)));
}
#endif

/* cpu-fec's select_keep (polar_dec.c): keep8 for L = 4, 8, rank compares
 * for L = 2, insertion into the L best otherwise */
__attribute__((noinline)) static void polar_select(int32_t *cand, int nc, int L, uint8_t *keep)
{
    if (nc <= L) {
        for (int j = 0; j < nc; j++)
            keep[j] = 1;
        return;
    }
    if (L == 2) {
        int32_t k[4];
        for (int j = 0; j < 4; j++)
            k[j] = j < nc ? cand[j] << 6 | j : INT32_MAX;
        int c01 = k[1] < k[0], c02 = k[2] < k[0], c03 = k[3] < k[0];
        int c12 = k[2] < k[1], c13 = k[3] < k[1], c23 = k[3] < k[2];
        keep[0] = c01 + c02 + c03 < 2;
        keep[1] = 1 - c01 + c12 + c13 < 2;
        keep[2] = 2 - c02 - c12 + c23 < 2;
        keep[3] = 3 - c03 - c13 - c23 < 2;
        return;
    }
#if DSP_ARM
    if (L == 8 || L == 4) {
        for (int j = nc; j < 16; j++)
            cand[j] = (1 << 25) - 1;
        polar_keep8(cand, keep, L);
        return;
    }
#endif
    int32_t tv[33];
    int top[33], nt = 0;
    for (int j = 0; j < nc; j++) {
        int32_t c = cand[j];
        if (nt == L && c >= tv[nt - 1])
            continue;
        int k = nt < L ? nt++ : nt - 1;
        while (k > 0 && tv[k - 1] > c) {
            top[k] = top[k - 1];
            tv[k] = tv[k - 1];
            k--;
        }
        top[k] = j;
        tv[k] = c;
    }
    for (int j = 0; j < nc; j++)
        keep[j] = 0;
    for (int t = 0; t < nt; t++)
        keep[top[t]] = 1;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

int main(int argc, char **argv)
{
    int timing = argc > 1 && !strcmp(argv[1], "time");
    if (timing) { argv++; argc--; }
    if (argc < 3) {
        fprintf(stderr, "usage: bench_sort [time] op n [reps] [dist]\n");
        return 2;
    }
    const char *op = argv[1];
    size_t n = strtoul(argv[2], 0, 0), reps = argc > 3 ? strtoul(argv[3], 0, 0) : 1;
    const char *dist = argc > 4 ? argv[4] : "rand";
    /* searches: n sorted keys and reps queries, not reps copies */
    size_t total = !strncmp(op, "bound", 5) || !strncmp(op, "btree", 5) ? n + reps : n * reps;
    uint64_t *w = malloc(total * 8 + 64);
    for (size_t i = 0; i < total; i++)
        w[i] = gen1(dist, i % n, n);
    void *buf = malloc(total * 8 + 64), *tmp = malloc(dsp_sort_tmp_bytes(n, 8, 8));
    uint32_t *ix = malloc(total * 4 + 64);
    int32_t *i32 = buf; int64_t *i64 = buf; int16_t *i16 = buf; float *f32 = buf;
    uint8_t keep[64], ord[64];
    size_t sink = 0;
    int is64 = !strncmp(op, "sort_i64", 8) || !strncmp(op, "sort_f64", 8) || !strcmp(op, "qs_i64");
    for (size_t i = 0; i < total; i++) {
        if (is64) i64[i] = (int64_t)w[i];
        else if (!strncmp(op, "sort_i16", 8) || !strncmp(op, "topk_i16", 8) || !strcmp(op, "argmax_i16")) i16[i] = (int16_t)w[i];
        else if (strstr(op, "f32")) f32[i] = (float)(int32_t)w[i] * (1.0f / 65536);
        else i32[i] = (int32_t)w[i];
    }
    if (!strcmp(op, "lbest") || !strcmp(op, "polar_keep8") || !strcmp(op, "lbest_order") || !strcmp(op, "polar_select"))
        for (size_t i = 0; i < total; i++)
            i32[i] = (int32_t)(w[i] % 200000);
    if (!strncmp(op, "bound", 5) || !strncmp(op, "btree", 5)) {
        /* n sorted keys, reps queries */
        for (size_t i = 0; i < n; i++)
            i32[i] = (int32_t)(3 * i);
        for (size_t i = 0; i < reps; i++)
            ix[i] = (uint32_t)(w[i] % (3 * n + 3));
    }
    void *bt = NULL;
    dsp_search_btree *tree = NULL;
    if (!strncmp(op, "btree", 5)) {
        bt = malloc(dsp_search_btree_bytes(n));
        tree = dsp_search_btree_build(bt, i32, n);
    }
    unsigned L = (unsigned)(getenv("L") ? atoi(getenv("L")) : 8);
    size_t K = getenv("K") ? strtoul(getenv("K"), 0, 0) : 16;
    if (!strcmp(op, "merge_i32")) {    /* two sorted halves of n each (reps >= 2) */
        dsp_sort_i32(i32, n, 0, tmp);
        dsp_sort_i32(i32 + n, n, 0, tmp);
    }
    (void)dsp_sort_variant();          /* one-time CPU detection outside the region */
    static const char *const names[] = {"sort_i32", "qs_i32", "radix_i32", "sort_f32", "sort_i32_desc", "sort_i64", "qs_i64", "sort_i16", "pairs_i32_u32", "argsort_i32", "topk_i32", "topk_f32", "topk_i16", "nth_i32", "median_f32", "lbest", "lbest_order", "polar_keep8", "argmax_i32", "argmax_i16", "argmax_f32", "peaks_f32", "count_f32", "bound", "bound_batch", "btree", "btree_batch", "merge_i32", "polar_select"};
    int opc = -1;
    for (int i = 0; i < (int)(sizeof names / sizeof *names); i++)
        if (!strcmp(op, names[i]))
            opc = i;
    if (opc < 0) {
        fprintf(stderr, "unknown op %s\n", op);
        return 2;
    }
    double t0 = now();
    trace_begin();
#define EACH for (size_t r = 0; r < reps; r++)
    switch (opc) {
    case 0: EACH dsp_sort_i32(i32 + r * n, n, 0, tmp); break;
    case 1: EACH dsp_kern_get()->sort32(i32 + r * n, n); break;
    case 2: EACH dsp_radix32((uint32_t *)i32 + r * n, n, tmp, 0x80); break;
    case 3: EACH dsp_sort_f32(f32 + r * n, n, 0, tmp); break;
    case 4: EACH dsp_sort_i32(i32 + r * n, n, DSP_SORT_DESC, tmp); break;
    case 5: EACH dsp_sort_i64(i64 + r * n, n, 0, tmp); break;
    case 6: EACH dsp_kern_get()->sort64(i64 + r * n, n); break;
    case 7: EACH dsp_sort_i16(i16 + r * n, n, 0, tmp); break;
    case 8: EACH dsp_sort_pairs_i32_u32(i32 + r * n, ix + r * n, n, 0, tmp); break;
    case 9: EACH dsp_sort_argsort_i32(i32 + r * n, ix, n, 0, tmp); break;
    case 10: EACH sink += dsp_sort_topk_i32(i32 + r * n, n, K, DSP_SORT_DESC, NULL, ix); break;
    case 11: EACH sink += dsp_sort_topk_f32(f32 + r * n, n, K, DSP_SORT_DESC, NULL, ix); break;
    case 12: EACH sink += dsp_sort_topk_i16(i16 + r * n, n, K, DSP_SORT_DESC, NULL, ix); break;
    case 13: EACH sink += (size_t)dsp_sort_nth_i32(i32 + r * n, n, n / 2, 0); break;
    case 14: EACH sink += (size_t)dsp_sort_median_f32(f32 + r * n, n, tmp); break;
    case 15: EACH sink += dsp_sort_lbest_i32(i32 + r * n, (unsigned)n, L, keep, NULL); break;
    case 16: EACH sink += dsp_sort_lbest_i32(i32 + r * n, (unsigned)n, L, keep, ord); break;
#if DSP_ARM
    case 17: EACH polar_keep8(i32 + r * n, keep, (int)L); break;
#endif
    case 18: EACH sink += dsp_search_argmax_i32(i32 + r * n, n); break;
    case 19: EACH sink += dsp_search_argmax_i16(i16 + r * n, n); break;
    case 20: EACH sink += dsp_search_argmax_f32(f32 + r * n, n); break;
    case 21: EACH sink += dsp_search_peaks_f32(f32 + r * n, n, 30000.0f, 8, 0, ix, 64); break;
    case 22: EACH sink += dsp_search_count_gt_f32(f32 + r * n, n, 0.0f); break;
    case 23: EACH sink += dsp_search_lower_bound_i32(i32, n, (int32_t)ix[r]); break;
    case 24: dsp_search_lower_bound_batch_i32(i32, n, (int32_t *)ix, reps, ix + reps); break;
    case 25: EACH sink += dsp_search_btree_lower_bound(tree, (int32_t)ix[r]); break;
    case 26: dsp_search_btree_lower_bound_batch(tree, (int32_t *)ix, reps, ix + reps); break;
    case 27: EACH dsp_sort_merge_i32(i32, n, i32 + n, n, (int32_t *)tmp); break;
    case 28: EACH polar_select(i32 + r * n, (int)n, (int)L, keep); break;
    }
    trace_end();
    double t1 = now();
    if (timing)
        printf("%s n=%zu reps=%zu: %.1f ns/call\n", op, n, reps, (t1 - t0) / (double)reps);
    if (sink == 12345)
        printf("%zu\n", sink);
    free(w); free(buf); free(tmp); free(ix); free(bt);
    return 0;
}
