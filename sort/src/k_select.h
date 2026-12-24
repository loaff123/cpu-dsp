/* Merge, L-best selection and the top-k filter scan; included by kern.c
 * once per variant. */

#if KNEON
/* Two ascending vectors -> the 4 smallest (lo) and 4 largest (hi), sorted. */
DSP_INLINE void merge44(V4 x, V4 y, V4 *lo, V4 *hi)
{
    REV4_DECL;
    V4 yr = REV4(y);
    V4 l = vminq_s32(x, yr), h = vmaxq_s32(x, yr);
    inreg2(&l, &h);
    unzip_regs(&l, &h);
    *lo = l;
    *hi = h;
}
#endif

static void K(merge32)(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out)
{
    const int32_t *ae = a + na, *be = b + nb;
    int32_t c[4];
    size_t nc = 0;
#if KNEON
    if (na >= 4 && nb >= 4) {
        V4 va = vld1q_s32(a), vb = vld1q_s32(b), lo, hi;
        a += 4;
        b += 4;
        for (;;) {
            merge44(va, vb, &lo, &hi);
            vst1q_s32(out, lo);
            out += 4;
            vb = hi;
            if (a + 4 > ae || b + 4 > be)
                break;
            int ta = *a <= *b;
            const int32_t *src = ta ? a : b;
            va = vld1q_s32(src);
            a += ta ? 4 : 0;
            b += ta ? 0 : 4;
        }
        vst1q_s32(c, vb);
        nc = 4;
    }
#endif
    /* three-way scalar tail: c[0..nc-1], a, b (key-only: ties are equal) */
    size_t ic = 0;
    while (ic < nc || a < ae || b < be) {
        int32_t best = INT32_MAX;
        int w = -1;
        if (ic < nc) { best = c[ic]; w = 0; }
        if (a < ae && (w < 0 || *a < best)) { best = *a; w = 1; }
        if (b < be && (w < 0 || *b < best)) { best = *b; w = 2; }
        *out++ = best;
        ic += w == 0;
        a += w == 1;
        b += w == 2;
    }
}

/* ---- SCL L-best ---- */

/* Slow path: any int32 metrics, 64-bit keys, insertion sort. */
static unsigned lbest_slow(const int32_t *m, unsigned n, unsigned L, uint8_t *keep, uint8_t *order)
{
    int64_t k[64];
    for (unsigned j = 0; j < n; j++) {
        int64_t x = (int64_t)((uint64_t)(int64_t)m[j] << 8) | j;
        unsigned i = j;
        while (i > 0 && k[i - 1] > x) {
            k[i] = k[i - 1];
            i--;
        }
        k[i] = x;
    }
    unsigned c = L < n ? L : n;
    if (keep) {
        memset(keep, 0, n);
        for (unsigned i = 0; i < c; i++)
            keep[k[i] & 255] = 1;
    }
    if (order)
        for (unsigned i = 0; i < c; i++)
            order[i] = (uint8_t)(k[i] & 255);
    return c;
}

/* n <= 4: ranks by pairwise compares (ties to the lower index). */
static unsigned lbest_tiny(const int32_t *m, unsigned n, unsigned L, uint8_t *keep, uint8_t *order)
{
    unsigned rank[4] = {0, 0, 0, 0};
    for (unsigned i = 0; i < n; i++)
        for (unsigned j = i + 1; j < n; j++) {
            unsigned lt = m[j] < m[i];          /* j before i? */
            rank[i] += lt;
            rank[j] += 1 - lt;
        }
    unsigned c = L < n ? L : n;
    for (unsigned j = 0; j < n; j++) {
        if (keep)
            keep[j] = rank[j] < c;
        if (order && rank[j] < c)
            order[rank[j]] = (uint8_t)j;
    }
    return c;
}

#if KNEON
static const int32_t lane_ix[64] __attribute__((aligned(16))) = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

/* 4R metrics (pads: copies of m[0], masked to INT32_MAX by index >= n).
 * Keys (m - min) << 6 | j are distinct. Returns 0 if the metric range
 * needs more than 25 bits (caller takes the slow path). */
DSP_INLINE unsigned lbest_R(const int32_t *m, unsigned n, unsigned L, uint8_t *keep, uint8_t *order, int R)
{
    V4 v[16], k[16];
#pragma GCC unroll 16
    for (int i = 0; i < R; i++)
        v[i] = vld1q_s32(m + 4 * i);
    /* common case: metrics in [0, 2^25) (SCL path metrics): keys
     * m << 6 | j directly; otherwise subtract the minimum first */
    V4 o = v[0];
#pragma GCC unroll 16
    for (int i = 1; i < R; i++)
        o = vorrq_s32(o, v[i]);
    V4 vlo = vdupq_n_s32(0);
    if (vmaxvq_u32(vreinterpretq_u32_s32(o)) >> 25) {
        V4 mn = v[0], mx = v[0];
#pragma GCC unroll 16
        for (int i = 1; i < R; i++) {
            mn = vminq_s32(mn, v[i]);
            mx = vmaxq_s32(mx, v[i]);
        }
        int32_t lo = vminvq_s32(mn), hi = vmaxvq_s32(mx);
        if ((int64_t)hi - lo >= (1 << 25))
            return 0;
        vlo = vdupq_n_s32(lo);
    }
    V4 vn = vdupq_n_s32((int32_t)n), pad = vdupq_n_s32(INT32_MAX);
#pragma GCC unroll 16
    for (int i = 0; i < R; i++) {
        V4 ix = vld1q_s32(lane_ix + 4 * i);
        k[i] = vsliq_n_s32(ix, vsubq_s32(v[i], vlo), 6);
        if ((unsigned)(4 * i + 4) > n)
            k[i] = vbslq_s32(vcgeq_s32(ix, vn), pad, k[i]);
        v[i] = k[i];
    }
    unsigned c = L < n ? L : n;
    int32_t thr;
    if (!order && 2 * R == (int)c) {
        /* L-best of 2L: the column merge leaves sorted runs P (lanes 0,1)
         * and Q (lanes 2,3) of L keys; the L smallest are min(P[i],
         * Q[L-1-i]), the threshold is their maximum */
        REV4_DECL;
        colsort(v, R);
        colmerge(v, R);
        V4 t = vminq_s32(v[0], REV4(v[R - 1]));
#pragma GCC unroll 8
        for (int j = 1; j < R / 2; j++)
            t = vmaxq_s32(t, vminq_s32(v[j], REV4(v[R - 1 - j])));
        thr = vmaxvq_s32(t);
    } else {
        V4 x[16];
        int32_t buf[64] __attribute__((aligned(16)));
        net_core(v, R, x);
#pragma GCC unroll 8
        for (int i = 0; i < R / 2; i++) {
            int32x4x2_t w = {{x[2 * i], x[2 * i + 1]}};
            vst2q_s32(buf + 8 * i, w);
        }
        thr = buf[c - 1];
        if (order)
            for (unsigned i = 0; i < c; i++)
                order[i] = (uint8_t)(buf[i] & 63);
    }
    if (keep) {
        V4 T = vdupq_n_s32(thr);
        uint8_t kb[64] __attribute__((aligned(16)));
        const uint8x16_t one = vdupq_n_u8(1);
#pragma GCC unroll 4
        for (int i = 0; i < R; i += 4) {
            uint16x8_t a = vcombine_u16(vmovn_u32(vcleq_s32(k[i], T)), vmovn_u32(vcleq_s32(i + 1 < R ? k[i + 1] : pad, T)));
            uint16x8_t b = vcombine_u16(vmovn_u32(vcleq_s32(i + 2 < R ? k[i + 2] : pad, T)), vmovn_u32(vcleq_s32(i + 3 < R ? k[i + 3] : pad, T)));
            uint8x16_t r = vandq_u8(vcombine_u8(vmovn_u16(a), vmovn_u16(b)), one);
            if (n >= (unsigned)(4 * i + 16))
                vst1q_u8(keep + 4 * i, r);
            else
                vst1q_u8(kb + 4 * i, r);
        }
        if (n & 15)
            for (unsigned j = n & ~15u; j < n; j++)
                keep[j] = kb[j];
    }
    return c;
}
#endif

static unsigned K(lbest)(const int32_t *m, unsigned n, unsigned L, uint8_t *keep, uint8_t *order)
{
    n = n > 64 ? 64 : n;
    L = L > 32 ? 32 : L;
    if (n == 0)
        return 0;
    if (L == 0) {
        if (keep)
            memset(keep, 0, n);
        return 0;
    }
    if (L >= n && !order) {
        if (keep)
            memset(keep, 1, n);
        return n;
    }
    if (n <= 4)
        return lbest_tiny(m, n, L, keep, order);
#if KNEON
    {
        const int32_t *src = m;
        int32_t buf[64] __attribute__((aligned(16)));
        unsigned R = n <= 8 ? 2 : n <= 16 ? 4 : n <= 32 ? 8 : 16;
        if (n != 4 * R) {
            V4 f = vdupq_n_s32(m[0]);
            for (unsigned i = 0; i < R; i++)
                vst1q_s32(buf + 4 * i, f);
            unsigned j = 0;
            for (; j + 4 <= n; j += 4)
                vst1q_s32(buf + j, vld1q_s32(m + j));
            if (j < n)
                vst1q_s32(buf + n - 4, vld1q_s32(m + n - 4));
            src = buf;
        }
        unsigned r;
        switch (R) {
        case 2: r = lbest_R(src, n, L, keep, order, 2); break;
        case 4: r = lbest_R(src, n, L, keep, order, 4); break;
        case 8: r = lbest_R(src, n, L, keep, order, 8); break;
        default: r = lbest_R(src, n, L, keep, order, 16); break;
        }
        if (r)
            return r;
        return lbest_slow(m, n, L, keep, order);
    }
#else
    int32_t mn = m[0], mx = m[0];
    for (unsigned j = 1; j < n; j++) {
        mn = m[j] < mn ? m[j] : mn;
        mx = m[j] > mx ? m[j] : mx;
    }
    if ((int64_t)mx - mn >= (1 << 25))
        return lbest_slow(m, n, L, keep, order);
    unsigned c = L < n ? L : n;
    int32_t s[64];
    for (unsigned j = 0; j < n; j++)
        s[j] = (int32_t)((uint32_t)(m[j] - mn) << 6 | j);
    netsort32(s, n);
    int32_t thr = s[c - 1];
    if (keep)
        for (unsigned j = 0; j < n; j++)
            keep[j] = (int32_t)((uint32_t)(m[j] - mn) << 6 | j) <= thr;
    if (order)
        for (unsigned i = 0; i < c; i++)
            order[i] = (uint8_t)(s[i] & 63);
    return c;
#endif
}

/* ---- top-k filter: first index with x[i] beyond thr ---- */
static size_t K(scan32)(const int32_t *x, size_t n, int32_t thr, int desc)
{
    size_t i = 0;
#if KNEON
    if (!desc) {
        for (; i + 32 <= n; i += 32) {
            const int32_t *p = x + i;
            V4 a = vminq_s32(vminq_s32(vld1q_s32(p), vld1q_s32(p + 4)), vminq_s32(vld1q_s32(p + 8), vld1q_s32(p + 12)));
            V4 b = vminq_s32(vminq_s32(vld1q_s32(p + 16), vld1q_s32(p + 20)), vminq_s32(vld1q_s32(p + 24), vld1q_s32(p + 28)));
            if (vminvq_s32(vminq_s32(a, b)) < thr)
                break;
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            const int32_t *p = x + i;
            V4 a = vmaxq_s32(vmaxq_s32(vld1q_s32(p), vld1q_s32(p + 4)), vmaxq_s32(vld1q_s32(p + 8), vld1q_s32(p + 12)));
            V4 b = vmaxq_s32(vmaxq_s32(vld1q_s32(p + 16), vld1q_s32(p + 20)), vmaxq_s32(vld1q_s32(p + 24), vld1q_s32(p + 28)));
            if (vmaxvq_s32(vmaxq_s32(a, b)) > thr)
                break;
        }
    }
#endif
    if (!desc) {
        for (; i < n; i++)
            if (x[i] < thr)
                return i;
    } else {
        for (; i < n; i++)
            if (x[i] > thr)
                return i;
    }
    return n;
}

static size_t K(scan16)(const int16_t *x, size_t n, int16_t thr, int desc)
{
    size_t i = 0;
#if KNEON
    if (!desc) {
        for (; i + 32 <= n; i += 32) {
            const int16_t *p = x + i;
            int16x8_t a = vminq_s16(vminq_s16(vld1q_s16(p), vld1q_s16(p + 8)), vminq_s16(vld1q_s16(p + 16), vld1q_s16(p + 24)));
            if (vminvq_s16(a) < thr)
                break;
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            const int16_t *p = x + i;
            int16x8_t a = vmaxq_s16(vmaxq_s16(vld1q_s16(p), vld1q_s16(p + 8)), vmaxq_s16(vld1q_s16(p + 16), vld1q_s16(p + 24)));
            if (vmaxvq_s16(a) > thr)
                break;
        }
    }
#endif
    if (!desc) {
        for (; i < n; i++)
            if (x[i] < thr)
                return i;
    } else {
        for (; i < n; i++)
            if (x[i] > thr)
                return i;
    }
    return n;
}

static size_t K(scanflt)(const float *x, size_t n, float thr, int desc)
{
    size_t i = 0;
#if KNEON
    /* fmin/fmax propagate NaN, so a block with a NaN stops the scan */
    if (!desc) {
        for (; i + 32 <= n; i += 32) {
            const float *p = x + i;
            float32x4_t a = vminq_f32(vminq_f32(vld1q_f32(p), vld1q_f32(p + 4)), vminq_f32(vld1q_f32(p + 8), vld1q_f32(p + 12)));
            float32x4_t b = vminq_f32(vminq_f32(vld1q_f32(p + 16), vld1q_f32(p + 20)), vminq_f32(vld1q_f32(p + 24), vld1q_f32(p + 28)));
            if (!(vminvq_f32(vminq_f32(a, b)) > thr))
                break;
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            const float *p = x + i;
            float32x4_t a = vmaxq_f32(vmaxq_f32(vld1q_f32(p), vld1q_f32(p + 4)), vmaxq_f32(vld1q_f32(p + 8), vld1q_f32(p + 12)));
            float32x4_t b = vmaxq_f32(vmaxq_f32(vld1q_f32(p + 16), vld1q_f32(p + 20)), vmaxq_f32(vld1q_f32(p + 24), vld1q_f32(p + 28)));
            if (!(vmaxvq_f32(vmaxq_f32(a, b)) < thr))
                break;
        }
    }
#endif
    if (!desc) {
        for (; i < n; i++)
            if (!(x[i] > thr))
                return i;
    } else {
        for (; i < n; i++)
            if (!(x[i] < thr))
                return i;
    }
    return n;
}
