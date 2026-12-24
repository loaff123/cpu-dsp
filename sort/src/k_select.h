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

static unsigned K(lbest)(const int32_t *m, unsigned n, unsigned L, uint8_t *keep, uint8_t *order)
{
    if (n == 0)
        return 0;
    if (L >= n && !order) {
        if (keep)
            memset(keep, 1, n);
        return n;
    }
    int32_t mn = m[0], mx = m[0];
    for (unsigned j = 1; j < n; j++) {
        mn = m[j] < mn ? m[j] : mn;
        mx = m[j] > mx ? m[j] : mx;
    }
    /* keys (m - min) << 6 | j are distinct and fit in 31 bits */
    if ((int64_t)mx - mn >= (1 << 25))
        return lbest_slow(m, n, L, keep, order);
    unsigned c = L < n ? L : n;
#if KNEON
    int R = n <= 8 ? 2 : n <= 16 ? 4 : n <= 32 ? 8 : 16;
    V4 v[16];
    {
        static const int32_t ix[64] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
            22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
            43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
        V4 vmn = vdupq_n_s32(mn), pad = vdupq_n_s32(INT32_MAX);
        unsigned full = n / 4;
        for (int i = 0; i < R; i++) {
            if ((unsigned)i < full) {
                v[i] = vsliq_n_s32(vld1q_s32(ix + 4 * i), vsubq_s32(vld1q_s32(m + 4 * i), vmn), 6);
            } else if ((unsigned)i == full && (n & 3)) {
                int32_t t[4];
                for (unsigned j = 0; j < 4; j++)
                    t[j] = 4 * full + j < n ? (int32_t)((uint32_t)(m[4 * full + j] - mn) << 6 | (4 * full + j)) : INT32_MAX;
                v[i] = vld1q_s32(t);
            } else {
                v[i] = pad;
            }
        }
    }
    int32_t thr;
    if (!order && (unsigned)(2 * R) == c && n <= 4 * (unsigned)R) {
        /* L-best of 2L: after the column merge, P (lanes 0,1) and Q (lanes
         * 2,3) are sorted runs of L keys; the L smallest are min(P[i],
         * Q[L-1-i]) (bitonic split), the threshold their maximum. */
        REV4_DECL;
        V4 keys[16];
        for (int i = 0; i < R; i++)
            keys[i] = v[i];
        switch (R) {
        case 2: colsort(v, 2); colmerge(v, 2); break;
        case 4: colsort(v, 4); colmerge(v, 4); break;
        case 8: colsort(v, 8); colmerge(v, 8); break;
        default: colsort(v, 16); colmerge(v, 16); break;
        }
        V4 t = vminq_s32(v[0], REV4(v[R - 1]));
        for (int j = 1; j < R / 2; j++)
            t = vmaxq_s32(t, vminq_s32(v[j], REV4(v[R - 1 - j])));
        thr = vmaxvq_s32(t);
        if (keep) {
            V4 T = vdupq_n_s32(thr);
            for (unsigned i = 0; i < (n + 3) / 4; i++) {
                uint32x4_t le = vcleq_s32(keys[i], T);
                uint16x4_t h = vmovn_u32(le);
                uint8x8_t bb = vand_u8(vmovn_u16(vcombine_u16(h, h)), vdup_n_u8(1));
                if (4 * i + 4 <= n) {
                    vst1_lane_u32((uint32_t *)(void *)(keep + 4 * i), vreinterpret_u32_u8(bb), 0);
                } else {
                    for (unsigned j = 4 * i; j < n; j++) {
                        int32_t kj = (int32_t)((uint32_t)(m[j] - mn) << 6 | j);
                        keep[j] = kj <= thr;
                    }
                }
            }
        }
        return c;
    }
    /* general: full network sort of the keys */
    int32_t s[64];
    for (int i = 0; i < R; i++)
        vst1q_s32(s + 4 * i, v[i]);
    netsort32(s, (size_t)(4 * R));
    thr = s[c - 1];
    if (keep)
        for (unsigned j = 0; j < n; j++)
            keep[j] = (int32_t)((uint32_t)(m[j] - mn) << 6 | j) <= thr;
    if (order)
        for (unsigned i = 0; i < c; i++)
            order[i] = (uint8_t)(s[i] & 63);
    return c;
#else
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
