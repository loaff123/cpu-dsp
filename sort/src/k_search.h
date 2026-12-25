/* Search kernels; included by kern.c once per variant. */

/* ---- argmax / argmin (first occurrence) ----
 * Blocks are reduced to one value with independent accumulators; a block
 * is remembered only when strictly better, then rescanned for the first
 * position. dir 0: max, 1: min. */

#define ARGEXT_SCALAR(T, x, n, dir, start, bi, bv) do { \
        for (size_t j_ = (start); j_ < (n); j_++) { \
            T v_ = (x)[j_]; \
            if ((dir) ? v_ < (bv) : v_ > (bv)) { (bv) = v_; (bi) = j_; } \
        } \
    } while (0)

static size_t K(argext32)(const int32_t *x, size_t n, int dir)
{
    if (n == 0)
        return 0;
    size_t bi = 0, i = 0;
    int32_t bv = x[0];
#if KNEON
    size_t bb = SIZE_MAX;
    for (; i + 64 <= n; i += 64) {
        const int32_t *p = x + i;
        V4 a0 = vld1q_s32(p), a1 = vld1q_s32(p + 4), a2 = vld1q_s32(p + 8), a3 = vld1q_s32(p + 12);
        int32_t m;
        if (!dir) {
            for (int k = 16; k < 64; k += 16) {
                a0 = vmaxq_s32(a0, vld1q_s32(p + k));
                a1 = vmaxq_s32(a1, vld1q_s32(p + k + 4));
                a2 = vmaxq_s32(a2, vld1q_s32(p + k + 8));
                a3 = vmaxq_s32(a3, vld1q_s32(p + k + 12));
            }
            m = vmaxvq_s32(vmaxq_s32(vmaxq_s32(a0, a1), vmaxq_s32(a2, a3)));
            if (m > bv || bb == SIZE_MAX) { bv = m; bb = i; }
        } else {
            for (int k = 16; k < 64; k += 16) {
                a0 = vminq_s32(a0, vld1q_s32(p + k));
                a1 = vminq_s32(a1, vld1q_s32(p + k + 4));
                a2 = vminq_s32(a2, vld1q_s32(p + k + 8));
                a3 = vminq_s32(a3, vld1q_s32(p + k + 12));
            }
            m = vminvq_s32(vminq_s32(vminq_s32(a0, a1), vminq_s32(a2, a3)));
            if (m < bv || bb == SIZE_MAX) { bv = m; bb = i; }
        }
    }
    if (bb != SIZE_MAX) {
        bi = bb;
        while (x[bi] != bv)
            bi++;
    }
#endif
    ARGEXT_SCALAR(int32_t, x, n, dir, i, bi, bv);
    return bi;
}

static size_t K(argext16)(const int16_t *x, size_t n, int dir)
{
    if (n == 0)
        return 0;
    size_t bi = 0, i = 0;
    int16_t bv = x[0];
#if KNEON
    size_t bb = SIZE_MAX;
    for (; i + 128 <= n; i += 128) {
        const int16_t *p = x + i;
        int16x8_t a0 = vld1q_s16(p), a1 = vld1q_s16(p + 8), a2 = vld1q_s16(p + 16), a3 = vld1q_s16(p + 24);
        int16_t m;
        if (!dir) {
            for (int k = 32; k < 128; k += 32) {
                a0 = vmaxq_s16(a0, vld1q_s16(p + k));
                a1 = vmaxq_s16(a1, vld1q_s16(p + k + 8));
                a2 = vmaxq_s16(a2, vld1q_s16(p + k + 16));
                a3 = vmaxq_s16(a3, vld1q_s16(p + k + 24));
            }
            m = vmaxvq_s16(vmaxq_s16(vmaxq_s16(a0, a1), vmaxq_s16(a2, a3)));
            if (m > bv || bb == SIZE_MAX) { bv = m; bb = i; }
        } else {
            for (int k = 32; k < 128; k += 32) {
                a0 = vminq_s16(a0, vld1q_s16(p + k));
                a1 = vminq_s16(a1, vld1q_s16(p + k + 8));
                a2 = vminq_s16(a2, vld1q_s16(p + k + 16));
                a3 = vminq_s16(a3, vld1q_s16(p + k + 24));
            }
            m = vminvq_s16(vminq_s16(vminq_s16(a0, a1), vminq_s16(a2, a3)));
            if (m < bv || bb == SIZE_MAX) { bv = m; bb = i; }
        }
    }
    if (bb != SIZE_MAX) {
        bi = bb;
        while (x[bi] != bv)
            bi++;
    }
#endif
    ARGEXT_SCALAR(int16_t, x, n, dir, i, bi, bv);
    return bi;
}

/* Floats: NaNs never win (IEEE compares are false), -0 == +0. */
static size_t argextf_ref(const float *x, size_t n, int dir)
{
    size_t bi = 0;
    int found = 0;
    float bv = 0;
    for (size_t j = 0; j < n; j++) {
        float v = x[j];
        if (v != v)
            continue;
        if (!found || (dir ? v < bv : v > bv)) {
            bv = v;
            bi = j;
            found = 1;
        }
    }
    return bi;
}

static size_t K(argextf)(const float *x, size_t n, int dir)
{
#if KNEON
    if (n >= 64) {
        size_t i = 0, bb = SIZE_MAX;
        float bv = dir ? __builtin_inff() : -__builtin_inff();
        for (; i + 64 <= n; i += 64) {
            const float *p = x + i;
            float32x4_t a0 = vld1q_f32(p), a1 = vld1q_f32(p + 4), a2 = vld1q_f32(p + 8), a3 = vld1q_f32(p + 12);
            float m;
            if (!dir) {
                for (int k = 16; k < 64; k += 16) {
                    a0 = vmaxnmq_f32(a0, vld1q_f32(p + k));
                    a1 = vmaxnmq_f32(a1, vld1q_f32(p + k + 4));
                    a2 = vmaxnmq_f32(a2, vld1q_f32(p + k + 8));
                    a3 = vmaxnmq_f32(a3, vld1q_f32(p + k + 12));
                }
                m = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(a0, a1), vmaxnmq_f32(a2, a3)));
                if (m > bv) { bv = m; bb = i; }
            } else {
                for (int k = 16; k < 64; k += 16) {
                    a0 = vminnmq_f32(a0, vld1q_f32(p + k));
                    a1 = vminnmq_f32(a1, vld1q_f32(p + k + 4));
                    a2 = vminnmq_f32(a2, vld1q_f32(p + k + 8));
                    a3 = vminnmq_f32(a3, vld1q_f32(p + k + 12));
                }
                m = vminnmvq_f32(vminnmq_f32(vminnmq_f32(a0, a1), vminnmq_f32(a2, a3)));
                if (m < bv) { bv = m; bb = i; }
            }
        }
        /* blocks of only NaNs and infinities equal to the start value are
         * left to the scalar pass */
        if (bb == SIZE_MAX)
            return argextf_ref(x, n, dir);
        size_t bi = bb;
        while (!(x[bi] == bv))
            bi++;
        for (size_t j = i; j < n; j++) {
            float v = x[j];
            if (dir ? v < bv : v > bv) {
                bv = v;
                bi = j;
            }
        }
        /* an earlier +-inf equal to the start value in a block not taken */
        if ((dir ? bv == __builtin_inff() : bv == -__builtin_inff()))
            return argextf_ref(x, n, dir);
        return bi;
    }
#endif
    return argextf_ref(x, n, dir);
}

/* ---- counts ---- */
static size_t K(count32)(const int32_t *x, size_t n, int32_t thr, int dir)
{
    size_t i = 0, c = 0;
#if KNEON
    V4 T = vdupq_n_s32(thr);
    uint32x4_t c0 = vdupq_n_u32(0), c1 = c0;
    for (; i + 8 <= n; i += 8) {
        V4 a = vld1q_s32(x + i), b = vld1q_s32(x + i + 4);
        c0 = vsubq_u32(c0, dir ? vcltq_s32(a, T) : vcgtq_s32(a, T));
        c1 = vsubq_u32(c1, dir ? vcltq_s32(b, T) : vcgtq_s32(b, T));
    }
    c = vaddlvq_u32(c0) + vaddlvq_u32(c1);
#endif
    for (; i < n; i++)
        c += dir ? x[i] < thr : x[i] > thr;
    return c;
}

static size_t K(count16)(const int16_t *x, size_t n, int16_t thr, int dir)
{
    size_t i = 0, c = 0;
#if KNEON
    int16x8_t T = vdupq_n_s16(thr);
    while (i + 16 <= n) {
        size_t e = n - i > 16 * 2048 ? i + 16 * 2048 : n;   /* int16 lanes: <= 4096 per lane */
        uint16x8_t c0 = vdupq_n_u16(0), c1 = c0;
        for (; i + 16 <= e; i += 16) {
            int16x8_t a = vld1q_s16(x + i), b = vld1q_s16(x + i + 8);
            c0 = vsubq_u16(c0, dir ? vcltq_s16(a, T) : vcgtq_s16(a, T));
            c1 = vsubq_u16(c1, dir ? vcltq_s16(b, T) : vcgtq_s16(b, T));
        }
        c += vaddlvq_u16(c0) + vaddlvq_u16(c1);
    }
#endif
    for (; i < n; i++)
        c += dir ? x[i] < thr : x[i] > thr;
    return c;
}

static size_t K(countf)(const float *x, size_t n, float thr, int dir)
{
    size_t i = 0, c = 0;
#if KNEON
    float32x4_t T = vdupq_n_f32(thr);
    uint32x4_t c0 = vdupq_n_u32(0), c1 = c0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
        c0 = vsubq_u32(c0, dir ? vcltq_f32(a, T) : vcgtq_f32(a, T));
        c1 = vsubq_u32(c1, dir ? vcltq_f32(b, T) : vcgtq_f32(b, T));
    }
    c = vaddlvq_u32(c0) + vaddlvq_u32(c1);
#endif
    for (; i < n; i++)
        c += dir ? x[i] < thr : x[i] > thr;
    return c;
}

/* ---- binary search ---- */
#define BS_STEP(base, len, key, upper) do { \
        size_t h_ = (len) / 2; \
        int g_ = (upper) ? (base)[h_] <= (key) : (base)[h_] < (key); \
        (base) = g_ ? (base) + h_ : (base); \
        (len) -= h_; \
    } while (0)

static size_t K(bound32)(const int32_t *a, size_t n, int32_t key, int upper)
{
#if KNEON
    if (n <= 64) {           /* count instead of search: no dependent loads */
        size_t c = 0, i = 0;
        V4 T = vdupq_n_s32(key);
        uint32x4_t acc = vdupq_n_u32(0);
        for (; i + 4 <= n; i += 4)
            acc = vsubq_u32(acc, upper ? vcleq_s32(vld1q_s32(a + i), T) : vcltq_s32(vld1q_s32(a + i), T));
        c = vaddvq_u32(acc);
        for (; i < n; i++)
            c += upper ? a[i] <= key : a[i] < key;
        return c;
    }
#endif
    if (n == 0)
        return 0;
    const int32_t *base = a;
    size_t len = n;
    while (len > 1) {
        size_t h = len / 2;
        if (len > 4096) {
            __builtin_prefetch(base + h / 2);
            __builtin_prefetch(base + h + h / 2);
        }
        int g = upper ? base[h] <= key : base[h] < key;
        base = g ? base + h : base;
        len -= h;
    }
    return (size_t)(base - a) + (upper ? *base <= key : *base < key);
}

static void K(bound32_batch)(const int32_t *a, size_t n, const int32_t *q, size_t m, uint32_t *out)
{
    size_t j = 0;
    if (n == 0) {
        for (; j < m; j++)
            out[j] = 0;
        return;
    }
    for (; j + 8 <= m; j += 8) {
        const int32_t *b0 = a, *b1 = a, *b2 = a, *b3 = a, *b4 = a, *b5 = a, *b6 = a, *b7 = a;
        int32_t q0 = q[j], q1 = q[j + 1], q2 = q[j + 2], q3 = q[j + 3];
        int32_t q4 = q[j + 4], q5 = q[j + 5], q6 = q[j + 6], q7 = q[j + 7];
        size_t len = n;
        while (len > 1) {
            size_t h = len / 2;
            b0 = b0[h] < q0 ? b0 + h : b0;
            b1 = b1[h] < q1 ? b1 + h : b1;
            b2 = b2[h] < q2 ? b2 + h : b2;
            b3 = b3[h] < q3 ? b3 + h : b3;
            b4 = b4[h] < q4 ? b4 + h : b4;
            b5 = b5[h] < q5 ? b5 + h : b5;
            b6 = b6[h] < q6 ? b6 + h : b6;
            b7 = b7[h] < q7 ? b7 + h : b7;
            len -= h;
        }
        out[j] = (uint32_t)(b0 - a) + (*b0 < q0);
        out[j + 1] = (uint32_t)(b1 - a) + (*b1 < q1);
        out[j + 2] = (uint32_t)(b2 - a) + (*b2 < q2);
        out[j + 3] = (uint32_t)(b3 - a) + (*b3 < q3);
        out[j + 4] = (uint32_t)(b4 - a) + (*b4 < q4);
        out[j + 5] = (uint32_t)(b5 - a) + (*b5 < q5);
        out[j + 6] = (uint32_t)(b6 - a) + (*b6 < q6);
        out[j + 7] = (uint32_t)(b7 - a) + (*b7 < q7);
    }
    for (; j < m; j++)
        out[j] = (uint32_t)K(bound32)(a, n, q[j], 0);
}

/* ---- static B-tree ---- */
DSP_INLINE unsigned node_rank(const int32_t *nd, int32_t key)
{
#if KNEON
    V4 T = vdupq_n_s32(key);
    uint32x4_t c0 = vcltq_s32(vld1q_s32(nd), T), c1 = vcltq_s32(vld1q_s32(nd + 4), T);
    uint32x4_t c2 = vcltq_s32(vld1q_s32(nd + 8), T), c3 = vcltq_s32(vld1q_s32(nd + 12), T);
    uint32x4_t s = vaddq_u32(vaddq_u32(c0, c1), vaddq_u32(c2, c3));
    return (unsigned)-(int)vaddvq_u32(s);
#else
    unsigned c = 0;
    for (int j = 0; j < 16; j++)
        c += nd[j] < key;
    return c;
#endif
}

static size_t K(btree_lb)(const struct dsp_search_btree *t, int32_t key)
{
    size_t idx = 0;
    for (unsigned l = 0; l < t->levels; l++) {
        idx = idx * 17 + node_rank(t->nodes + 16 * (t->off[l] + idx), key);
        size_t cnt = l + 1 < t->levels ? t->off[l + 2] - t->off[l + 1] : (t->n + 15) / 16;
        idx = idx < cnt ? idx : cnt - 1;
    }
    size_t s = 16 * idx;
    if (s + 16 <= t->n)
        return s + node_rank(t->a + s, key);
    size_t c = s;
    while (c < t->n && t->a[c] < key)
        c++;
    return c;
}

/* four queries descend together, so their node loads overlap */
static void K(btree_lb_batch)(const struct dsp_search_btree *t, const int32_t *q, size_t m, uint32_t *out)
{
    size_t j = 0;
    size_t nb = (t->n + 15) / 16;
    for (; j + 4 <= m && t->n >= 16; j += 4) {
        size_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (unsigned l = 0; l < t->levels; l++) {
            const int32_t *nd = t->nodes + 16 * t->off[l];
            size_t cnt = l + 1 < t->levels ? t->off[l + 2] - t->off[l + 1] : nb;
            i0 = i0 * 17 + node_rank(nd + 16 * i0, q[j]);
            i1 = i1 * 17 + node_rank(nd + 16 * i1, q[j + 1]);
            i2 = i2 * 17 + node_rank(nd + 16 * i2, q[j + 2]);
            i3 = i3 * 17 + node_rank(nd + 16 * i3, q[j + 3]);
            i0 = i0 < cnt ? i0 : cnt - 1;
            i1 = i1 < cnt ? i1 : cnt - 1;
            i2 = i2 < cnt ? i2 : cnt - 1;
            i3 = i3 < cnt ? i3 : cnt - 1;
        }
        size_t ii[4] = {i0, i1, i2, i3};
        for (int k = 0; k < 4; k++) {
            size_t s0 = 16 * ii[k];
            if (s0 + 16 <= t->n) {
                out[j + k] = (uint32_t)(s0 + node_rank(t->a + s0, q[j + k]));
            } else {
                size_t c = s0;
                while (c < t->n && t->a[c] < q[j + k])
                    c++;
                out[j + k] = (uint32_t)c;
            }
        }
    }
    for (; j < m; j++)
        out[j] = (uint32_t)K(btree_lb)(t, q[j]);
}

/* ---- peak candidates: x[i] > thr, x[i] > x[i-1], x[i] >= x[i+1],
 * 1 <= i <= n-2 ---- */
#define PEAK_SCALAR(x, i, thr) ((x)[i] > (thr) && (x)[i] > (x)[(i) - 1] && (x)[i] >= (x)[(i) + 1])

static size_t K(peak_cand32)(const int32_t *x, size_t n, int32_t thr, uint32_t *idx, size_t cap)
{
    size_t c = 0, i = 1;
    if (n < 3)
        return 0;
#if KNEON
    V4 T = vdupq_n_s32(thr);
    for (; i + 17 <= n; i += 16) {
        const int32_t *p = x + i;
        V4 v0 = vld1q_s32(p), v1 = vld1q_s32(p + 4), v2 = vld1q_s32(p + 8), v3 = vld1q_s32(p + 12);
        if (vmaxvq_s32(vmaxq_s32(vmaxq_s32(v0, v1), vmaxq_s32(v2, v3))) <= thr)
            continue;
        for (int k = 0; k < 16; k += 4) {
            V4 v = vld1q_s32(p + k), pv = vld1q_s32(p + k - 1), nx = vld1q_s32(p + k + 1);
            uint32x4_t mk = vandq_u32(vandq_u32(vcgtq_s32(v, T), vcgtq_s32(v, pv)), vcgeq_s32(v, nx));
            uint64_t b = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(mk)), 0);
            while (b) {
                unsigned l = (unsigned)__builtin_ctzll(b) >> 4;
                if (c == cap)
                    return cap + 1;
                idx[c++] = (uint32_t)(i + k + l);
                b &= ~(0xffffull << (16 * l));
            }
        }
    }
#endif
    for (; i + 1 < n; i++)
        if (PEAK_SCALAR(x, i, thr)) {
            if (c == cap)
                return cap + 1;
            idx[c++] = (uint32_t)i;
        }
    return c;
}

static size_t K(peak_candf)(const float *x, size_t n, float thr, uint32_t *idx, size_t cap)
{
    size_t c = 0, i = 1;
    if (n < 3)
        return 0;
#if KNEON
    float32x4_t T = vdupq_n_f32(thr);
    for (; i + 17 <= n; i += 16) {
        const float *p = x + i;
        float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4), v2 = vld1q_f32(p + 8), v3 = vld1q_f32(p + 12);
        /* maxnm ignores NaN; a NaN never passes x > thr anyway */
        if (!(vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3))) > thr))
            continue;
        for (int k = 0; k < 16; k += 4) {
            float32x4_t v = vld1q_f32(p + k), pv = vld1q_f32(p + k - 1), nx = vld1q_f32(p + k + 1);
            uint32x4_t mk = vandq_u32(vandq_u32(vcgtq_f32(v, T), vcgtq_f32(v, pv)), vcgeq_f32(v, nx));
            uint64_t b = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(mk)), 0);
            while (b) {
                unsigned l = (unsigned)__builtin_ctzll(b) >> 4;
                if (c == cap)
                    return cap + 1;
                idx[c++] = (uint32_t)(i + k + l);
                b &= ~(0xffffull << (16 * l));
            }
        }
    }
#endif
    for (; i + 1 < n; i++)
        if (PEAK_SCALAR(x, i, thr)) {
            if (c == cap)
                return cap + 1;
            idx[c++] = (uint32_t)i;
        }
    return c;
}
