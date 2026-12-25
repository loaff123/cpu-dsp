/* int64 sorting kernels; included by kern.c once per variant.
 *
 * NEON has no 64-bit min/max: a compare-exchange is cmgt + mov + 2 bit
 * (2 ops per key pair on 2 lanes) against cmp + 2 csel on the integer
 * side, which both cores issue at least twice as wide. So the 64-bit
 * networks are scalar and branchless; the partition is NEON (2 lanes). */

#define S64_CE(x, y) do { int64_t lo_ = (x) < (y) ? (x) : (y); (y) = (x) < (y) ? (y) : (x); (x) = lo_; } while (0)

DSP_INLINE void net64_16(int64_t *v)
{
    S64_CE(v[0], v[13]); S64_CE(v[1], v[12]); S64_CE(v[2], v[15]); S64_CE(v[3], v[14]);
    S64_CE(v[4], v[8]); S64_CE(v[5], v[6]); S64_CE(v[7], v[11]); S64_CE(v[9], v[10]);
    S64_CE(v[0], v[5]); S64_CE(v[1], v[7]); S64_CE(v[2], v[9]); S64_CE(v[3], v[4]);
    S64_CE(v[6], v[13]); S64_CE(v[8], v[14]); S64_CE(v[10], v[15]); S64_CE(v[11], v[12]);
    S64_CE(v[0], v[1]); S64_CE(v[2], v[3]); S64_CE(v[4], v[5]); S64_CE(v[6], v[8]);
    S64_CE(v[7], v[9]); S64_CE(v[10], v[11]); S64_CE(v[12], v[13]); S64_CE(v[14], v[15]);
    S64_CE(v[0], v[2]); S64_CE(v[1], v[3]); S64_CE(v[4], v[10]); S64_CE(v[5], v[11]);
    S64_CE(v[6], v[7]); S64_CE(v[8], v[9]); S64_CE(v[12], v[14]); S64_CE(v[13], v[15]);
    S64_CE(v[1], v[2]); S64_CE(v[3], v[12]); S64_CE(v[4], v[6]); S64_CE(v[5], v[7]);
    S64_CE(v[8], v[10]); S64_CE(v[9], v[11]); S64_CE(v[13], v[14]);
    S64_CE(v[1], v[4]); S64_CE(v[2], v[6]); S64_CE(v[5], v[8]); S64_CE(v[7], v[10]);
    S64_CE(v[9], v[13]); S64_CE(v[11], v[14]);
    S64_CE(v[2], v[4]); S64_CE(v[3], v[6]); S64_CE(v[9], v[12]); S64_CE(v[11], v[13]);
    S64_CE(v[3], v[5]); S64_CE(v[6], v[8]); S64_CE(v[7], v[9]); S64_CE(v[10], v[12]);
    S64_CE(v[3], v[4]); S64_CE(v[5], v[6]); S64_CE(v[7], v[8]); S64_CE(v[9], v[10]);
    S64_CE(v[11], v[12]);
    S64_CE(v[6], v[7]); S64_CE(v[8], v[9]);
}

DSP_INLINE void net64_8(int64_t *v)
{
    S64_CE(v[0], v[2]); S64_CE(v[1], v[3]); S64_CE(v[4], v[6]); S64_CE(v[5], v[7]);
    S64_CE(v[0], v[4]); S64_CE(v[1], v[5]); S64_CE(v[2], v[6]); S64_CE(v[3], v[7]);
    S64_CE(v[0], v[1]); S64_CE(v[2], v[3]); S64_CE(v[4], v[5]); S64_CE(v[6], v[7]);
    S64_CE(v[2], v[4]); S64_CE(v[3], v[5]);
    S64_CE(v[1], v[4]); S64_CE(v[3], v[6]);
    S64_CE(v[1], v[2]); S64_CE(v[3], v[4]); S64_CE(v[5], v[6]);
}

static void netsort64(int64_t *a, size_t n)
{
    if (n < 2)
        return;
    if (n <= 4) {
        int64_t x0 = a[0], x1 = a[1];
        if (n == 2) { S64_CE(x0, x1); a[0] = x0; a[1] = x1; return; }
        int64_t x2 = a[2];
        if (n == 3) {
            S64_CE(x0, x2); S64_CE(x0, x1); S64_CE(x1, x2);
            a[0] = x0; a[1] = x1; a[2] = x2;
            return;
        }
        int64_t x3 = a[3];
        S64_CE(x0, x1); S64_CE(x2, x3); S64_CE(x0, x2); S64_CE(x1, x3); S64_CE(x1, x2);
        a[0] = x0; a[1] = x1; a[2] = x2; a[3] = x3;
        return;
    }
    if (n <= 8) {
        int64_t v[8];
        for (size_t i = 0; i < 8; i++)
            v[i] = i < n ? a[i] : INT64_MAX;
        net64_8(v);
        for (size_t i = 0; i < n; i++)
            a[i] = v[i];
        return;
    }
    if (n <= 16) {
        int64_t v[16];
        for (size_t i = 0; i < 16; i++)
            v[i] = i < n ? a[i] : INT64_MAX;
        net64_16(v);
        for (size_t i = 0; i < n; i++)
            a[i] = v[i];
        return;
    }
    /* 17..32: two sorted 16s and a merge */
    int64_t v[16], w[16];
    for (size_t i = 0; i < 16; i++) {
        v[i] = a[i];
        w[i] = 16 + i < n ? a[16 + i] : INT64_MAX;
    }
    net64_16(v);
    net64_16(w);
    size_t i = 0, j = 0;
    for (size_t o = 0; o < n; o++) {
        int tv = j >= 16 || (i < 16 && v[i] <= w[j]);
        a[o] = tv ? v[i] : w[j];
        i += tv;
        j += !tv;
    }
}

#if KNEON
typedef int64x2_t V2;

static const uint8_t perm2[4][16] __attribute__((aligned(64))) = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}};

DSP_INLINE unsigned mask2(uint64x2_t m)
{
    uint64_t b = vget_lane_u64(vreinterpret_u64_u32(vmovn_u64(m)), 0);
    return (unsigned)((b & 1) | ((b >> 31) & 2));
}

#define PSTORE2(x) do { \
        uint64x2_t m_ = le ? vcleq_s64(x, P) : vcltq_s64(x, P); \
        unsigned i_ = mask2(m_); \
        V2 y_ = vreinterpretq_s64_u8(vqtbl1q_u8(vreinterpretq_u8_s64(x), vld1q_u8(perm2[i_]))); \
        unsigned c_ = (i_ & 1) + (i_ >> 1); \
        vst1q_s64(wl, y_); \
        vst1q_s64(wr - 2, y_); \
        wl += c_; \
        wr -= 2 - c_; \
    } while (0)

/* As part32, with 2-lane vectors: 8 keys held per side, 8 read per step. */
static size_t part64(int64_t *a, size_t n, int64_t pv, int le)
{
    const V2 P = vdupq_n_s64(pv);
    V2 s0 = vld1q_s64(a), s1 = vld1q_s64(a + 2), s2 = vld1q_s64(a + 4), s3 = vld1q_s64(a + 6);
    V2 s4 = vld1q_s64(a + n - 8), s5 = vld1q_s64(a + n - 6), s6 = vld1q_s64(a + n - 4), s7 = vld1q_s64(a + n - 2);
    int64_t *rl = a + 8, *rr = a + n - 8, *wl = a, *wr = a + n;
    while (rr - rl >= 8) {
        int left = (rl - wl) <= (wr - rr);
        const int64_t *src = left ? rl : rr - 8;
        rl += left ? 8 : 0;
        rr -= left ? 0 : 8;
        V2 x0 = vld1q_s64(src), x1 = vld1q_s64(src + 2), x2 = vld1q_s64(src + 4), x3 = vld1q_s64(src + 6);
        PSTORE2(x0);
        PSTORE2(x1);
        PSTORE2(x2);
        PSTORE2(x3);
    }
    /* tail: read it all first; once nothing is unread, [wl, wr) is free */
    int64_t tl[8];
    size_t nt = (size_t)(rr - rl);
    for (size_t i = 0; i < nt; i++)
        tl[i] = rl[i];
    for (size_t i = 0; i < nt; i++) {
        int64_t x = tl[i];
        int go = le ? x <= pv : x < pv;
        if (go)
            *wl++ = x;
        else
            *--wr = x;
    }
    PSTORE2(s0); PSTORE2(s1); PSTORE2(s2); PSTORE2(s3);
    PSTORE2(s4); PSTORE2(s5); PSTORE2(s6); PSTORE2(s7);
    return (size_t)(wl - a);
}
#undef PSTORE2

#else

static size_t part64(int64_t *a, size_t n, int64_t pv, int le)
{
    size_t i = 0, j = n;
    for (;;) {
        while (i < j && (le ? a[i] <= pv : a[i] < pv))
            i++;
        while (i < j && !(le ? a[j - 1] <= pv : a[j - 1] < pv))
            j--;
        if (i >= j)
            return i;
        int64_t t = a[i];
        a[i] = a[j - 1];
        a[j - 1] = t;
        i++;
        j--;
    }
}
#endif

#define LEAF64 32

static void heap64(int64_t *a, size_t n)
{
    for (size_t s = n / 2; s-- > 0;) {
        size_t r = s;
        int64_t x = a[r];
        for (size_t c; (c = 2 * r + 1) < n; r = c) {
            if (c + 1 < n && a[c + 1] > a[c])
                c++;
            if (a[c] <= x)
                break;
            a[r] = a[c];
        }
        a[r] = x;
    }
    for (size_t e = n; e-- > 1;) {
        int64_t x = a[e];
        a[e] = a[0];
        size_t r = 0;
        for (size_t c; (c = 2 * r + 1) < e; r = c) {
            if (c + 1 < e && a[c + 1] > a[c])
                c++;
            if (a[c] <= x)
                break;
            a[r] = a[c];
        }
        a[r] = x;
    }
}

static int64_t pivot64(const int64_t *a, size_t n)
{
    int64_t s[16];
    size_t step = n / 16;
    for (size_t i = 0; i < 16; i++)
        s[i] = a[i * step + step / 2];
    netsort64(s, 16);
    return s[8];
}

static void qs64(int64_t *a, size_t n, unsigned depth)
{
    while (n > LEAF64) {
        if (depth-- == 0) {
            heap64(a, n);
            return;
        }
        int64_t p = pivot64(a, n);
        size_t m = part64(a, n, p, 0);
        if (m == 0) {
            m = part64(a, n, p, 1);
            a += m;
            n -= m;
            continue;
        }
        if (m < n - m) {
            qs64(a, m, depth);
            a += m;
            n -= m;
        } else {
            qs64(a + m, n - m, depth);
            n = m;
        }
    }
    netsort64(a, n);
}

static void K(sort64)(int64_t *a, size_t n)
{
    if (n <= LEAF64)
        netsort64(a, n);
    else
        qs64(a, n, 2 * ilog2z(n) + 4);
}

static void K(nth64)(int64_t *a, size_t n, size_t k)
{
    unsigned budget = 2 * ilog2z(n) + 4;
    while (n > LEAF64) {
        if (budget-- == 0) {
            K(sort64)(a, n);
            return;
        }
        int64_t p = pivot64(a, n);
        size_t m = part64(a, n, p, 0);
        if (m == 0) {
            m = part64(a, n, p, 1);
            if (k < m)
                return;
            a += m;
            n -= m;
            k -= m;
            continue;
        }
        if (k < m) {
            n = m;
        } else {
            a += m;
            n -= m;
            k -= m;
        }
    }
    netsort64(a, n);
}

/* Stable branchless scalar merge (used for 64-bit keys). */
static void K(merge64)(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out)
{
    const int64_t *ae = a + na, *be = b + nb;
    while (a < ae && b < be) {
        int64_t x = *a, y = *b;
        int ta = x <= y;
        *out++ = ta ? x : y;
        a += ta;
        b += !ta;
    }
    while (a < ae)
        *out++ = *a++;
    while (b < be)
        *out++ = *b++;
}
