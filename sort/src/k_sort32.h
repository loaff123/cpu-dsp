/* int32 sorting kernels: in-register sorting networks (2..64 keys) and an
 * in-place vectorized quicksort; included by kern.c once per variant.
 *
 * Network structure for R = 2, 4, 8, 16 registers (N = 4R keys):
 *  1. column sort: an optimal R-input network across registers (min/max
 *     on whole registers) sorts the four lanes as columns of R keys;
 *  2. column merge: lanes 0+1 and lanes 2+3 are merged without leaving
 *     the column layout: the flip step pairs register j with the lane-
 *     swapped (rev64) register R-1-j, trn1/trn2 put the low and high
 *     halves in lanes 0/1 (2/3), and the half-cleaners are again whole-
 *     register min/max. Result: two sorted runs of 2R keys, P in lanes
 *     0,1 and Q in lanes 2,3, column-major;
 *  3. 4x4 transposes turn P and Q into row layout (4 consecutive keys per
 *     register);
 *  4. one bitonic merge of P and reversed Q: register-level levels down to
 *     distance 4, then distances 2 and 1 inside register pairs (trn), and
 *     the final interleave is done by st2 on the way to memory.
 * 64 keys: 120 + 104 + 32 + 136 = 392 NEON ops (A55: 1/cycle).
 */

#if KNEON
typedef int32x4_t V4;

#define CE4(a, b) do { V4 t_ = vminq_s32(a, b); (b) = vmaxq_s32(a, b); (a) = t_; } while (0)

static const uint8_t rev4_idx[16] = {12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3};

/* Full lane reversal with one TBL: 1 cycle on the A55, and 0.5 cycles of
 * either pipe on A76/A78-class cores (rev64 + ext would be two ops). LLVM
 * 21's -mcpu=cortex-a78 model is the Cortex-A57 one, which charges TBL and
 * ZIP 1.5 cycles; the Neoverse N1 model and Arm's A78 optimization guide
 * give 0.5, so the A78 variant uses TBL and ZIP too. */
#define REV4_DECL const uint8x16_t ridx_ = vld1q_u8(rev4_idx)
#define REV4(v) vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(v), ridx_))
#define TRN64A(a, b) vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
#define TRN64B(a, b) vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))

/* 1. optimal column networks */
DSP_INLINE void colsort(V4 *v, int R)
{
    if (R == 2) {
        CE4(v[0], v[1]);
    } else if (R == 4) {
        CE4(v[0], v[1]); CE4(v[2], v[3]); CE4(v[0], v[2]); CE4(v[1], v[3]); CE4(v[1], v[2]);
    } else if (R == 8) {
        CE4(v[0], v[2]); CE4(v[1], v[3]); CE4(v[4], v[6]); CE4(v[5], v[7]);
        CE4(v[0], v[4]); CE4(v[1], v[5]); CE4(v[2], v[6]); CE4(v[3], v[7]);
        CE4(v[0], v[1]); CE4(v[2], v[3]); CE4(v[4], v[5]); CE4(v[6], v[7]);
        CE4(v[2], v[4]); CE4(v[3], v[5]);
        CE4(v[1], v[4]); CE4(v[3], v[6]);
        CE4(v[1], v[2]); CE4(v[3], v[4]); CE4(v[5], v[6]);
    } else {
        CE4(v[0], v[13]); CE4(v[1], v[12]); CE4(v[2], v[15]); CE4(v[3], v[14]);
        CE4(v[4], v[8]); CE4(v[5], v[6]); CE4(v[7], v[11]); CE4(v[9], v[10]);
        CE4(v[0], v[5]); CE4(v[1], v[7]); CE4(v[2], v[9]); CE4(v[3], v[4]);
        CE4(v[6], v[13]); CE4(v[8], v[14]); CE4(v[10], v[15]); CE4(v[11], v[12]);
        CE4(v[0], v[1]); CE4(v[2], v[3]); CE4(v[4], v[5]); CE4(v[6], v[8]);
        CE4(v[7], v[9]); CE4(v[10], v[11]); CE4(v[12], v[13]); CE4(v[14], v[15]);
        CE4(v[0], v[2]); CE4(v[1], v[3]); CE4(v[4], v[10]); CE4(v[5], v[11]);
        CE4(v[6], v[7]); CE4(v[8], v[9]); CE4(v[12], v[14]); CE4(v[13], v[15]);
        CE4(v[1], v[2]); CE4(v[3], v[12]); CE4(v[4], v[6]); CE4(v[5], v[7]);
        CE4(v[8], v[10]); CE4(v[9], v[11]); CE4(v[13], v[14]);
        CE4(v[1], v[4]); CE4(v[2], v[6]); CE4(v[5], v[8]); CE4(v[7], v[10]);
        CE4(v[9], v[13]); CE4(v[11], v[14]);
        CE4(v[2], v[4]); CE4(v[3], v[6]); CE4(v[9], v[12]); CE4(v[11], v[13]);
        CE4(v[3], v[5]); CE4(v[6], v[8]); CE4(v[7], v[9]); CE4(v[10], v[12]);
        CE4(v[3], v[4]); CE4(v[5], v[6]); CE4(v[7], v[8]); CE4(v[9], v[10]);
        CE4(v[11], v[12]);
        CE4(v[6], v[7]); CE4(v[8], v[9]);
    }
}

/* 2. merge columns 0+1 and 2+3 in column layout */
DSP_INLINE void colmerge(V4 *v, int R)
{
#pragma GCC unroll 16
    for (int j = 0; j < R / 2; j++) {
        V4 t = vrev64q_s32(v[R - 1 - j]);
        V4 m = vminq_s32(v[j], t), M = vmaxq_s32(v[j], t);
        v[j] = vtrn1q_s32(m, M);
        v[R - 1 - j] = vtrn2q_s32(m, M);
    }
#pragma GCC unroll 16
    for (int d = R / 2; d >= 1; d >>= 1)
#pragma GCC unroll 16
        for (int i = 0; i < R; i++)
            if (!(i & d))
                CE4(v[i], v[i + d]);
}

/* 3. column layout -> rows: P[0..R/2-1], Q[0..R/2-1] */
DSP_INLINE void torows(V4 *v, int R, V4 *P, V4 *Q)
{
    if (R == 2) {
        P[0] = vzip1q_s32(v[0], v[1]);
        Q[0] = vzip2q_s32(v[0], v[1]);
        return;
    }
    int q = R / 4;
#pragma GCC unroll 4
    for (int b = 0; b < q; b++) {
        V4 t0 = vtrn1q_s32(v[4 * b], v[4 * b + 1]), t1 = vtrn2q_s32(v[4 * b], v[4 * b + 1]);
        V4 t2 = vtrn1q_s32(v[4 * b + 2], v[4 * b + 3]), t3 = vtrn2q_s32(v[4 * b + 2], v[4 * b + 3]);
        P[b] = TRN64A(t0, t2);         /* lane 0: first half of P */
        P[q + b] = TRN64A(t1, t3);     /* lane 1: second half of P */
        Q[b] = TRN64B(t0, t2);
        Q[q + b] = TRN64B(t1, t3);
    }
}

/* Distances 2 and 1 inside two registers; returns them de-interleaved
 * (a = (A0 A2 B0 B2), b = (A1 A3 B1 B3)): st2 or zip restores order. */
DSP_INLINE void inreg2(V4 *a, V4 *b)
{
    V4 p = TRN64A(*a, *b), q = TRN64B(*a, *b);
    V4 mn = vminq_s32(p, q), mx = vmaxq_s32(p, q);
    V4 s = vtrn1q_s32(mn, mx), u = vtrn2q_s32(mn, mx);
    *a = vminq_s32(s, u);
    *b = vmaxq_s32(s, u);
}

DSP_INLINE void unzip_regs(V4 *a, V4 *b)
{
    V4 x = vzip1q_s32(*a, *b), y = vzip2q_s32(*a, *b);
    *a = x;
    *b = y;
}

/* 4. bitonic merge of row runs P (K regs) and Q (K regs) into x[0..2K-1],
 * leaving each register pair (x[2i], x[2i+1]) de-interleaved. */
DSP_INLINE void rowmerge(const V4 *P, const V4 *Q, int K, V4 *x)
{
    REV4_DECL;
#pragma GCC unroll 8
    for (int j = 0; j < K; j++) {
        V4 t = REV4(Q[K - 1 - j]);
        x[j] = vminq_s32(P[j], t);
        x[K + j] = vmaxq_s32(P[j], t);
    }
#pragma GCC unroll 8
    for (int d = K / 2; d >= 1; d >>= 1)
#pragma GCC unroll 16
        for (int i = 0; i < 2 * K; i++)
            if (!(i & d))
                CE4(x[i], x[i + d]);
#pragma GCC unroll 8
    for (int i = 0; i < K; i++)
        inreg2(&x[2 * i], &x[2 * i + 1]);
}

/* Sorts the 4R keys in v[] into x[] (register pairs de-interleaved). */
DSP_INLINE void net_core(V4 *v, int R, V4 *x)
{
    V4 P[8], Q[8];
    colsort(v, R);
    colmerge(v, R);
    torows(v, R, P, Q);
    rowmerge(P, Q, R / 2, x);
}

/* n == 4R: direct loads and st2 stores. Otherwise the keys go through an
 * aligned stack buffer padded with INT32_MAX (vector copies with one
 * overlapping tail; n >= 5): no per-register branches, and the extra
 * loads and stores use the memory pipes, which the network leaves idle. */
DSP_INLINE void net_run(int32_t *a, size_t n, int R)
{
    V4 v[16], x[16];
    if (n == (size_t)(4 * R)) {
#pragma GCC unroll 16
        for (int i = 0; i < R; i++)
            v[i] = vld1q_s32(a + 4 * i);
        net_core(v, R, x);
#pragma GCC unroll 8
        for (int i = 0; i < R / 2; i++) {
            int32x4x2_t w = {{x[2 * i], x[2 * i + 1]}};
            vst2q_s32(a + 8 * i, w);
        }
        return;
    }
    int32_t buf[64] __attribute__((aligned(16)));
    V4 pad = vdupq_n_s32(INT32_MAX);
#pragma GCC unroll 16
    for (int i = 0; i < R; i++)
        vst1q_s32(buf + 4 * i, pad);
    size_t j = 0;
    for (; j + 4 <= n; j += 4)
        vst1q_s32(buf + j, vld1q_s32(a + j));
    if (j < n)
        vst1q_s32(buf + n - 4, vld1q_s32(a + n - 4));
#pragma GCC unroll 16
    for (int i = 0; i < R; i++)
        v[i] = vld1q_s32(buf + 4 * i);
    net_core(v, R, x);
#pragma GCC unroll 8
    for (int i = 0; i < R / 2; i++) {
        int32x4x2_t w = {{x[2 * i], x[2 * i + 1]}};
        vst2q_s32(buf + 8 * i, w);
    }
    for (j = 0; j + 4 <= n; j += 4)
        vst1q_s32(a + j, vld1q_s32(buf + j));
    if (j < n)
        vst1q_s32(a + n - 4, vld1q_s32(buf + n - 4));
}

static DSP_NOINLINE void net8(int32_t *a, size_t n)  { net_run(a, n, 2); }
static DSP_NOINLINE void net16(int32_t *a, size_t n) { net_run(a, n, 4); }
static DSP_NOINLINE void net32(int32_t *a, size_t n) { net_run(a, n, 8); }
static DSP_NOINLINE void net64(int32_t *a, size_t n) { net_run(a, n, 16); }

#define S_CE(x, y) do { int32_t lo_ = (x) < (y) ? (x) : (y); (y) = (x) < (y) ? (y) : (x); (x) = lo_; } while (0)

/* Sort n <= 64 keys in place. */
static void netsort32(int32_t *a, size_t n)
{
    if (n <= 4) {
        if (n < 2)
            return;
        int32_t x0 = a[0], x1 = a[1];
        if (n == 2) { S_CE(x0, x1); a[0] = x0; a[1] = x1; return; }
        int32_t x2 = a[2];
        if (n == 3) {
            S_CE(x0, x2); S_CE(x0, x1); S_CE(x1, x2);
            a[0] = x0; a[1] = x1; a[2] = x2;
            return;
        }
        int32_t x3 = a[3];
        S_CE(x0, x1); S_CE(x2, x3); S_CE(x0, x2); S_CE(x1, x3); S_CE(x1, x2);
        a[0] = x0; a[1] = x1; a[2] = x2; a[3] = x3;
        return;
    }
    if (n <= 8)
        net8(a, n);
    else if (n <= 16)
        net16(a, n);
    else if (n <= 32)
        net32(a, n);
    else
        net64(a, n);
}

/* ---- partition ---- */

static const uint8_t perm4[16][16] __attribute__((aligned(64))) = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {4,5,6,7,0,1,2,3,8,9,10,11,12,13,14,15},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {8,9,10,11,0,1,2,3,4,5,6,7,12,13,14,15},
    {0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15},
    {4,5,6,7,8,9,10,11,0,1,2,3,12,13,14,15},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11},
    {0,1,2,3,12,13,14,15,4,5,6,7,8,9,10,11},
    {4,5,6,7,12,13,14,15,0,1,2,3,8,9,10,11},
    {0,1,2,3,4,5,6,7,12,13,14,15,8,9,10,11},
    {8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7},
    {0,1,2,3,8,9,10,11,12,13,14,15,4,5,6,7},
    {4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}};
static const uint8_t lstep4[16] = {0, 4, 4, 8, 4, 8, 8, 12, 4, 8, 8, 12, 8, 12, 12, 16};
static const int8_t rstep4[16] = {-16, -12, -12, -8, -12, -8, -8, -4, -12, -8, -8, -4, -8, -4, -4, 0};

/* Writes the left lanes of x at *wl and the right lanes ending at *wr;
 * i_ is the 4-bit lane mask. */
/* wl and wr4 = wr - 4 advance by byte steps from tables (4c and 4c - 16) */
#define PSTORE_I(x, i_) do { \
        V4 y_ = vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(x), vld1q_u8(perm4[i_]))); \
        vst1q_s32(wl, y_); \
        vst1q_s32(wr4, y_); \
        wl = (int32_t *)(void *)((char *)wl + lstep4[i_]); \
        wr4 = (int32_t *)(void *)((char *)wr4 + rstep4[i_]); \
    } while (0)

static const uint32_t mbits[16] __attribute__((aligned(16))) = {
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768};

#define PMASK(x) (le ? vcleq_s32(x, P) : vcltq_s32(x, P))
/* one vector: and with lane bits + ADDV gives the 4-bit index */
#define PSTORE(x) do { \
        unsigned i1_ = vaddvq_u32(vandq_u32(PMASK(x), W0)); \
        PSTORE_I(x, i1_); \
    } while (0)

/* Partitions a[0..n-1] (n >= 32) into x < p (le: x <= p) on the left;
 * returns the left count. In place: the first and last 16 keys are held in
 * registers so that every full-vector store lands in already-read space;
 * each step reads 16 keys from the side with less free space. */
static size_t part32_small(int32_t *a, size_t n, int32_t pv, int le)
{
    const V4 P = vdupq_n_s32(pv);
    const uint32x4_t W0 = vld1q_u32(mbits), W1 = vld1q_u32(mbits + 4);
    const uint32x4_t W2 = vld1q_u32(mbits + 8), W3 = vld1q_u32(mbits + 12);
    V4 s0 = vld1q_s32(a), s1 = vld1q_s32(a + 4), s2 = vld1q_s32(a + 8), s3 = vld1q_s32(a + 12);
    V4 s4 = vld1q_s32(a + n - 16), s5 = vld1q_s32(a + n - 12), s6 = vld1q_s32(a + n - 8), s7 = vld1q_s32(a + n - 4);
    int32_t *rl = a + 16, *rr = a + n - 16, *wl = a, *wr4 = a + n - 4;
#define wr (wr4 + 4)
    while (rr - rl >= 16) {
        /* read from the side with less space. A55: branch-free (a
         * mispredict costs more than the select chain on an in-order
         * core); A78: a branch, which lets the out-of-order core run ahead
         * of the pointer updates */
#if KA55
        intptr_t left = -(intptr_t)((rl - wl) <= (wr - rr));
        const int32_t *src = (const int32_t *)(((intptr_t)rl & left) | ((intptr_t)(rr - 16) & ~left));
        rl += 16 & left;
        rr -= 16 & ~left;
#else
        const int32_t *src;
        if ((rl - wl) <= (wr - rr)) {
            src = rl;
            rl += 16;
        } else {
            rr -= 16;
            src = rr;
        }
#endif
        V4 x0 = vld1q_s32(src), x1 = vld1q_s32(src + 4), x2 = vld1q_s32(src + 8), x3 = vld1q_s32(src + 12);
        /* the four 4-bit lane masks in one ADDV */
        uint32x4_t m = vaddq_u32(vaddq_u32(vandq_u32(PMASK(x0), W0), vandq_u32(PMASK(x1), W1)),
                                 vaddq_u32(vandq_u32(PMASK(x2), W2), vandq_u32(PMASK(x3), W3)));
        unsigned b = vaddvq_u32(m);
        PSTORE_I(x0, b & 15);
        PSTORE_I(x1, (b >> 4) & 15);
        PSTORE_I(x2, (b >> 8) & 15);
        PSTORE_I(x3, b >> 12);
    }
    while (rr - rl >= 4) {
        intptr_t left = -(intptr_t)((rl - wl) <= (wr - rr));
        const int32_t *src = (const int32_t *)(((intptr_t)rl & left) | ((intptr_t)(rr - 4) & ~left));
        rl += 4 & left;
        rr -= 4 & ~left;
        V4 x0 = vld1q_s32(src);
        PSTORE(x0);
    }
    /* tail: read it all first; once nothing is unread, [wl, wr) is free */
    int32_t tl[8];
    size_t nt = (size_t)(rr - rl);
    for (size_t i = 0; i < nt; i++)
        tl[i] = rl[i];
    for (size_t i = 0; i < nt; i++) {
        int32_t x = tl[i];
        int go = le ? x <= pv : x < pv;
        if (go)
            *wl++ = x;
        else
            *(wr4-- + 3) = x;
    }
    PSTORE(s0); PSTORE(s1); PSTORE(s2); PSTORE(s3);
    PSTORE(s4); PSTORE(s5); PSTORE(s6); PSTORE(s7);
#undef wr
    return (size_t)(wl - a);
}

/* n >= 128: software-pipelined. 32 keys from each end are copied to a
 * stack buffer (64 free slots), so the next 16-key block can be loaded and
 * its masks computed while the current block is stored; its side is
 * chosen from counts taken before the current block's stores. An
 * exhaustive adversarial check (every split of every vector) shows 64
 * saved keys keep >= 4 free slots on both sides at every store (32 do
 * not). */
static size_t part32(int32_t *a, size_t n, int32_t pv, int le)
{
    if (n < 128)
        return part32_small(a, n, pv, le);
    const V4 P = vdupq_n_s32(pv);
    const uint32x4_t W0 = vld1q_u32(mbits), W1 = vld1q_u32(mbits + 4);
    const uint32x4_t W2 = vld1q_u32(mbits + 8), W3 = vld1q_u32(mbits + 12);
    int32_t sv[64] __attribute__((aligned(16)));
    for (int i = 0; i < 32; i += 4) {
        vst1q_s32(sv + i, vld1q_s32(a + i));
        vst1q_s32(sv + 32 + i, vld1q_s32(a + n - 32 + i));
    }
    int32_t *rl = a + 48, *rr = a + n - 32, *wl = a, *wr4 = a + n - 4;
#define wr (wr4 + 4)
    V4 c0 = vld1q_s32(a + 32), c1 = vld1q_s32(a + 36), c2 = vld1q_s32(a + 40), c3 = vld1q_s32(a + 44);
#define MASKS(x0, x1, x2, x3) vaddvq_u32(vaddq_u32(vaddq_u32(vandq_u32(PMASK(x0), W0), vandq_u32(PMASK(x1), W1)), \
                                                    vaddq_u32(vandq_u32(PMASK(x2), W2), vandq_u32(PMASK(x3), W3))))
    unsigned b = MASKS(c0, c1, c2, c3);
    while (rr - rl >= 16) {
        const int32_t *src;
#if KA55
        intptr_t left = -(intptr_t)((rl - wl) <= (wr - rr));
        src = (const int32_t *)(((intptr_t)rl & left) | ((intptr_t)(rr - 16) & ~left));
        rl += 16 & left;
        rr -= 16 & ~left;
#else
        if ((rl - wl) <= (wr - rr)) {
            src = rl;
            rl += 16;
        } else {
            rr -= 16;
            src = rr;
        }
#endif
        V4 n0 = vld1q_s32(src), n1 = vld1q_s32(src + 4), n2 = vld1q_s32(src + 8), n3 = vld1q_s32(src + 12);
        unsigned nb = MASKS(n0, n1, n2, n3);
        PSTORE_I(c0, b & 15);
        PSTORE_I(c1, (b >> 4) & 15);
        PSTORE_I(c2, (b >> 8) & 15);
        PSTORE_I(c3, b >> 12);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        b = nb;
    }
    PSTORE_I(c0, b & 15);
    PSTORE_I(c1, (b >> 4) & 15);
    PSTORE_I(c2, (b >> 8) & 15);
    PSTORE_I(c3, b >> 12);
#undef MASKS
    while (rr - rl >= 4) {
        const int32_t *src;
        if ((rl - wl) <= (wr - rr)) {
            src = rl;
            rl += 4;
        } else {
            rr -= 4;
            src = rr;
        }
        V4 x0 = vld1q_s32(src);
        PSTORE(x0);
    }
    int32_t tl[8];
    size_t nt = (size_t)(rr - rl);
    for (size_t i = 0; i < nt; i++)
        tl[i] = rl[i];
    for (size_t i = 0; i < nt; i++) {
        int32_t x = tl[i];
        int go = le ? x <= pv : x < pv;
        if (go)
            *wl++ = x;
        else
            *(wr4-- + 3) = x;
    }
    for (int i = 0; i < 64; i += 4) {
        V4 x = vld1q_s32(sv + i);
        PSTORE(x);
    }
#undef wr
    return (size_t)(wl - a);
}
#undef PSTORE
#undef PSTORE_I
#undef PMASK

#else /* scalar */

#define S_CE(x, y) do { int32_t lo_ = (x) < (y) ? (x) : (y); (y) = (x) < (y) ? (y) : (x); (x) = lo_; } while (0)

static void netsort32(int32_t *a, size_t n)
{
    for (size_t i = 1; i < n; i++) {
        int32_t x = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > x) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = x;
    }
}

/* Two-pointer (Hoare-style) partition, no vectors. */
static size_t part32(int32_t *a, size_t n, int32_t pv, int le)
{
    size_t i = 0, j = n;
    for (;;) {
        while (i < j && (le ? a[i] <= pv : a[i] < pv))
            i++;
        while (i < j && !(le ? a[j - 1] <= pv : a[j - 1] < pv))
            j--;
        if (i >= j)
            return i;
        int32_t t = a[i];
        a[i] = a[j - 1];
        a[j - 1] = t;
        i++;
        j--;
    }
}
#endif

#define LEAF32 64          /* quicksort leaves: in-register network */

static void heap32(int32_t *a, size_t n)
{
    for (size_t s = n / 2; s-- > 0;) {
        size_t r = s;
        int32_t x = a[r];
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
        int32_t x = a[e];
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

/* Pivot: median of an evenly spaced sample (16 or 64 keys). */
static int32_t pivot32(const int32_t *a, size_t n)
{
    int32_t s[64];
    size_t m = n >= 4096 ? 64 : 16, step = n / m;
    for (size_t i = 0; i < m; i++)
        s[i] = a[i * step + step / 2];
    netsort32(s, m);
    return s[m / 2];
}

static unsigned ilog2z(size_t n)
{
    unsigned l = 0;
    while (n >>= 1)
        l++;
    return l;
}

static void qs32(int32_t *a, size_t n, unsigned depth)
{
    while (n > LEAF32) {
        if (depth-- == 0) {
            heap32(a, n);
            return;
        }
        int32_t p = pivot32(a, n);
        size_t m = part32(a, n, p, 0);
        if (m == 0) {                   /* p is the minimum: split off the keys == p */
            m = part32(a, n, p, 1);
            a += m;
            n -= m;
            continue;
        }
        if (m < n - m) {
            qs32(a, m, depth);
            a += m;
            n -= m;
        } else {
            qs32(a + m, n - m, depth);
            n = m;
        }
    }
    netsort32(a, n);
}

static void K(sort32)(int32_t *a, size_t n)
{
    if (n <= LEAF32)
        netsort32(a, n);
    else
        qs32(a, n, 2 * ilog2z(n) + 4);
}

static void K(nth32)(int32_t *a, size_t n, size_t k)
{
    unsigned budget = 2 * ilog2z(n) + 4;
    while (n > LEAF32) {
        if (budget-- == 0) {
            K(sort32)(a, n);
            return;
        }
        int32_t p = pivot32(a, n);
        size_t m = part32(a, n, p, 0);
        if (m == 0) {
            m = part32(a, n, p, 1);
            if (k < m)
                return;                 /* a[0..m-1] are all == p */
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
    netsort32(a, n);
}
