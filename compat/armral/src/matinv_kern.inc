/* Closed-form complex inverses, written once for a scalar or a 4-lane
 * vector complex type. Expects T, and ops add, sub, mul, neg, rcp
 * (1 / x), mac (acc + x y), msub (acc - x y) and nmul (-(x y)) defined
 * for T. Row-major arrays of T. */
static inline void INV2(const T *a, T *o)
{
    T det = msub(mul(a[0], a[3]), a[1], a[2]), r = rcp(det);
    T a0 = a[0];
    o[0] = mul(a[3], r);
    o[1] = nmul(a[1], r);
    o[2] = nmul(a[2], r);
    o[3] = mul(a0, r);
}

static inline void INV3(const T *a, T *o)
{
    T c00 = sub(mul(a[4], a[8]), mul(a[5], a[7]));
    T c01 = sub(mul(a[5], a[6]), mul(a[3], a[8]));
    T c02 = sub(mul(a[3], a[7]), mul(a[4], a[6]));
    T det = add(add(mul(a[0], c00), mul(a[1], c01)), mul(a[2], c02)), r = rcp(det);
    T t[9];
    t[0] = mul(c00, r);
    t[3] = mul(c01, r);
    t[6] = mul(c02, r);
    t[1] = mul(sub(mul(a[2], a[7]), mul(a[1], a[8])), r);
    t[4] = mul(sub(mul(a[0], a[8]), mul(a[2], a[6])), r);
    t[7] = mul(sub(mul(a[1], a[6]), mul(a[0], a[7])), r);
    t[2] = mul(sub(mul(a[1], a[5]), mul(a[2], a[4])), r);
    t[5] = mul(sub(mul(a[2], a[3]), mul(a[0], a[5])), r);
    t[8] = mul(sub(mul(a[0], a[4]), mul(a[1], a[3])), r);
    for (int i = 0; i < 9; i++)
        o[i] = t[i];
}

/* 2x2 blocks: o = x y, o = -(x y), o = acc - x y (o may alias acc) */
static inline void MUL2(const T *x, const T *y, T *o)
{
    T t0 = mac(mul(x[0], y[0]), x[1], y[2]), t1 = mac(mul(x[0], y[1]), x[1], y[3]);
    T t2 = mac(mul(x[2], y[0]), x[3], y[2]), t3 = mac(mul(x[2], y[1]), x[3], y[3]);
    o[0] = t0; o[1] = t1; o[2] = t2; o[3] = t3;
}

static inline void NMUL2(const T *x, const T *y, T *o)
{
    T t0 = msub(nmul(x[0], y[0]), x[1], y[2]), t1 = msub(nmul(x[0], y[1]), x[1], y[3]);
    T t2 = msub(nmul(x[2], y[0]), x[3], y[2]), t3 = msub(nmul(x[2], y[1]), x[3], y[3]);
    o[0] = t0; o[1] = t1; o[2] = t2; o[3] = t3;
}

static inline void MSUB2(const T *acc, const T *x, const T *y, T *o)
{
    T t0 = msub(msub(acc[0], x[0], y[0]), x[1], y[2]), t1 = msub(msub(acc[1], x[0], y[1]), x[1], y[3]);
    T t2 = msub(msub(acc[2], x[2], y[0]), x[3], y[2]), t3 = msub(msub(acc[3], x[2], y[1]), x[3], y[3]);
    o[0] = t0; o[1] = t1; o[2] = t2; o[3] = t3;
}

/* 4x4 by Schur complement of the leading 2x2 block. */
static inline void INV4(const T *a, T *o)
{
    T P[4] = {a[0], a[1], a[4], a[5]}, Q[4] = {a[2], a[3], a[6], a[7]};
    T R[4] = {a[8], a[9], a[12], a[13]}, S[4] = {a[10], a[11], a[14], a[15]};
    T Pi[4], X[4], Y[4], Si[4], C12[4], C21[4], C11[4];
    INV2(P, Pi);
    MUL2(R, Pi, X);                      /* X = R P^-1 */
    MUL2(Pi, Q, Y);                      /* Y = P^-1 Q */
    MSUB2(S, X, Q, S);                   /* S - R P^-1 Q */
    INV2(S, Si);
    NMUL2(Y, Si, C12);                   /* -P^-1 Q Si */
    NMUL2(Si, X, C21);                   /* -Si R P^-1 */
    MSUB2(Pi, C12, X, C11);              /* P^-1 + P^-1 Q Si R P^-1 */
    o[0] = C11[0]; o[1] = C11[1]; o[4] = C11[2]; o[5] = C11[3];
    o[2] = C12[0]; o[3] = C12[1]; o[6] = C12[2]; o[7] = C12[3];
    o[8] = C21[0]; o[9] = C21[1]; o[12] = C21[2]; o[13] = C21[3];
    o[10] = Si[0]; o[11] = Si[1]; o[14] = Si[2]; o[15] = Si[3];
}
