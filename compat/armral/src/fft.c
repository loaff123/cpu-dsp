/* FFT plans in ArmRAL's interface: complex-to-complex (cf32, cf16, cs16),
 * real-to-complex and complex-to-real (float, half and fixed-point real
 * types), 1-D and 2-D, for any length.
 *
 * Engine: self-sorting (Stockham) mixed-radix FFT in float32 with
 * radix-4/2/3/5 kernels and a generic radix for other small primes, NEON
 * radix-4/2 stages once sub-transforms are at least 4 long; lengths with a
 * prime factor above 61 use Bluestein's algorithm on a power-of-two FFT.
 * Twiddles are computed in double. Transforms are unnormalised, as in
 * ArmRAL; fixed-point compute types (Q0_7, Q0_15) scale by 1/n as ArmRAL
 * documents, computed here in float. Conversions to integer types truncate
 * toward zero and saturate; floating conversions round to nearest.
 *
 * This is the compat layer's own minimal engine; it is to be replaced by
 * cpu-dsp's fft/ library once that is merged (docs/inventory.md). */
#include <math.h>
#include <stdlib.h>
#include "compat_int.h"
#ifdef ARMRAL_COMPAT_HAVE_DSP_FFT
#include "dsp/fft.h"
#endif

typedef struct { float re, im; } cf;

struct stage {
    int r, ns;                           /* radix, sub-transform size before the stage */
    cf *tw;                              /* tw[(q - 1) * (n / r) + j], q = 1..r-1 */
};

struct fft1 {
    int n, dir, nst;
    struct stage st[24];
    cf *roots;                           /* generic radix: exp(dir 2 pi i k / r), per stage */
    /* Bluestein */
    int m;                               /* power-of-two convolution length, 0 if unused */
    struct fft1 *sub_f, *sub_b;
    cf *chirp, *kern;                    /* chirp[k] = exp(dir pi i k^2 / n), kern = FFT(conj chirp ext) / m */
};

struct armral_fft_plan_t {
    int n0, n1, dir;
    armral_fft_io_type in, out;
    armral_fft_compute_type comp;
    int kind;                            /* 0 c2c, 1 r2c, 2 c2r */
    struct fft1 *f0, *f1;                /* f0: length n0 (columns), f1: length n1 (rows) */
#ifdef ARMRAL_COMPAT_HAVE_DSP_FFT
    dsp_fft_plan *d;                     /* cpu-dsp fft/ plan for the sizes it supports */
#endif
};

static void fft1_free(struct fft1 *f)
{
    if (!f)
        return;
    for (int s = 0; s < f->nst; s++)
        free(f->st[s].tw);
    free(f->roots);
    fft1_free(f->sub_f);
    fft1_free(f->sub_b);
    free(f->chirp);
    free(f->kern);
    free(f);
}

static void fft1_exec(const struct fft1 *f, cf *x, cf *work);

static struct fft1 *fft1_new(int n, int dir)
{
    struct fft1 *f = calloc(1, sizeof *f);
    if (!f)
        return NULL;
    f->n = n;
    f->dir = dir;
    /* factorise: 4s, 2, 3, 5, then other primes */
    int fac[24], nf = 0, r = n, big = 0;
    while (r % 4 == 0 && nf < 23) { fac[nf++] = 4; r /= 4; }
    while (r % 2 == 0 && nf < 23) { fac[nf++] = 2; r /= 2; }
    for (int p = 3; r > 1 && nf < 23; p += 2)
        while (r % p == 0) {
            if (p > 61)
                big = 1;
            fac[nf++] = p;
            r /= p;
        }
    if (big || r > 1) {                  /* Bluestein */
        int m = 1;
        while (m < 2 * n - 1)
            m <<= 1;
        f->m = m;
        f->sub_f = fft1_new(m, -1);
        f->sub_b = fft1_new(m, 1);
        f->chirp = malloc(sizeof(cf) * n);
        f->kern = calloc((size_t)m, sizeof(cf));
        cf *w = malloc(sizeof(cf) * 2 * (size_t)m);
        if (!f->sub_f || !f->sub_b || !f->chirp || !f->kern || !w) {
            free(w);
            fft1_free(f);
            return NULL;
        }
        for (int k = 0; k < n; k++) {
            double a = dir * M_PI * (double)((int64_t)k * k % (2 * (int64_t)n)) / n;
            f->chirp[k] = (cf){(float)cos(a), (float)sin(a)};
        }
        for (int k = 0; k < n; k++) {    /* conj chirp, wrapped */
            cf c = {f->chirp[k].re, -f->chirp[k].im};
            f->kern[k] = c;
            if (k)
                f->kern[m - k] = c;
        }
        fft1_exec(f->sub_f, f->kern, w);
        for (int k = 0; k < m; k++) {
            f->kern[k].re /= (float)m;
            f->kern[k].im /= (float)m;
        }
        free(w);
        return f;
    }
    int ns = 1;
    for (int s = 0; s < nf; s++) {
        struct stage *st = &f->st[s];
        st->r = fac[s];
        st->ns = ns;
        int nr = n / st->r;
        st->tw = malloc(sizeof(cf) * (size_t)(st->r - 1) * (size_t)nr + sizeof(cf));
        if (!st->tw) {
            f->nst = s;
            fft1_free(f);
            return NULL;
        }
        for (int q = 1; q < st->r; q++)
            for (int j = 0; j < nr; j++) {
                double a = dir * 2 * M_PI * (double)(j % ns) * q / ((double)ns * st->r);
                st->tw[(size_t)(q - 1) * nr + j] = (cf){(float)cos(a), (float)sin(a)};
            }
        ns *= st->r;
    }
    f->nst = nf;
    return f;
}

static inline cf cmul(cf a, cf b) { return (cf){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

/* small DFT of v[0..r-1] in place */
static void dft_small(cf *v, int r, int dir)
{
    if (r == 2) {
        cf a = v[0], b = v[1];
        v[0] = (cf){a.re + b.re, a.im + b.im};
        v[1] = (cf){a.re - b.re, a.im - b.im};
    } else if (r == 4) {
        cf a = v[0], b = v[1], c = v[2], d = v[3];
        cf s0 = {a.re + c.re, a.im + c.im}, d0 = {a.re - c.re, a.im - c.im};
        cf s1 = {b.re + d.re, b.im + d.im}, d1 = {b.re - d.re, b.im - d.im};
        cf jd1 = dir < 0 ? (cf){d1.im, -d1.re} : (cf){-d1.im, d1.re};
        v[0] = (cf){s0.re + s1.re, s0.im + s1.im};
        v[2] = (cf){s0.re - s1.re, s0.im - s1.im};
        v[1] = (cf){d0.re + jd1.re, d0.im + jd1.im};
        v[3] = (cf){d0.re - jd1.re, d0.im - jd1.im};
    } else if (r == 3) {
        const float c = -0.5f, s = dir * 0.86602540378443865f;
        cf a = v[0], b = v[1], d = v[2];
        cf t = {b.re + d.re, b.im + d.im}, u = {b.re - d.re, b.im - d.im};
        v[0] = (cf){a.re + t.re, a.im + t.im};
        cf m = {a.re + c * t.re, a.im + c * t.im};
        v[1] = (cf){m.re - s * u.im, m.im + s * u.re};
        v[2] = (cf){m.re + s * u.im, m.im - s * u.re};
    } else if (r == 5) {
        const float c1 = 0.30901699437494742f, c2 = -0.80901699437494742f;
        const float s1 = dir * 0.95105651629515357f, s2 = dir * 0.58778525229247313f;
        cf a = v[0], t1 = {v[1].re + v[4].re, v[1].im + v[4].im}, u1 = {v[1].re - v[4].re, v[1].im - v[4].im};
        cf t2 = {v[2].re + v[3].re, v[2].im + v[3].im}, u2 = {v[2].re - v[3].re, v[2].im - v[3].im};
        v[0] = (cf){a.re + t1.re + t2.re, a.im + t1.im + t2.im};
        cf m1 = {a.re + c1 * t1.re + c2 * t2.re, a.im + c1 * t1.im + c2 * t2.im};
        cf m2 = {a.re + c2 * t1.re + c1 * t2.re, a.im + c2 * t1.im + c1 * t2.im};
        cf n1 = {s1 * u1.re + s2 * u2.re, s1 * u1.im + s2 * u2.im};
        cf n2 = {s2 * u1.re - s1 * u2.re, s2 * u1.im - s1 * u2.im};
        v[1] = (cf){m1.re - n1.im, m1.im + n1.re};
        v[4] = (cf){m1.re + n1.im, m1.im - n1.re};
        v[2] = (cf){m2.re - n2.im, m2.im + n2.re};
        v[3] = (cf){m2.re + n2.im, m2.im - n2.re};
    } else {
        cf o[64];
        for (int k = 0; k < r; k++) {
            double sr = 0, si = 0;
            for (int q = 0; q < r; q++) {
                double a = dir * 2 * M_PI * (double)((q * k) % r) / r;
                sr += v[q].re * cos(a) - v[q].im * sin(a);
                si += v[q].re * sin(a) + v[q].im * cos(a);
            }
            o[k] = (cf){(float)sr, (float)si};
        }
        memcpy(v, o, sizeof(cf) * (size_t)r);
    }
}

#if AC_NEON
static inline void c4mul(float32x4_t *ar, float32x4_t *ai, float32x4_t br, float32x4_t bi)
{
    float32x4_t r = vfmsq_f32(vmulq_f32(*ar, br), *ai, bi);
    *ai = vfmaq_f32(vmulq_f32(*ar, bi), *ai, br);
    *ar = r;
}
#endif

/* one Stockham stage: src -> dst */
static void stage_exec(const struct fft1 *f, const struct stage *st, const cf *src, cf *dst)
{
    const int n = f->n, r = st->r, ns = st->ns, nr = n / r, dir = f->dir;
    int j = 0;
#if AC_NEON
    if ((r == 4 || r == 2) && ns % 4 == 0) {
        for (; j + 4 <= nr; j += 4) {
            float32x4_t vr[4], vi[4];
            for (int q = 0; q < r; q++) {
                float32x4x2_t v = vld2q_f32((const float *)(src + j + q * nr));
                vr[q] = v.val[0];
                vi[q] = v.val[1];
                if (q) {
                    float32x4x2_t w = vld2q_f32((const float *)(st->tw + (size_t)(q - 1) * nr + j));
                    c4mul(&vr[q], &vi[q], w.val[0], w.val[1]);
                }
            }
            float32x4_t orr[4], oi[4];
            if (r == 2) {
                orr[0] = vaddq_f32(vr[0], vr[1]); oi[0] = vaddq_f32(vi[0], vi[1]);
                orr[1] = vsubq_f32(vr[0], vr[1]); oi[1] = vsubq_f32(vi[0], vi[1]);
            } else {
                float32x4_t s0r = vaddq_f32(vr[0], vr[2]), s0i = vaddq_f32(vi[0], vi[2]);
                float32x4_t d0r = vsubq_f32(vr[0], vr[2]), d0i = vsubq_f32(vi[0], vi[2]);
                float32x4_t s1r = vaddq_f32(vr[1], vr[3]), s1i = vaddq_f32(vi[1], vi[3]);
                float32x4_t d1r = vsubq_f32(vr[1], vr[3]), d1i = vsubq_f32(vi[1], vi[3]);
                float32x4_t jr = dir < 0 ? d1i : vnegq_f32(d1i), ji = dir < 0 ? vnegq_f32(d1r) : d1r;
                orr[0] = vaddq_f32(s0r, s1r); oi[0] = vaddq_f32(s0i, s1i);
                orr[2] = vsubq_f32(s0r, s1r); oi[2] = vsubq_f32(s0i, s1i);
                orr[1] = vaddq_f32(d0r, jr); oi[1] = vaddq_f32(d0i, ji);
                orr[3] = vsubq_f32(d0r, jr); oi[3] = vsubq_f32(d0i, ji);
            }
            const int base = (j / ns) * ns * r + j % ns;
            for (int q = 0; q < r; q++)
                vst2q_f32((float *)(dst + base + q * ns), (float32x4x2_t){{orr[q], oi[q]}});
        }
    }
#endif
    for (; j < nr; j++) {
        cf v[64];
        for (int q = 0; q < r; q++) {
            v[q] = src[j + q * nr];
            if (q)
                v[q] = cmul(v[q], st->tw[(size_t)(q - 1) * nr + j]);
        }
        dft_small(v, r, dir);
        const int base = (j / ns) * ns * r + j % ns;
        for (int q = 0; q < r; q++)
            dst[base + q * ns] = v[q];
    }
}

/* in place on x; work holds at least 2 m (Bluestein) or n values */
static void fft1_exec(const struct fft1 *f, cf *x, cf *work)
{
    const int n = f->n;
    if (n == 1)
        return;
    if (f->m) {
        const int m = f->m;
        cf *a = work, *w2 = work + m;
        for (int k = 0; k < n; k++)
            a[k] = cmul(x[k], f->chirp[k]);
        memset(a + n, 0, sizeof(cf) * (size_t)(m - n));
        fft1_exec(f->sub_f, a, w2);
        for (int k = 0; k < m; k++)
            a[k] = cmul(a[k], f->kern[k]);
        fft1_exec(f->sub_b, a, w2);
        for (int k = 0; k < n; k++)
            x[k] = cmul(a[k], f->chirp[k]);
        return;
    }
    cf *src = x, *dst = work;
    for (int s = 0; s < f->nst; s++) {
        stage_exec(f, &f->st[s], src, dst);
        cf *t = src;
        src = dst;
        dst = t;
    }
    if (src != x)
        memcpy(x, src, sizeof(cf) * (size_t)n);
}

static size_t fft1_work(const struct fft1 *f) { return f->m ? 4 * (size_t)f->m : (size_t)f->n; }

/* ---- types ---- */
static int is_real(armral_fft_io_type t) { return t <= ARMRAL_FFT_IO_R_UQ0_32; }
static int uses_f16(armral_fft_io_type i, armral_fft_compute_type c, armral_fft_io_type o)
{
    return i == ARMRAL_FFT_IO_R_F16 || i == ARMRAL_FFT_IO_C_F16 || o == ARMRAL_FFT_IO_R_F16 ||
           o == ARMRAL_FFT_IO_C_F16 || c == ARMRAL_FFT_COMPUTE_F16;
}

/* The combinations ArmRAL 26.10 supports (direction, in, compute, out). */
static int supported(int dir, armral_fft_io_type i, armral_fft_compute_type c, armral_fft_io_type o)
{
    const int F = ARMRAL_FFT_FORWARDS, B = ARMRAL_FFT_BACKWARDS;
    static const struct { int i, c, o; } r2c[] = {
        {ARMRAL_FFT_IO_R_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_F16, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_Q0_7, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_UQ0_8, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_Q0_15, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_UQ0_16, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_Q0_31, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_UQ0_32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_Q0_7, ARMRAL_FFT_COMPUTE_Q0_7, ARMRAL_FFT_IO_C_F32},
        {ARMRAL_FFT_IO_R_Q0_15, ARMRAL_FFT_COMPUTE_Q0_15, ARMRAL_FFT_IO_C_F32},
    };
    if ((i == ARMRAL_FFT_IO_C_F32 && c == ARMRAL_FFT_COMPUTE_F32 && o == ARMRAL_FFT_IO_C_F32) ||
        (i == ARMRAL_FFT_IO_C_F16 && c == ARMRAL_FFT_COMPUTE_F16 && o == ARMRAL_FFT_IO_C_F16) ||
        (i == ARMRAL_FFT_IO_C_S16 && c == ARMRAL_FFT_COMPUTE_F32 && o == ARMRAL_FFT_IO_C_S16))
        return dir == F || dir == B;
    for (unsigned k = 0; k < sizeof r2c / sizeof r2c[0]; k++) {
        if (dir == F && (int)i == r2c[k].i && (int)c == r2c[k].c && (int)o == r2c[k].o)
            return 1;
        /* c2r mirrors r2c */
        if (dir == B && (int)o == r2c[k].i && (int)c == r2c[k].c && (int)i == r2c[k].o)
            return 1;
    }
    return 0;
}

static armral_status create(armral_fft_plan_t **p, int n0, int n1, armral_fft_direction_t dir,
                            armral_fft_io_type in, armral_fft_compute_type comp,
                            armral_fft_io_type out, int twod)
{
    if (!p)
        return ARMRAL_ARGUMENT_ERROR;
    *p = NULL;
#if !AC_NEON_FP16 && defined(__aarch64__)
    if (uses_f16(in, comp, out))
        return ARMRAL_FP16_NOT_ENABLED;
#else
    (void)uses_f16;
#endif
    if (!supported(dir, in, comp, out))
        return ARMRAL_UNSUPPORTED;
    if (n0 < 1 || (twod && n1 < 1))
        return ARMRAL_ARGUMENT_ERROR;
    if (comp == ARMRAL_FFT_COMPUTE_Q0_7 || comp == ARMRAL_FFT_COMPUTE_Q0_15) {
        if ((n0 & (n0 - 1)) || (twod && (n1 & (n1 - 1))))
            return ARMRAL_ARGUMENT_ERROR;
    }
    armral_fft_plan_t *q = calloc(1, sizeof *q);
    if (!q)
        return ARMRAL_FAIL;
    q->n0 = n0;
    q->n1 = twod ? n1 : 1;
    q->dir = dir;
    q->in = in;
    q->out = out;
    q->comp = comp;
    q->kind = is_real(in) ? 1 : is_real(out) ? 2 : 0;
#ifdef ARMRAL_COMPAT_HAVE_DSP_FFT
    /* cpu-dsp's FFT library for 1-D cf32 / cs16 / real f32 transforms of
     * the sizes it supports; the engine below covers everything else. */
    if (!twod) {
        dsp_fft_type t = (dsp_fft_type)-1;
        if (in == ARMRAL_FFT_IO_C_F32 && out == ARMRAL_FFT_IO_C_F32)
            t = DSP_FFT_CF32;
        else if (in == ARMRAL_FFT_IO_C_S16 && out == ARMRAL_FFT_IO_C_S16)
            t = DSP_FFT_CS16;
        else if ((in == ARMRAL_FFT_IO_R_F32 && out == ARMRAL_FFT_IO_C_F32) ||
                 (in == ARMRAL_FFT_IO_C_F32 && out == ARMRAL_FFT_IO_R_F32))
            t = DSP_FFT_RF32;
        if ((int)t >= 0 && dsp_fft_supported(n0, t)) {
            /* ArmRAL's cs16 transform is unnormalised and saturating: shift 0,
             * float internally, one rounding */
            dsp_fft_opts o = {.shift = 0, .core = DSP_FFT_CORE_AUTO,
                              .flags = t == DSP_FFT_CS16 ? DSP_FFT_FLOAT_INTERNAL : 0};
            q->d = dsp_fft_plan_create(n0, t, dir == ARMRAL_FFT_FORWARDS ? DSP_FFT_FORWARD : DSP_FFT_INVERSE,
                                       t == DSP_FFT_CS16 ? &o : NULL);
        }
    }
#endif
    q->f0 = fft1_new(n0, dir);
    q->f1 = twod ? fft1_new(n1, dir) : NULL;
    if (!q->f0 || (twod && !q->f1)) {
        fft1_free(q->f0);
        fft1_free(q->f1);
        free(q);
        return ARMRAL_FAIL;
    }
    *p = q;
    return ARMRAL_SUCCESS;
}

armral_status armral_fft_create_plan(armral_fft_plan_t **p, int n0, armral_fft_direction_t dir,
                                     armral_fft_io_type in_type, armral_fft_compute_type compute_type,
                                     armral_fft_io_type out_type)
{
    return create(p, n0, 0, dir, in_type, compute_type, out_type, 0);
}

armral_status armral_fft_create_2d_plan(armral_fft_plan_t **p, int n0, int n1,
                                        armral_fft_direction_t dir, armral_fft_io_type in_type,
                                        armral_fft_compute_type compute_type,
                                        armral_fft_io_type out_type)
{
    return create(p, n0, n1, dir, in_type, compute_type, out_type, 1);
}

armral_status armral_fft_create_plan_sme(armral_fft_plan_t **p, int n0, armral_fft_direction_t dir,
                                         armral_fft_io_type in_type,
                                         armral_fft_compute_type compute_type,
                                         armral_fft_io_type out_type)
{
    (void)n0; (void)dir; (void)in_type; (void)compute_type; (void)out_type;
    if (p)
        *p = NULL;
    return ARMRAL_SME_NOT_ENABLED;
}

armral_status armral_fft_create_2d_plan_sme(armral_fft_plan_t **p, int n0, int n1,
                                            armral_fft_direction_t dir, armral_fft_io_type in_type,
                                            armral_fft_compute_type compute_type,
                                            armral_fft_io_type out_type)
{
    (void)n0; (void)n1; (void)dir; (void)in_type; (void)compute_type; (void)out_type;
    if (p)
        *p = NULL;
    return ARMRAL_SME_NOT_ENABLED;
}

armral_status armral_fft_destroy_plan(armral_fft_plan_t **p)
{
    if (!p)
        return ARMRAL_ARGUMENT_ERROR;
    if (*p) {
        fft1_free((*p)->f0);
        fft1_free((*p)->f1);
#ifdef ARMRAL_COMPAT_HAVE_DSP_FFT
        dsp_fft_plan_destroy((*p)->d);
#endif
        free(*p);
    }
    *p = NULL;
    return ARMRAL_SUCCESS;
}

/* ---- conversions ---- */
static float in_real(armral_fft_io_type t, const void *x, size_t i)
{
    switch (t) {
    case ARMRAL_FFT_IO_R_F16: return ac_h2f(((const armral_half *)x)[i]);
    case ARMRAL_FFT_IO_R_F32: return ((const float *)x)[i];
    case ARMRAL_FFT_IO_R_Q0_7: return ((const int8_t *)x)[i] * (1.0f / 128);
    case ARMRAL_FFT_IO_R_UQ0_8: return ((const uint8_t *)x)[i] * (1.0f / 256);
    case ARMRAL_FFT_IO_R_Q0_15: return ((const int16_t *)x)[i] * (1.0f / 32768);
    case ARMRAL_FFT_IO_R_UQ0_16: return ((const uint16_t *)x)[i] * (1.0f / 65536);
    case ARMRAL_FFT_IO_R_Q0_31: return (float)(((const int32_t *)x)[i] * (1.0 / 2147483648.0));
    case ARMRAL_FFT_IO_R_UQ0_32: return (float)(((const uint32_t *)x)[i] * (1.0 / 4294967296.0));
    default: return 0;
    }
}
static cf in_cplx(armral_fft_io_type t, const void *x, size_t i)
{
    switch (t) {
    case ARMRAL_FFT_IO_C_F16: {
        const armral_cmplx_f16_t *h = x;
        return (cf){ac_h2f(h[i].re), ac_h2f(h[i].im)};
    }
    case ARMRAL_FFT_IO_C_F32: return ((const cf *)x)[i];
    case ARMRAL_FFT_IO_C_S16: {
        const armral_cmplx_int16_t *s = x;
        return (cf){s[i].re * (1.0f / 32768), s[i].im * (1.0f / 32768)};
    }
    default: return (cf){0, 0};
    }
}
static int64_t trunc_sat(double v, double lo, double hi)
{
    if (!(v == v))
        return 0;
    v = v < lo ? lo : v > hi ? hi : v;
    return (int64_t)v;
}
static void out_real(armral_fft_io_type t, void *y, size_t i, float v)
{
    switch (t) {
    case ARMRAL_FFT_IO_R_F16: ((armral_half *)y)[i] = ac_f2h(v); break;
    case ARMRAL_FFT_IO_R_F32: ((float *)y)[i] = v; break;
    case ARMRAL_FFT_IO_R_Q0_7: ((int8_t *)y)[i] = (int8_t)trunc_sat(v * 128.0, -128, 127); break;
    case ARMRAL_FFT_IO_R_UQ0_8: ((uint8_t *)y)[i] = (uint8_t)trunc_sat(v * 256.0, 0, 255); break;
    case ARMRAL_FFT_IO_R_Q0_15: ((int16_t *)y)[i] = (int16_t)trunc_sat(v * 32768.0, -32768, 32767); break;
    case ARMRAL_FFT_IO_R_UQ0_16: ((uint16_t *)y)[i] = (uint16_t)trunc_sat(v * 65536.0, 0, 65535); break;
    case ARMRAL_FFT_IO_R_Q0_31:
        ((int32_t *)y)[i] = (int32_t)trunc_sat(v * 2147483648.0, -2147483648.0, 2147483647.0);
        break;
    case ARMRAL_FFT_IO_R_UQ0_32:
        ((uint32_t *)y)[i] = (uint32_t)trunc_sat(v * 4294967296.0, 0, 4294967295.0);
        break;
    default: break;
    }
}
static void out_cplx(armral_fft_io_type t, void *y, size_t i, cf v)
{
    switch (t) {
    case ARMRAL_FFT_IO_C_F16: {
        armral_cmplx_f16_t *h = y;
        h[i].re = ac_f2h(v.re);
        h[i].im = ac_f2h(v.im);
        break;
    }
    case ARMRAL_FFT_IO_C_F32: ((cf *)y)[i] = v; break;
    case ARMRAL_FFT_IO_C_S16: {
        armral_cmplx_int16_t *s = y;
        s[i].re = (int16_t)trunc_sat(v.re * 32768.0, -32768, 32767);
        s[i].im = (int16_t)trunc_sat(v.im * 32768.0, -32768, 32767);
        break;
    }
    default: break;
    }
}

/* 2-D on a full complex array of nrow rows of ncol contiguous values:
 * rp transforms rows (length ncol), cp columns (length nrow). */
static void fft2(const struct fft1 *rp, const struct fft1 *cp, int nrow, int ncol, cf *a, cf *work)
{
    for (int r = 0; r < nrow; r++)
        fft1_exec(rp, a + (size_t)r * ncol, work);
    if (nrow > 1) {
        cf *col = work + (fft1_work(rp) > fft1_work(cp) ? fft1_work(rp) : fft1_work(cp));
        for (int c = 0; c < ncol; c++) {
            for (int r = 0; r < nrow; r++)
                col[r] = a[(size_t)r * ncol + c];
            fft1_exec(cp, col, work);
            for (int r = 0; r < nrow; r++)
                a[(size_t)r * ncol + c] = col[r];
        }
    }
}

armral_status armral_fft_execute(const armral_fft_plan_t *p, const void *x, void *y)
{
    if (!p || !x || !y)
        return ARMRAL_ARGUMENT_ERROR;
#ifdef ARMRAL_COMPAT_HAVE_DSP_FFT
    if (p->d) {
        void *w = ac_scratch(2, dsp_fft_work_size(p->d) + 16);
        if (!w)
            return ARMRAL_FAIL;
        return dsp_fft_execute_ws(p->d, x, y, w) ? ARMRAL_FAIL : ARMRAL_SUCCESS;
    }
#endif
    const int n0 = p->n0, n1 = p->n1;
    const size_t n = (size_t)n0 * n1;
    /* 1-D plans keep the transform length in n0 */
    const int twod = p->f1 != NULL;
    size_t wk = fft1_work(p->f0) + (twod ? fft1_work(p->f1) : 0) + (size_t)(n0 > n1 ? n0 : n1);
    cf *a = ac_scratch(3, sizeof(cf) * (n + wk + 8));
    if (!a)
        return ARMRAL_FAIL;
    cf *work = a + n;
    const float sc = (p->comp == ARMRAL_FFT_COMPUTE_Q0_7 || p->comp == ARMRAL_FFT_COMPUTE_Q0_15)
                         ? 1.0f / (float)n : 1.0f;
    /* last dimension of a 1-D plan is n0; of a 2-D plan n1 */
    const int nl = twod ? n1 : n0, nr = twod ? n0 : 1, nh = nl / 2 + 1;
    if (p->kind == 0) {
        for (size_t i = 0; i < n; i++)
            a[i] = in_cplx(p->in, x, i);
    } else if (p->kind == 1) {
        for (size_t i = 0; i < n; i++)
            a[i] = (cf){in_real(p->in, x, i), 0};
    } else {
        /* Hermitian input: nr rows of nh values; rebuild the full spectrum */
        for (int r = 0; r < nr; r++)
            for (int c = 0; c < nh; c++)
                a[(size_t)r * nl + c] = in_cplx(p->in, x, (size_t)r * nh + c);
        for (int r = 0; r < nr; r++)
            for (int c = nh; c < nl; c++) {
                cf v = a[(size_t)((nr - r) % nr) * nl + (nl - c)];
                a[(size_t)r * nl + c] = (cf){v.re, -v.im};
            }
    }
    /* ArmRAL 26.10: complex-to-complex 2-D plans take n0 as the contiguous
     * dimension, real transforms n1 (see docs/compatibility.md) */
    if (twod && p->kind == 0)
        fft2(p->f0, p->f1, n1, n0, a, work);
    else if (twod)
        fft2(p->f1, p->f0, n0, n1, a, work);
    else
        fft1_exec(p->f0, a, work);
    if (p->kind == 0) {
        for (size_t i = 0; i < n; i++)
            out_cplx(p->out, y, i, (cf){a[i].re * sc, a[i].im * sc});
    } else if (p->kind == 1) {
        for (int r = 0; r < nr; r++)
            for (int c = 0; c < nh; c++) {
                cf v = a[(size_t)r * nl + c];
                out_cplx(p->out, y, (size_t)r * nh + c, (cf){v.re * sc, v.im * sc});
            }
    } else {
        for (size_t i = 0; i < n; i++)
            out_real(p->out, y, i, a[i].re * sc);
    }
    return ARMRAL_SUCCESS;
}

/* ---- typed wrappers ---- */
#define TYPED(T, IN, OUT, XT, YT)                                                               \
    armral_status armral_fft_create_plan_##T(armral_fft_plan_t **p, int n, armral_fft_direction_t dir) \
    {                                                                                           \
        return armral_fft_create_plan(p, n, dir, IN, cmp_of(IN, OUT), OUT);                     \
    }                                                                                           \
    armral_status armral_fft_create_2d_plan_##T(armral_fft_plan_t **p, int n0, int n1,          \
                                                armral_fft_direction_t dir)                     \
    {                                                                                           \
        return armral_fft_create_2d_plan(p, n0, n1, dir, IN, cmp_of(IN, OUT), OUT);             \
    }                                                                                           \
    armral_status armral_fft_execute_##T(const armral_fft_plan_t *p, const XT *x, YT *y)        \
    {                                                                                           \
        return armral_fft_execute(p, x, y);                                                     \
    }                                                                                           \
    armral_status armral_fft_destroy_plan_##T(armral_fft_plan_t **p) { return armral_fft_destroy_plan(p); }

static armral_fft_compute_type cmp_of(armral_fft_io_type i, armral_fft_io_type o)
{
    return i == ARMRAL_FFT_IO_C_F16 || i == ARMRAL_FFT_IO_R_F16 || o == ARMRAL_FFT_IO_R_F16
               ? ARMRAL_FFT_COMPUTE_F16 : ARMRAL_FFT_COMPUTE_F32;
}
/* ARMRAL_DEFINES: armral_fft_create_plan_cf32 armral_fft_create_2d_plan_cf32 armral_fft_execute_cf32 armral_fft_destroy_plan_cf32 */
/* ARMRAL_DEFINES: armral_fft_create_plan_cf16 armral_fft_create_2d_plan_cf16 armral_fft_execute_cf16 armral_fft_destroy_plan_cf16 */
/* ARMRAL_DEFINES: armral_fft_create_plan_cs16 armral_fft_create_2d_plan_cs16 armral_fft_execute_cs16 armral_fft_destroy_plan_cs16 */
TYPED(cf32, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_IO_C_F32, armral_cmplx_f32_t, armral_cmplx_f32_t)
TYPED(cf16, ARMRAL_FFT_IO_C_F16, ARMRAL_FFT_IO_C_F16, armral_cmplx_f16_t, armral_cmplx_f16_t)
TYPED(cs16, ARMRAL_FFT_IO_C_S16, ARMRAL_FFT_IO_C_S16, armral_cmplx_int16_t, armral_cmplx_int16_t)

#define TYPED_R(T, IN, OUT, XT, YT, DIR)                                                        \
    armral_status armral_fft_create_plan_##T(armral_fft_plan_t **p, int n)                      \
    {                                                                                           \
        return armral_fft_create_plan(p, n, DIR, IN, cmp_of(IN, OUT), OUT);                     \
    }                                                                                           \
    armral_status armral_fft_create_2d_plan_##T(armral_fft_plan_t **p, int n0, int n1)          \
    {                                                                                           \
        return armral_fft_create_2d_plan(p, n0, n1, DIR, IN, cmp_of(IN, OUT), OUT);             \
    }                                                                                           \
    armral_status armral_fft_execute_##T(const armral_fft_plan_t *p, const XT *x, YT *y)        \
    {                                                                                           \
        return armral_fft_execute(p, x, y);                                                     \
    }                                                                                           \
    armral_status armral_fft_destroy_plan_##T(armral_fft_plan_t **p) { return armral_fft_destroy_plan(p); }
/* ARMRAL_DEFINES: armral_fft_create_plan_f32_cf32 armral_fft_create_2d_plan_f32_cf32 armral_fft_execute_f32_cf32 armral_fft_destroy_plan_f32_cf32 */
/* ARMRAL_DEFINES: armral_fft_create_plan_f16_cf32 armral_fft_create_2d_plan_f16_cf32 armral_fft_execute_f16_cf32 armral_fft_destroy_plan_f16_cf32 */
/* ARMRAL_DEFINES: armral_fft_create_plan_cf32_f32 armral_fft_create_2d_plan_cf32_f32 armral_fft_execute_cf32_f32 armral_fft_destroy_plan_cf32_f32 */
/* ARMRAL_DEFINES: armral_fft_create_plan_cf32_f16 armral_fft_create_2d_plan_cf32_f16 armral_fft_execute_cf32_f16 armral_fft_destroy_plan_cf32_f16 */
TYPED_R(f32_cf32, ARMRAL_FFT_IO_R_F32, ARMRAL_FFT_IO_C_F32, float32_t, armral_cmplx_f32_t, ARMRAL_FFT_FORWARDS)
TYPED_R(f16_cf32, ARMRAL_FFT_IO_R_F16, ARMRAL_FFT_IO_C_F32, armral_half, armral_cmplx_f32_t, ARMRAL_FFT_FORWARDS)
TYPED_R(cf32_f32, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_IO_R_F32, armral_cmplx_f32_t, float32_t, ARMRAL_FFT_BACKWARDS)
TYPED_R(cf32_f16, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_IO_R_F16, armral_cmplx_f32_t, armral_half, ARMRAL_FFT_BACKWARDS)

/* ---- DCT-II, f16 (ArmRAL: y_k = 2 sum_j x_j cos(pi k (2j + 1) / 2n)),
 * batched with strides. Makhoul's algorithm: one complex FFT of length n
 * on the even/odd reordered input, then a twiddle. ---- */
#include <stdio.h>
struct armral_dct_plan_t {
    int n, howmany, istride, idist, ostride, odist;
    struct fft1 *f;
    cf *tw;                              /* 2 exp(-i pi k / 2n) */
};

armral_status armral_dct_create_batch_plan_f16(armral_dct_plan_t **p, int n, int howmany, int istride,
                                               int idist, int ostride, int odist)
{
    if (!p)
        return ARMRAL_ARGUMENT_ERROR;
    *p = NULL;
#if !AC_NEON_FP16 && defined(__aarch64__)
    (void)n; (void)howmany; (void)istride; (void)idist; (void)ostride; (void)odist;
    return ARMRAL_FP16_NOT_ENABLED;
#else
    if (n < 1 || howmany < 1)
        return ARMRAL_UNSUPPORTED;
    armral_dct_plan_t *q = calloc(1, sizeof *q);
    if (!q)
        return ARMRAL_FAIL;
    *q = (armral_dct_plan_t){n, howmany, istride, idist, ostride, odist, fft1_new(n, -1),
                             malloc(sizeof(cf) * (size_t)n)};
    if (!q->f || !q->tw) {
        fft1_free(q->f);
        free(q->tw);
        free(q);
        return ARMRAL_FAIL;
    }
    for (int k = 0; k < n; k++)
        q->tw[k] = (cf){(float)(2 * cos(M_PI * k / (2.0 * n))), (float)(-2 * sin(M_PI * k / (2.0 * n)))};
    *p = q;
    return ARMRAL_SUCCESS;
#endif
}

armral_status armral_dct_execute_f16(const armral_dct_plan_t *p, const armral_half *in, armral_half *out)
{
    if (!p || !in || !out)
        return ARMRAL_ARGUMENT_ERROR;
    const int n = p->n;
    cf *v = ac_scratch(3, sizeof(cf) * (2 * (size_t)n + fft1_work(p->f) + 8));
    if (!v)
        return ARMRAL_FAIL;
    cf *work = v + n;
    for (int b = 0; b < p->howmany; b++) {
        const armral_half *x = in + (size_t)b * p->idist;
        for (int j = 0; 2 * j < n; j++)
            v[j] = (cf){ac_h2f(x[(size_t)(2 * j) * p->istride]), 0};
        for (int j = 0; 2 * j + 1 < n; j++)
            v[n - 1 - j] = (cf){ac_h2f(x[(size_t)(2 * j + 1) * p->istride]), 0};
        fft1_exec(p->f, v, work);
        armral_half *y = out + (size_t)b * p->odist;
        for (int k = 0; k < n; k++)
            y[(size_t)k * p->ostride] = ac_f2h(v[k].re * p->tw[k].re - v[k].im * p->tw[k].im);
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_dct_destroy_plan_f16(armral_dct_plan_t **p)
{
    if (!p)
        return ARMRAL_ARGUMENT_ERROR;
    if (*p) {
        fft1_free((*p)->f);
        free((*p)->tw);
        free(*p);
    }
    *p = NULL;
    return ARMRAL_SUCCESS;
}

armral_status armral_dct_print_plan_f16(armral_dct_plan_t *p)
{
    if (!p)
        return ARMRAL_ARGUMENT_ERROR;
    printf("cpu-dsp DCT-II f16: n=%d howmany=%d istride=%d idist=%d ostride=%d odist=%d "
           "(Makhoul, complex FFT of length %d%s)\n",
           p->n, p->howmany, p->istride, p->idist, p->ostride, p->odist, p->n,
           p->f->m ? ", Bluestein" : "");
    return ARMRAL_SUCCESS;
}
