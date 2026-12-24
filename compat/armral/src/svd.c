/* Complex SVD, A (m x n, m >= n, column-major) = U diag(s) V^H, by
 * one-sided (Hestenes) Jacobi: columns of W = A V are orthogonalised by
 * plane rotations until every pair is orthogonal to working precision;
 * then s_j = |w_j|, u_j = w_j / s_j. Singular values are returned in
 * descending order. Accurate to a small multiple of float epsilon
 * relative to each singular value, with no bidiagonalisation step.
 * Column operations are contiguous (column-major), with NEON dot
 * products and rotations. The input matrix is left unchanged. */
#include <math.h>
#include <stdlib.h>
#include "compat_int.h"

typedef armral_cmplx_f32_t cplx;

/* alpha = |x|^2, beta = |y|^2, g = x^H y */
static void dots(const cplx *x, const cplx *y, uint32_t m, float *alpha, float *beta, float *gr,
                 float *gi)
{
    uint32_t i = 0;
    float a = 0, b = 0, r = 0, s = 0;
#if AC_NEON
    float32x4_t va = vdupq_n_f32(0), vb = va, vr = va, vs = va;
    for (; i + 4 <= m; i += 4) {
        float32x4x2_t p = vld2q_f32((const float *)(x + i)), q = vld2q_f32((const float *)(y + i));
        va = vfmaq_f32(vfmaq_f32(va, p.val[0], p.val[0]), p.val[1], p.val[1]);
        vb = vfmaq_f32(vfmaq_f32(vb, q.val[0], q.val[0]), q.val[1], q.val[1]);
        vr = vfmaq_f32(vfmaq_f32(vr, p.val[0], q.val[0]), p.val[1], q.val[1]);
        vs = vfmsq_f32(vfmaq_f32(vs, p.val[0], q.val[1]), p.val[1], q.val[0]);
    }
    a = vaddvq_f32(va); b = vaddvq_f32(vb); r = vaddvq_f32(vr); s = vaddvq_f32(vs);
#endif
    for (; i < m; i++) {
        a += x[i].re * x[i].re + x[i].im * x[i].im;
        b += y[i].re * y[i].re + y[i].im * y[i].im;
        r += x[i].re * y[i].re + x[i].im * y[i].im;
        s += x[i].re * y[i].im - x[i].im * y[i].re;
    }
    *alpha = a; *beta = b; *gr = r; *gi = s;
}

/* x' = c x - s e y, y' = s x + c e y, with e = conj(phase) = (er, ei) */
static void rot(cplx *x, cplx *y, uint32_t m, float c, float s, float er, float ei)
{
    uint32_t i = 0;
#if AC_NEON
    for (; i + 4 <= m; i += 4) {
        float32x4x2_t p = vld2q_f32((float *)(x + i)), q = vld2q_f32((float *)(y + i));
        float32x4_t yr = vfmsq_n_f32(vmulq_n_f32(q.val[0], er), q.val[1], ei);
        float32x4_t yi = vfmaq_n_f32(vmulq_n_f32(q.val[1], er), q.val[0], ei);
        float32x4x2_t np = {{vfmsq_n_f32(vmulq_n_f32(p.val[0], c), yr, s),
                             vfmsq_n_f32(vmulq_n_f32(p.val[1], c), yi, s)}};
        float32x4x2_t nq = {{vfmaq_n_f32(vmulq_n_f32(yr, c), p.val[0], s),
                             vfmaq_n_f32(vmulq_n_f32(yi, c), p.val[1], s)}};
        vst2q_f32((float *)(x + i), np);
        vst2q_f32((float *)(y + i), nq);
    }
#endif
    for (; i < m; i++) {
        float yr = y[i].re * er - y[i].im * ei, yi = y[i].im * er + y[i].re * ei;
        float xr = x[i].re, xi = x[i].im;
        x[i].re = c * xr - s * yr;
        x[i].im = c * xi - s * yi;
        y[i].re = s * xr + c * yr;
        y[i].im = s * xi + c * yi;
    }
}

static armral_status svd(bool vect, uint32_t m, uint32_t n, const cplx *a, float *sv, cplx *u,
                         cplx *vt, cplx *w)
{
    if (!a || !sv || m < n || n == 0 || (vect && (!u || !vt)))
        return ARMRAL_ARGUMENT_ERROR;
    cplx *W = w, *V = w + (size_t)m * n;
    memcpy(W, a, sizeof(cplx) * m * n);
    if (vect) {
        memset(V, 0, sizeof(cplx) * n * n);
        for (uint32_t i = 0; i < n; i++)
            V[i * n + i].re = 1;
    }
    const float tol = 4e-7f;
    for (int sweep = 0; sweep < 40; sweep++) {
        int rotated = 0;
        for (uint32_t p = 0; p + 1 < n; p++)
            for (uint32_t q = p + 1; q < n; q++) {
                float al, be, gr, gi;
                dots(W + (size_t)p * m, W + (size_t)q * m, m, &al, &be, &gr, &gi);
                float g = sqrtf(gr * gr + gi * gi);
                if (g <= tol * sqrtf(al * be) || g == 0)
                    continue;
                rotated = 1;
                float zeta = (be - al) / (2 * g);
                float t = (zeta >= 0 ? 1.0f : -1.0f) / (fabsf(zeta) + sqrtf(1 + zeta * zeta));
                float c = 1 / sqrtf(1 + t * t), s = c * t;
                /* rotate (w_p, e^{-i phi} w_q), phase of g */
                float er = gr / g, ei = -gi / g;
                rot(W + (size_t)p * m, W + (size_t)q * m, m, c, s, er, ei);
                if (vect)
                    rot(V + (size_t)p * n, V + (size_t)q * n, n, c, s, er, ei);
            }
        if (!rotated)
            break;
    }
    /* singular values, sorted descending (selection: n is small) */
    uint32_t ord[1024];
    float nrm[1024];
    if (n > 1024)
        return ARMRAL_ARGUMENT_ERROR;
    for (uint32_t j = 0; j < n; j++) {
        float al, be, gr, gi;
        dots(W + (size_t)j * m, W + (size_t)j * m, m, &al, &be, &gr, &gi);
        nrm[j] = sqrtf(al);
        ord[j] = j;
    }
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = i + 1; j < n; j++)
            if (nrm[ord[j]] > nrm[ord[i]]) {
                uint32_t t = ord[i];
                ord[i] = ord[j];
                ord[j] = t;
            }
    for (uint32_t j = 0; j < n; j++)
        sv[j] = nrm[ord[j]];
    if (!vect)
        return ARMRAL_SUCCESS;
    for (uint32_t j = 0; j < n; j++) {
        const cplx *wj = W + (size_t)ord[j] * m;
        float inv = sv[j] > 0 ? 1 / sv[j] : 0;
        for (uint32_t i = 0; i < m; i++) {
            u[(size_t)j * m + i].re = wj[i].re * inv;
            u[(size_t)j * m + i].im = wj[i].im * inv;
        }
        /* row j of V^H = conj(column ord[j] of V); vt column-major */
        const cplx *vj = V + (size_t)ord[j] * n;
        for (uint32_t i = 0; i < n; i++) {
            vt[(size_t)i * n + j].re = vj[i].re;
            vt[(size_t)i * n + j].im = -vj[i].im;
        }
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_svd_cf32(bool vect, uint32_t m, uint32_t n, armral_cmplx_f32_t *a,
                              float32_t *s, armral_cmplx_f32_t *u, armral_cmplx_f32_t *vt)
{
    cplx *w = ac_scratch(0, sizeof(cplx) * ((size_t)m * n + (size_t)n * n));
    if (!w)
        return ARMRAL_FAIL;
    return svd(vect, m, n, a, s, u, vt, w);
}

armral_status armral_svd_cf32_noalloc(bool vect, uint32_t m, uint32_t n, armral_cmplx_f32_t *a,
                                      float32_t *s, armral_cmplx_f32_t *u, armral_cmplx_f32_t *vt,
                                      void *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    return svd(vect, m, n, a, s, u, vt, buffer);
}

uint32_t armral_svd_cf32_noalloc_buffer_size(bool vect, uint32_t m, uint32_t n)
{
    (void)vect;
    return (uint32_t)(sizeof(cplx) * ((size_t)m * n + (size_t)n * n) + 64);
}
