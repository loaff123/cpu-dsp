/* Internal plan layout and kernel entry points. Not installed. */
#ifndef DSP_FFT_INTERNAL_H
#define DSP_FFT_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include "dsp/fft.h"

#if defined(__aarch64__) && !defined(DSP_FFT_NO_SIMD) && !defined(NR5G_NO_SIMD)
#define DSP_FFT_NEON 1
#endif

#define FFT_MAXST 16

enum { ENG_SCALAR = 0, ENG_F32 = 1, ENG_S16 = 2 };

/* One Stockham pass of radix r: n_k = r*m points per sub-transform, s
 * sub-transforms already done (stride). Element (q, p, k) is read at
 * q + s*(p + m*k) and written at q + s*(r*p + j). */
struct fft_stage {
    int r, m, s;
    const float *tw;      /* float twiddles, layout depends on the engine/stage */
    const int16_t *tw16;  /* Q15 twiddles (s16 engine) */
    int halve;            /* s16: bit l set = radix-2 level l of this stage halves */
};

struct dsp_fft_plan {
    int n;              /* transform size as given */
    int type, dir, shift;
    dsp_fft_core core;
    int radix8;         /* DSP_FFT_RADIX8: radix-8 passes, C kernels */
    uint64_t little;    /* AUTO: bit c set = CPU c is an in-order core (A53/A55/A510/A520) */
    int little_known;   /* little was read from sysfs */
    int nc;             /* complex transform length (n, or n/2 for real types) */
    int engine;         /* which complex engine runs */
    int ns;
    struct fft_stage st[FFT_MAXST];
    float scale;        /* fixed point through the float engine: 2^-shift */
    int rhalve;         /* rs16: the real pre/post-processing level halves */
    const float *rtw;   /* real FFT: W_n^k, k = 0..nc-1, as re[nc], im[nc], re/2, im/2 */
    const int16_t *rtw16;
    float *scal_tw;     /* scalar engine twiddles, per stage */
    size_t work_bytes;
    void *work;         /* used by dsp_fft_execute */
    void *mem;          /* everything above that is allocated */
};

/* Complex engines: one transform of length p->nc, in -> out (interleaved
 * user format; in == out allowed), work = p->work_bytes bytes.
 * itype/otype: 0 = cf32, 1 = cs16 (float engine converts, scaling the
 * output by `scale`). inverse: conjugate transform. */
void fft_scalar_run(const dsp_fft_plan *p, const void *in, int itype, void *out, int otype,
                    int inverse, float scale, void *work);
#ifdef DSP_FFT_NEON
void fft_f32_run(const dsp_fft_plan *p, const void *in, int itype, void *out, int otype,
                 int inverse, float scale, void *work);
void fft_s16_run(const dsp_fft_plan *p, const int16_t *in, int16_t *out, int inverse, void *work);
/* Real transforms: forward post-processing (inverse = 0: Z[0..nc) in x ->
 * X[0..nc] in z) or inverse pre-processing (X[0..nc] -> Z[0..nc)); x == z
 * allowed. */
/* Which generated-kernel set this call uses (fft_kset.h), or NULL for the
 * C kernels (radix-8 plans). AUTO picks by the core the thread runs on
 * now; both sets give the same bits, so a migration only changes speed. */
struct fft_kset;
const struct fft_kset *fft_kset_for(const dsp_fft_plan *p);
void fft_real_f32_neon(const float *tw, const float *x, float *z, int nc, int inverse);
void fft_real_s16_neon(const int16_t *tw, const int16_t *x, int16_t *z, int nc, int inverse,
                       int halve);
#endif

#endif
