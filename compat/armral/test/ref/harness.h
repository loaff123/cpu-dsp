/* Side-by-side harness: real ArmRAL (ref_armral_*) against cpu-dsp
 * (armral_*) on identical inputs. */
#ifndef ARMRAL_COMPAT_HARNESS_H
#define ARMRAL_COMPAT_HARNESS_H
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "armral.h"
#include "ref_proto.h"

extern uint64_t h_rs;
static inline uint64_t h_rnd(void)
{
    h_rs ^= h_rs << 13;
    h_rs ^= h_rs >> 7;
    h_rs ^= h_rs << 17;
    return h_rs;
}
static inline double h_unif(void) { return ((h_rnd() >> 11) + 0.5) / 9007199254740992.0; }
static inline double h_gauss(void)
{
    return sqrt(-2 * log(h_unif())) * cos(6.283185307179586 * h_unif());
}
static inline void h_bytes(void *p, size_t n)
{
    uint8_t *b = p;
    for (size_t i = 0; i < n; i++)
        b[i] = (uint8_t)h_rnd();
}
static inline int8_t h_sat8(double x)
{
    long q = lrint(x);
    return q > 127 ? 127 : q < -127 ? -127 : (int8_t)q;
}

/* Per-function result record, printed as one table row. */
struct h_res {
    const char *fn;
    const char *kind;                    /* "bit-exact", "numeric", "FER", ... */
    long cases, ok;
    double worst;                        /* numeric: worst relative error (or dB) */
    char note[160];
};
void h_report(struct h_res *r);
int h_failed(void);
void h_res_init(struct h_res *r, const char *fn, const char *kind);
/* bit-exact compare of n bytes; returns 1 if equal */
int h_same(struct h_res *r, const void *a, const void *b, size_t n);
/* status of both libraries must match */
int h_status(struct h_res *r, armral_status a, armral_status b);

/* Numeric comparison: ours and ref against an exact (double) result over
 * n complex values (interleaved re/im doubles); passes when our relative
 * L2 error is at most max(1.25 * ref error, floor). */
void h_numeric(struct h_res *r, const double *ours, const double *ref, const double *exact,
               size_t n, double floor);
/* test families */
void t_crc(void);
void t_ldpc(void);
void t_polar(void);
void t_turbo(void);
void t_tbcc(void);
void t_math(void);
void t_lowphy(void);
void t_linalg(void);
void t_svd(void);
void t_fir(void);
void t_compress(void);
void t_fft(void);
void t_dct(void);
void t_fer(int frames);
#endif
