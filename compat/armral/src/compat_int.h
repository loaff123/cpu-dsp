/* Internal helpers of the ArmRAL-compatible layer (not installed). */
#ifndef ARMRAL_COMPAT_INT_H
#define ARMRAL_COMPAT_INT_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "armral.h"

#if defined(__ARM_NEON) && !defined(NR5G_NO_SIMD) && !defined(ARMRAL_COMPAT_NO_SIMD)
#include <arm_neon.h>
#define AC_NEON 1
#else
#define AC_NEON 0
#endif
/* Kernels copied from ArmRAL 26.10 (third_party/armral, AArch64 NEON builds
 * only), used per core class: AC_TP_A55 in-order cores (Cortex-A55 kernel
 * set), AC_TP_BIG out-of-order cores (A78 / Neoverse-N1 kernel set), as
 * chosen by cpu-fec's fec_core_big(). AC_TP_USE(cond, call) returns call's
 * result when cond holds; other builds keep the C path. */
#if defined(CPUDSP_ARMRAL_TP) && AC_NEON
#include "armral_tp.h"
#include "core.h"
#define AC_TP 1
#define AC_TP_A55 (!fec_core_big())
#define AC_TP_BIG (fec_core_big())
#define AC_TP_ALL 1
#define AC_TP_USE(cond, call) do { if (cond) return call; } while (0)
int ac_tp_pmull(void);   /* 1: the core has PMULL (TBCC encoder) */
#else
#define AC_TP 0
#define AC_TP_USE(cond, call) ((void)0)
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && AC_NEON
#define AC_NEON_FP16 1
#else
#define AC_NEON_FP16 0
#endif

#define AC_LIKELY(x) __builtin_expect(!!(x), 1)
#define AC_UNLIKELY(x) __builtin_expect(!!(x), 0)

/* ---- saturation ---- */
static inline int16_t ac_sat16(int64_t v)
{
    return v > 32767 ? 32767 : v < -32768 ? -32768 : (int16_t)v;
}
static inline int32_t ac_sat32(int64_t v)
{
    return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int32_t)v;
}
static inline int8_t ac_sat8(int v)
{
    return v > 127 ? 127 : v < -128 ? -128 : (int8_t)v;
}

/* ---- half precision ---- */
#ifdef ARMRAL_COMPAT_HALF_IS_UINT16
float ac_h2f(armral_half h);
armral_half ac_f2h(float f);
#else
static inline float ac_h2f(armral_half h) { return (float)h; }
static inline armral_half ac_f2h(float f) { return (armral_half)f; }
#endif

/* ---- packed bits (MSB first) ---- */
static inline int ac_getbit(const uint8_t *p, uint32_t i)
{
    return (p[i >> 3] >> (7 - (i & 7))) & 1;
}
static inline void ac_setbit(uint8_t *p, uint32_t i, int b)
{
    uint8_t m = (uint8_t)(0x80u >> (i & 7));
    p[i >> 3] = (uint8_t)(b ? p[i >> 3] | m : p[i >> 3] & ~m);
}
/* Copy nbits bits from src bit offset so to dst bit offset do. */
void ac_copy_bits(uint8_t *dst, uint32_t d0, const uint8_t *src, uint32_t s0, uint32_t nbits);

/* ---- per-thread decoder contexts (cpu-fec) ---- */
struct nr5g_ldpc_dec;
struct nr5g_polar_dec;
struct lte_turbo_dec;
struct nr5g_ldpc_dec *ac_ldpc_dec(void);
struct nr5g_polar_dec *ac_polar_dec(int L);
struct lte_turbo_dec *ac_turbo_dec(void);
/* Thread-local scratch of at least n bytes (64-byte aligned), reused. */
void *ac_scratch(int slot, size_t n);

/* int16 complex dot product, 64-bit, saturating (matrix-vector rows) */
void ac_dot_i16_sat(uint32_t n, const armral_cmplx_int16_t *a, const armral_cmplx_int16_t *b,
                    armral_cmplx_int16_t *c);

/* C[i][j] = sum_t a(i,t) B[t][j], a(i,t) = A[i ai + t at] (conjugated if
 * conj); B row stride ldb, C row stride ldc. NEON 2 x 8 tiles. */
void ac_gemm_f32(uint32_t m, uint32_t n, uint32_t k, const armral_cmplx_f32_t *A, uint32_t ai,
                 uint32_t at, int conj, const armral_cmplx_f32_t *B, uint32_t ldb,
                 armral_cmplx_f32_t *C, uint32_t ldc);

/* ---- CRC ---- */
int ac_crc_len(armral_crc_type t);
uint32_t ac_crc_bits(armral_crc_type t, const uint8_t *packed, uint32_t nbits);

#endif
