/* armral.h: source-compatible interface to the Arm RAN Acceleration Library
 * (ArmRAL) 26.10 API, implemented by cpu-dsp (libarmral_compat).
 *
 * Copyright 2026 the cpu-dsp authors. SPDX-License-Identifier: Apache-2.0
 *
 * This header was written independently. It declares the same type names,
 * enumeration values, structure layouts, function names, signatures and
 * return codes as ArmRAL's armral.h, so that a program written against
 * ArmRAL builds and links against cpu-dsp without source changes. The
 * enumeration values are interface facts reproduced for compatibility; see
 * THIRD_PARTY_NOTICES in this directory.
 *
 * Conventions (as in ArmRAL):
 *  - bit sequences are packed 8 per byte, most significant bit first;
 *  - LLRs are int8_t, positive meaning bit 0;
 *  - functions return ARMRAL_SUCCESS (0) or a negative armral_status;
 *  - *_noalloc variants take a caller workspace whose size is given by the
 *    matching *_buffer_size function (or the size stated below).
 * Behaviour of individual functions and the places where cpu-dsp deliberately
 * differs from ArmRAL are documented in compat/armral/docs/.
 */
#ifndef ARMRAL_COMPAT_ARMRAL_H
#define ARMRAL_COMPAT_ARMRAL_H

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#else
typedef float float32_t;
#endif
#include <inttypes.h>
#include <stdbool.h>

#define ARMRAL_COMPAT 1            /* identifies the cpu-dsp implementation */
#define ARMRAL_COMPAT_API_VERSION "26.10"

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

/* ---- Status ------------------------------------------------------------ */
typedef enum {
  ARMRAL_SUCCESS = 0,
  ARMRAL_ARGUMENT_ERROR = -1,
  ARMRAL_FAIL = -2,
  ARMRAL_UNSUPPORTED = -3,
  ARMRAL_SME_NOT_ENABLED = -4,
  ARMRAL_FP16_NOT_ENABLED = -5,
} armral_status;

/* Human-readable name of a status code. */
const char *armral_status_to_string(armral_status status);

/* ---- Common types ------------------------------------------------------ */
typedef enum {
  ARMRAL_MOD_QPSK = 0,
  ARMRAL_MOD_16QAM = 1,
  ARMRAL_MOD_64QAM = 2,
  ARMRAL_MOD_256QAM = 3
} armral_modulation_type;

/* Number of fractional bits of an int16 fixed point value (Qm.n, n = value). */
typedef enum {
  ARMRAL_FIXED_POINT_INDEX_Q15 = 15,
  ARMRAL_FIXED_POINT_INDEX_Q1_14 = 14,
  ARMRAL_FIXED_POINT_INDEX_Q2_13 = 13,
  ARMRAL_FIXED_POINT_INDEX_Q3_12 = 12,
  ARMRAL_FIXED_POINT_INDEX_Q4_11 = 11,
  ARMRAL_FIXED_POINT_INDEX_Q5_10 = 10,
  ARMRAL_FIXED_POINT_INDEX_Q6_9 = 9,
  ARMRAL_FIXED_POINT_INDEX_Q7_8 = 8,
  ARMRAL_FIXED_POINT_INDEX_Q8_7 = 7,
  ARMRAL_FIXED_POINT_INDEX_Q9_6 = 6,
  ARMRAL_FIXED_POINT_INDEX_Q10_5 = 5,
  ARMRAL_FIXED_POINT_INDEX_Q11_4 = 4,
  ARMRAL_FIXED_POINT_INDEX_Q12_3 = 3,
  ARMRAL_FIXED_POINT_INDEX_Q13_2 = 2,
  ARMRAL_FIXED_POINT_INDEX_Q14_1 = 1,
  ARMRAL_FIXED_POINT_INDEX_Q15_0 = 0
} armral_fixed_point_index;

typedef enum {
  ARMRAL_CRC_6 = 0,
  ARMRAL_CRC_11 = 1,
  ARMRAL_CRC_16 = 2,
  ARMRAL_CRC_24A = 3,
  ARMRAL_CRC_24B = 4,
  ARMRAL_CRC_24C = 5,
} armral_crc_type;

/* Per-position entries of a polar frozen mask. */
typedef enum {
  ARMRAL_POLAR_INFO_BIT = 0,
  ARMRAL_POLAR_PARITY_BIT = 1,
  ARMRAL_POLAR_FROZEN_BIT = 255
} armral_polar_frozen_bit_type;

typedef enum {
  ARMRAL_POLAR_IBIL_DISABLE = 0,
  ARMRAL_POLAR_IBIL_ENABLE = 1,
} armral_polar_ibil_type;

typedef struct {
  int16_t re;
  int16_t im;
} armral_cmplx_int16_t;

/* IEEE binary16. */
#if defined(__aarch64__) && !defined(__clang__)
typedef float armral_half __attribute__((__mode__(HF)));
#elif defined(__aarch64__) || defined(__FLT16_MAX__)
typedef _Float16 armral_half;
#else
#define ARMRAL_COMPAT_HALF_IS_UINT16 1   /* no compiler support: raw bits */
typedef uint16_t armral_half;
#endif

typedef struct {
  armral_half re;
  armral_half im;
} armral_cmplx_f16_t;

typedef struct {
  float32_t re;
  float32_t im;
} armral_cmplx_f32_t;

/* Complex samples per compressed resource block (O-RAN). */
#define ARMRAL_NUM_COMPLEX_SAMPLES 12

/* One compressed PRB: a shared exponent / scale byte and 24 packed values. */
typedef struct {
  int8_t exp;
  int8_t mantissa[24];
} armral_compressed_data_8bit;
typedef struct {
  int8_t exp;
  int8_t mantissa[27];
} armral_compressed_data_9bit;
typedef struct {
  int8_t exp;
  int8_t mantissa[36];
} armral_compressed_data_12bit;
typedef struct {
  int8_t exp;
  int8_t mantissa[42];
} armral_compressed_data_14bit;

/* ---- Complex vector multiply: c[i] = a[i] * b[i] ------------------------ */
/* int16 variants are Q15 with saturation. *_2 variants take split re/im. */
armral_status armral_cmplx_vecmul_i16(uint32_t n, const armral_cmplx_int16_t *a,
                                      const armral_cmplx_int16_t *b,
                                      armral_cmplx_int16_t *c);
armral_status armral_cmplx_vecmul_i16_2(uint32_t n, const int16_t *a_re,
                                        const int16_t *a_im,
                                        const int16_t *b_re,
                                        const int16_t *b_im, int16_t *c_re,
                                        int16_t *c_im);
armral_status armral_cmplx_vecmul_f16(uint32_t n, const armral_cmplx_f16_t *a,
                                      const armral_cmplx_f16_t *b,
                                      armral_cmplx_f16_t *c);
armral_status armral_cmplx_vecmul_f16_2(uint32_t n, const armral_half *a_re,
                                        const armral_half *a_im,
                                        const armral_half *b_re,
                                        const armral_half *b_im,
                                        armral_half *c_re, armral_half *c_im);
armral_status armral_cmplx_vecmul_f32(uint32_t n, const armral_cmplx_f32_t *a,
                                      const armral_cmplx_f32_t *b,
                                      armral_cmplx_f32_t *c);
armral_status armral_cmplx_vecmul_f32_2(uint32_t n, const float32_t *a_re,
                                        const float32_t *a_im,
                                        const float32_t *b_re,
                                        const float32_t *b_im, float32_t *c_re,
                                        float32_t *c_im);

/* ---- Complex dot product: sum a[i] * b[i] (no conjugation) -------------- */
armral_status armral_cmplx_vecdot_f32(uint32_t n,
                                      const armral_cmplx_f32_t *p_src_a,
                                      const armral_cmplx_f32_t *p_src_b,
                                      armral_cmplx_f32_t *p_src_c);
armral_status armral_cmplx_vecdot_f32_2(uint32_t n, const float32_t *p_src_a_re,
                                        const float32_t *p_src_a_im,
                                        const float32_t *p_src_b_re,
                                        const float32_t *p_src_b_im,
                                        float32_t *p_src_c_re,
                                        float32_t *p_src_c_im);
armral_status armral_cmplx_vecdot_f16(uint32_t n,
                                      const armral_cmplx_f16_t *p_src_a,
                                      const armral_cmplx_f16_t *p_src_b,
                                      armral_cmplx_f16_t *dst);
armral_status armral_cmplx_vecdot_f16_2(
    uint32_t n, const armral_half *p_src_a_re, const armral_half *p_src_a_im,
    const armral_half *p_src_b_re, const armral_half *p_src_b_im,
    armral_half *dst_re, armral_half *dst_im);
/* int16: Q15 inputs, 64-bit accumulation, Q15 saturated result. */
armral_status armral_cmplx_vecdot_i16(uint32_t n,
                                      const armral_cmplx_int16_t *p_src_a,
                                      const armral_cmplx_int16_t *p_src_b,
                                      armral_cmplx_int16_t *p_src_c);
/* SME variant: returns ARMRAL_SME_NOT_ENABLED (no SME support in cpu-dsp). */
armral_status armral_cmplx_vecdot_i16_sme(uint32_t n,
                                          const armral_cmplx_int16_t *p_src_a,
                                          const armral_cmplx_int16_t *p_src_b,
                                          armral_cmplx_int16_t *p_src_c);
armral_status armral_cmplx_vecdot_i16_2(uint32_t n, const int16_t *p_src_a_re,
                                        const int16_t *p_src_a_im,
                                        const int16_t *p_src_b_re,
                                        const int16_t *p_src_b_im,
                                        int16_t *p_src_c_re,
                                        int16_t *p_src_c_im);
/* *_32bit: 32-bit saturating accumulation in Q31. */
armral_status armral_cmplx_vecdot_i16_32bit(uint32_t n,
                                            const armral_cmplx_int16_t *p_src_a,
                                            const armral_cmplx_int16_t *p_src_b,
                                            armral_cmplx_int16_t *p_src_c);
armral_status armral_cmplx_vecdot_i16_2_32bit(
    uint32_t n, const int16_t *p_src_a_re, const int16_t *p_src_a_im,
    const int16_t *p_src_b_re, const int16_t *p_src_b_im, int16_t *p_src_c_re,
    int16_t *p_src_c_im);

/* ---- Matrix-vector products: y = A x, A is m x n row-major -------------- */
/* Batched variants: num_mats matrices, each applied to num_vecs_per_mat
 * vectors; data is interleaved so that consecutive elements belong to
 * consecutive vectors (see docs). *_pa variants take one pointer per matrix
 * element / vector element instead. */
armral_status armral_cmplx_mat_vec_mult_i16(uint16_t m, uint16_t n,
                                            const armral_cmplx_int16_t *p_src_a,
                                            const armral_cmplx_int16_t *p_src_x,
                                            armral_cmplx_int16_t *p_dst);
armral_status armral_cmplx_mat_vec_mult_batch_i16(
    uint16_t num_mats, uint16_t num_vecs_per_mat, uint16_t m, uint16_t n,
    const armral_cmplx_int16_t *p_src_a, const armral_cmplx_int16_t *p_src_x,
    armral_cmplx_int16_t *p_dst);
armral_status armral_cmplx_mat_vec_mult_batch_i16_pa(
    uint16_t num_mats, uint16_t num_vecs_per_mat, uint16_t m, uint16_t n,
    const armral_cmplx_int16_t **p_srcs_a,
    const armral_cmplx_int16_t **p_srcs_x, armral_cmplx_int16_t **p_dsts);
armral_status armral_cmplx_mat_vec_mult_i16_32bit(
    uint16_t m, uint16_t n, const armral_cmplx_int16_t *p_src_a,
    const armral_cmplx_int16_t *p_src_x, armral_cmplx_int16_t *p_dst);
armral_status armral_cmplx_mat_vec_mult_batch_i16_32bit(
    uint16_t num_mats, uint16_t num_vecs_per_mat, uint16_t m, uint16_t n,
    const armral_cmplx_int16_t *p_src_a, const armral_cmplx_int16_t *p_src_x,
    armral_cmplx_int16_t *p_dst);
armral_status armral_cmplx_mat_vec_mult_batch_i16_32bit_pa(
    uint16_t num_mats, uint16_t num_vecs_per_mat, uint16_t m, uint16_t n,
    const armral_cmplx_int16_t **p_srcs_a,
    const armral_cmplx_int16_t **p_srcs_x, armral_cmplx_int16_t **p_dsts);
armral_status armral_cmplx_mat_vec_mult_f16(uint16_t m, uint16_t n,
                                            const armral_cmplx_f16_t *p_src_a,
                                            const armral_cmplx_f16_t *p_src_x,
                                            armral_cmplx_f16_t *p_dst);
armral_status armral_cmplx_mat_vec_mult_f32(uint16_t m, uint16_t n,
                                            const armral_cmplx_f32_t *p_src_a,
                                            const armral_cmplx_f32_t *p_src_x,
                                            armral_cmplx_f32_t *p_dst);
armral_status armral_cmplx_mat_vec_mult_batch_f32(
    uint16_t num_mats, uint16_t num_vecs_per_mat, uint16_t m, uint16_t n,
    const armral_cmplx_f32_t *p_src_a, const armral_cmplx_f32_t *p_src_x,
    armral_cmplx_f32_t *p_dst);
armral_status armral_cmplx_mat_vec_mult_batch_f32_pa(
    uint16_t num_mats, uint16_t num_vecs_per_mat, uint16_t m, uint16_t n,
    const armral_cmplx_f32_t **p_srcs_a, const armral_cmplx_f32_t **p_srcs_x,
    armral_cmplx_f32_t **p_dsts);

/* ---- Matrix-matrix products: C (m x n) = A (m x k) B (k x n), row-major -- */
armral_status armral_cmplx_matmul_i16(uint16_t m, uint16_t n, uint16_t k,
                                      const armral_cmplx_int16_t *p_src_a,
                                      const armral_cmplx_int16_t *p_src_b,
                                      armral_cmplx_int16_t *p_dst);
armral_status
armral_cmplx_matmul_i16_noalloc(uint16_t m, uint16_t n, uint16_t k,
                                const armral_cmplx_int16_t *p_src_a,
                                const armral_cmplx_int16_t *p_src_b,
                                armral_cmplx_int16_t *p_dst, void *buffer);
armral_status armral_cmplx_matmul_i16_32bit(uint16_t m, uint16_t n, uint16_t k,
                                            const armral_cmplx_int16_t *p_src_a,
                                            const armral_cmplx_int16_t *p_src_b,
                                            armral_cmplx_int16_t *p_dst);
armral_status armral_cmplx_matmul_f32(uint16_t m, uint16_t n, uint16_t k,
                                      const armral_cmplx_f32_t *p_src_a,
                                      const armral_cmplx_f32_t *p_src_b,
                                      armral_cmplx_f32_t *p_dst);
/* C (m x m) = A A^H, A is m x n. */
armral_status armral_cmplx_matmul_aah_f32(uint16_t m, uint16_t n,
                                          const armral_cmplx_f32_t *p_src_a,
                                          armral_cmplx_f32_t *p_dst_c);
/* C (m x n) = A^H B, A is k x m, B is k x n. */
armral_status armral_cmplx_matmul_ahb_f32(uint16_t m, uint16_t n, uint16_t k,
                                          const armral_cmplx_f32_t *p_src_a,
                                          const armral_cmplx_f32_t *p_src_b,
                                          armral_cmplx_f32_t *p_dst);
/* Fixed-size products of column-major matrices. The *_iq variants take
 * split re/im planes. */
armral_status armral_cmplx_mat_mult_2x2_f16(const armral_cmplx_f16_t *p_src_a,
                                            const armral_cmplx_f16_t *p_src_b,
                                            armral_cmplx_f16_t *p_dst);
armral_status armral_cmplx_mat_mult_4x4_f16(const armral_cmplx_f16_t *p_src_a,
                                            const armral_cmplx_f16_t *p_src_b,
                                            armral_cmplx_f16_t *p_dst);
armral_status armral_cmplx_mat_mult_2x2_f32(const armral_cmplx_f32_t *p_src_a,
                                            const armral_cmplx_f32_t *p_src_b,
                                            armral_cmplx_f32_t *p_dst);
armral_status armral_cmplx_mat_mult_2x2_f32_iq(const float32_t *src_a_re,
                                               const float32_t *src_a_im,
                                               const float32_t *src_b_re,
                                               const float32_t *src_b_im,
                                               float32_t *dst_re,
                                               float32_t *dst_im);
armral_status armral_cmplx_mat_mult_4x4_f32(const armral_cmplx_f32_t *p_src_a,
                                            const armral_cmplx_f32_t *p_src_b,
                                            armral_cmplx_f32_t *p_dst);
armral_status armral_cmplx_mat_mult_4x4_f32_iq(const float32_t *src_a_re,
                                               const float32_t *src_a_im,
                                               const float32_t *src_b_re,
                                               const float32_t *src_b_im,
                                               float32_t *dst_re,
                                               float32_t *dst_im);

/* ---- MIMO solve: x = G y per subcarrier --------------------------------- */
/* y: int16 fixed point (format per receive antenna), G: float planes with
 * one matrix per num_sc_per_g subcarriers, x: int16 in num_fract_bits_x. */
armral_status
armral_solve_2x2_f32(uint32_t num_sub_carrier, uint32_t num_sc_per_g,
                     const armral_cmplx_int16_t *p_y, uint32_t p_ystride,
                     const armral_fixed_point_index *p_y_num_fract_bits,
                     const float32_t *p_g_real, const float32_t *p_g_imag,
                     uint32_t p_gstride, armral_cmplx_int16_t *p_x,
                     uint32_t p_xstride,
                     armral_fixed_point_index num_fract_bits_x);
armral_status
armral_solve_2x4_f32(uint32_t num_sub_carrier, uint32_t num_sc_per_g,
                     const armral_cmplx_int16_t *p_y, uint32_t p_ystride,
                     const armral_fixed_point_index *p_y_num_fract_bits,
                     const float32_t *p_g_real, const float32_t *p_g_imag,
                     uint32_t p_gstride, armral_cmplx_int16_t *p_x,
                     uint32_t p_xstride,
                     armral_fixed_point_index num_fract_bits_x);
armral_status
armral_solve_4x4_f32(uint32_t num_sub_carrier, uint32_t num_sc_per_g,
                     const armral_cmplx_int16_t *p_y, uint32_t p_ystride,
                     const armral_fixed_point_index *p_y_num_fract_bits,
                     const float32_t *p_g_real, const float32_t *p_g_imag,
                     uint32_t p_gstride, armral_cmplx_int16_t *p_x,
                     uint32_t p_xstride,
                     armral_fixed_point_index num_fract_bits_x);
armral_status
armral_solve_1x4_f32(uint32_t num_sub_carrier, uint32_t num_sc_per_g,
                     const armral_cmplx_int16_t *p_y, uint32_t p_ystride,
                     const armral_fixed_point_index *p_y_num_fract_bits,
                     const float32_t *p_g_real, const float32_t *p_g_imag,
                     uint32_t p_gstride, armral_cmplx_int16_t *p_x,
                     armral_fixed_point_index num_fract_bits_x);
armral_status
armral_solve_1x2_f32(uint32_t num_sub_carrier, uint32_t num_sc_per_g,
                     const armral_cmplx_int16_t *p_y, uint32_t p_ystride,
                     const armral_fixed_point_index *p_y_num_fract_bits,
                     const float32_t *p_g_real, const float32_t *p_g_imag,
                     uint32_t p_gstride, armral_cmplx_int16_t *p_x,
                     armral_fixed_point_index num_fract_bits_x);

/* ---- Matrix inversion --------------------------------------------------- */
/* size x size, row-major. Hermitian variants: sizes 2, 3, 4, 8, 16;
 * general variants: 2, 3, 4, 8, 16. Batched: matrix element e of matrix b
 * at p_src[e * num_mats + b] (see docs); *_pa: one pointer per element. */
armral_status armral_cmplx_hermitian_mat_inverse_f32(
    uint32_t size, const armral_cmplx_f32_t *p_src, armral_cmplx_f32_t *p_dst);
armral_status armral_cmplx_hermitian_mat_inverse_f16(
    uint32_t size, const armral_cmplx_f16_t *p_src, armral_cmplx_f16_t *p_dst);
armral_status armral_cmplx_mat_inverse_f32(uint32_t size,
                                           const armral_cmplx_f32_t *p_src,
                                           armral_cmplx_f32_t *p_dst);
armral_status
armral_cmplx_hermitian_mat_inverse_batch_f32(uint32_t num_mats, uint32_t size,
                                             const armral_cmplx_f32_t *p_src,
                                             armral_cmplx_f32_t *p_dst);
armral_status
armral_cmplx_mat_inverse_batch_f32(uint32_t num_mats, uint32_t size,
                                   const armral_cmplx_f32_t *p_src,
                                   armral_cmplx_f32_t *p_dst);
armral_status armral_cmplx_hermitian_mat_inverse_batch_f32_pa(
    uint32_t num_mats, uint32_t size, const armral_cmplx_f32_t **p_srcs,
    armral_cmplx_f32_t **p_dsts);
armral_status
armral_cmplx_mat_inverse_batch_f32_pa(uint32_t num_mats, uint32_t size,
                                      const armral_cmplx_f32_t **p_srcs,
                                      armral_cmplx_f32_t **p_dsts);

/* Regularised pseudo-inverse of an m x n matrix:
 * m <= n: A^H (A A^H + lambda I)^-1, else (A^H A + lambda I)^-1 A^H. */
armral_status
armral_cmplx_pseudo_inverse_direct_f32(uint16_t m, uint16_t n, float32_t lambda,
                                       const armral_cmplx_f32_t *p_src,
                                       armral_cmplx_f32_t *p_dst);
armral_status armral_cmplx_pseudo_inverse_direct_f32_noalloc(
    uint16_t m, uint16_t n, float32_t lambda, const armral_cmplx_f32_t *p_src,
    armral_cmplx_f32_t *p_dst, void *buffer);

/* ---- Sequences, modulation --------------------------------------------- */
/* Length-31 Gold sequence c(n) of TS 38.211 5.2.1, packed, c_init = seed. */
armral_status armral_seq_generator(uint32_t sequence_len, uint32_t seed,
                                   uint8_t *p_dst);
/* TS 38.211 5.1 modulation of nbits packed bits to Q2.13 symbols. */
armral_status armral_modulation(uint32_t nbits, armral_modulation_type mod_type,
                                const uint8_t *p_src,
                                armral_cmplx_int16_t *p_dst);
/* Max-log soft demapping of Q2.13 symbols to int8 LLRs; ulp is the LLR
 * scale (see docs). */
armral_status armral_demodulation(uint32_t n_symbols, uint16_t ulp,
                                  armral_modulation_type mod_type,
                                  const armral_cmplx_int16_t *p_src,
                                  int8_t *p_dst);
/* Correlation coefficient of two complex Q15 sequences. */
armral_status armral_corr_coeff_i16(uint32_t n,
                                    const armral_cmplx_int16_t *p_src_a,
                                    const armral_cmplx_int16_t *p_src_b,
                                    armral_cmplx_int16_t *c);

/* ---- FIR filters -------------------------------------------------------- */
/* output[i] = sum_j coeffs[j] input[i + j] (input holds size + taps - 1
 * samples, see docs); decimate_2 keeps every second output. */
armral_status armral_fir_filter_cf32(uint32_t size, uint32_t taps,
                                     const armral_cmplx_f32_t *input,
                                     const armral_cmplx_f32_t *coeffs,
                                     armral_cmplx_f32_t *output);
armral_status armral_fir_filter_cf32_decimate_2(
    uint32_t size, uint32_t taps, const armral_cmplx_f32_t *input,
    const armral_cmplx_f32_t *coeffs, armral_cmplx_f32_t *output);
armral_status armral_fir_filter_cf16(uint32_t size, uint32_t taps,
                                     const armral_cmplx_f16_t *input,
                                     const armral_cmplx_f16_t *coeffs,
                                     armral_cmplx_f16_t *output);
armral_status armral_fir_filter_cf16_decimate_2(
    uint32_t size, uint32_t taps, const armral_cmplx_f16_t *input,
    const armral_cmplx_f16_t *coeffs, armral_cmplx_f16_t *output);
armral_status armral_fir_filter_cs16(uint32_t size, uint32_t taps,
                                     const armral_cmplx_int16_t *input,
                                     const armral_cmplx_int16_t *coeffs,
                                     armral_cmplx_int16_t *output);
armral_status armral_fir_filter_cs16_decimate_2(
    uint32_t size, uint32_t taps, const armral_cmplx_int16_t *input,
    const armral_cmplx_int16_t *coeffs, armral_cmplx_int16_t *output);

/* ---- O-RAN fronthaul compression (12 complex samples per PRB) ----------- */
/* scale: optional per-call complex scale factor (NULL for none). */
armral_status armral_mu_law_compr_8bit(uint32_t n_prb,
                                       const armral_cmplx_int16_t *src,
                                       armral_compressed_data_8bit *dst,
                                       const armral_cmplx_int16_t *scale);
armral_status armral_mu_law_compr_9bit(uint32_t n_prb,
                                       const armral_cmplx_int16_t *src,
                                       armral_compressed_data_9bit *dst,
                                       const armral_cmplx_int16_t *scale);
armral_status armral_mu_law_compr_14bit(uint32_t n_prb,
                                        const armral_cmplx_int16_t *src,
                                        armral_compressed_data_14bit *dst,
                                        const armral_cmplx_int16_t *scale);
armral_status armral_mu_law_decompr_8bit(uint32_t n_prb,
                                         const armral_compressed_data_8bit *src,
                                         armral_cmplx_int16_t *dst,
                                         const armral_cmplx_int16_t *scale);
armral_status armral_mu_law_decompr_9bit(uint32_t n_prb,
                                         const armral_compressed_data_9bit *src,
                                         armral_cmplx_int16_t *dst,
                                         const armral_cmplx_int16_t *scale);
armral_status armral_mu_law_decompr_14bit(
    uint32_t n_prb, const armral_compressed_data_14bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);
armral_status
armral_block_scaling_compr_8bit(uint32_t n_prb, const armral_cmplx_int16_t *src,
                                armral_compressed_data_8bit *dst,
                                const armral_cmplx_int16_t *scale);
armral_status
armral_block_scaling_compr_9bit(uint32_t n_prb, const armral_cmplx_int16_t *src,
                                armral_compressed_data_9bit *dst,
                                const armral_cmplx_int16_t *scale);
armral_status armral_block_scaling_compr_14bit(
    uint32_t n_prb, const armral_cmplx_int16_t *src,
    armral_compressed_data_14bit *dst, const armral_cmplx_int16_t *scale);
armral_status armral_block_scaling_decompr_8bit(
    uint32_t n_prb, const armral_compressed_data_8bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);
armral_status armral_block_scaling_decompr_9bit(
    uint32_t n_prb, const armral_compressed_data_9bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);
armral_status armral_block_scaling_decompr_14bit(
    uint32_t n_prb, const armral_compressed_data_14bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);
armral_status armral_block_float_compr_8bit(uint32_t n_prb,
                                            const armral_cmplx_int16_t *src,
                                            armral_compressed_data_8bit *dst,
                                            const armral_cmplx_int16_t *scale);
armral_status armral_block_float_compr_9bit(uint32_t n_prb,
                                            const armral_cmplx_int16_t *src,
                                            armral_compressed_data_9bit *dst,
                                            const armral_cmplx_int16_t *scale);
armral_status armral_block_float_compr_12bit(uint32_t n_prb,
                                             const armral_cmplx_int16_t *src,
                                             armral_compressed_data_12bit *dst,
                                             const armral_cmplx_int16_t *scale);
armral_status armral_block_float_compr_14bit(uint32_t n_prb,
                                             const armral_cmplx_int16_t *src,
                                             armral_compressed_data_14bit *dst,
                                             const armral_cmplx_int16_t *scale);
armral_status armral_block_float_decompr_8bit(
    uint32_t n_prb, const armral_compressed_data_8bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);
armral_status armral_block_float_decompr_9bit(
    uint32_t n_prb, const armral_compressed_data_9bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);
armral_status armral_block_float_decompr_12bit(
    uint32_t n_prb, const armral_compressed_data_12bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);
armral_status armral_block_float_decompr_14bit(
    uint32_t n_prb, const armral_compressed_data_14bit *src,
    armral_cmplx_int16_t *dst, const armral_cmplx_int16_t *scale);

/* ---- CRC (TS 38.212 5.1) ------------------------------------------------ */
/* CRC of nbits packed bits, right-aligned in *crc. */
armral_status armral_crc_compute(armral_crc_type type, uint32_t nbits,
                                 const uint8_t *input, uint64_t *crc);
/* Append the CRC after bit nbits of input (needs room for nbits + L bits). */
armral_status armral_crc_attach(armral_crc_type type, uint32_t nbits,
                                uint8_t *input);
/* Legacy whole-byte forms (size in bytes). le: bit 0 is the MSB of each
 * 64-bit word; be: bytes in natural packed order. */
armral_status armral_crc24_a_le(uint32_t size, const uint64_t *input,
                                uint64_t *crc24);
armral_status armral_crc24_a_be(uint32_t size, const uint64_t *input,
                                uint64_t *crc24);
armral_status armral_crc24_b_le(uint32_t size, const uint64_t *input,
                                uint64_t *crc24);
armral_status armral_crc24_b_be(uint32_t size, const uint64_t *input,
                                uint64_t *crc24);
armral_status armral_crc24_c_le(uint32_t size, const uint64_t *input,
                                uint64_t *crc24);
armral_status armral_crc24_c_be(uint32_t size, const uint64_t *input,
                                uint64_t *crc24);
armral_status armral_crc16_le(uint32_t size, const uint64_t *input,
                              uint64_t *crc16);
armral_status armral_crc16_be(uint32_t size, const uint64_t *input,
                              uint64_t *crc16);
armral_status armral_crc11_le(uint32_t size, const uint64_t *input,
                              uint64_t *crc11);
armral_status armral_crc11_be(uint32_t size, const uint64_t *input,
                              uint64_t *crc11);
armral_status armral_crc6_le(uint32_t size, const uint64_t *input,
                             uint64_t *crc6);
armral_status armral_crc6_be(uint32_t size, const uint64_t *input,
                             uint64_t *crc6);

/* ---- Polar codes (TS 38.212 5.3.1, 5.4.1) -------------------------------- */
/* Frozen mask of n bytes (armral_polar_frozen_bit_type per u index). */
armral_status armral_polar_frozen_mask(uint32_t n, uint32_t e, uint32_t k,
                                       uint32_t n_pc, uint32_t n_pc_wm,
                                       uint8_t *frozen);
/* Place k packed info bits c into the n-bit u, computing parity bits. */
armral_status armral_polar_subchannel_interleave(uint32_t n, uint32_t kplus,
                                                 const uint8_t *frozen,
                                                 const uint8_t *c, uint8_t *u);
/* Extract the k info bits of u into c. */
armral_status armral_polar_subchannel_deinterleave(uint32_t k,
                                                   const uint8_t *frozen,
                                                   const uint8_t *u,
                                                   uint8_t *c);
/* d = u G_N, n bits packed. */
armral_status armral_polar_encode_block(uint32_t n, const uint8_t *p_u_seq_in,
                                        uint8_t *p_d_seq_out);
/* SC (l = 1) or SCL (l = 2, 4, 8) decoding of n LLRs; writes l candidate u
 * sequences of n bits, best first. */
armral_status armral_polar_decode_block(uint32_t n, const uint8_t *frozen,
                                        uint32_t l, const int8_t *p_llr_in,
                                        uint8_t *p_u_seq_out);
/* Sub-block interleaving, bit selection and (i_bil) channel interleaving. */
armral_status armral_polar_rate_matching(uint32_t n, uint32_t e, uint32_t k,
                                         armral_polar_ibil_type i_bil,
                                         const uint8_t *p_d_seq_in,
                                         uint8_t *p_f_seq_out);
/* buffer: (n + 7) / 8 bytes, or (n + e + 7) / 8 with i_bil. */
armral_status armral_polar_rate_matching_noalloc(
    uint32_t n, uint32_t e, uint32_t k, armral_polar_ibil_type i_bil,
    const uint8_t *p_d_seq_in, uint8_t *p_f_seq_out, void *buffer);
armral_status armral_polar_rate_recovery(uint32_t n, uint32_t e, uint32_t k,
                                         armral_polar_ibil_type i_bil,
                                         const int8_t *p_llr_in,
                                         int8_t *p_llr_out);
/* buffer: n + e bytes. */
armral_status armral_polar_rate_recovery_noalloc(
    uint32_t n, uint32_t e, uint32_t k, armral_polar_ibil_type i_bil,
    const int8_t *p_llr_in, int8_t *p_llr_out, void *buffer);
/* Legacy: CRC24B attachment / check (prefer armral_crc_attach/compute). */
armral_status armral_polar_crc_attachment(const uint8_t *data_in, uint32_t a,
                                          uint8_t *data_out);
armral_status armral_polar_crc_attachment_noalloc(const uint8_t *data_in,
                                                  uint32_t a, uint8_t *data_out,
                                                  void *buffer);
uint32_t armral_polar_crc_attachment_noalloc_buffer_size(uint32_t a);
bool armral_polar_crc_check(const uint8_t *data_in, uint32_t k);
bool armral_polar_crc_check_noalloc(const uint8_t *data_in, uint32_t k,
                                    void *buffer);
uint32_t armral_polar_crc_check_noalloc_buffer_size(uint32_t k);

/* ---- FFT ---------------------------------------------------------------- */
typedef struct armral_fft_plan_t armral_fft_plan_t;

typedef enum {
  ARMRAL_FFT_FORWARDS = -1,
  ARMRAL_FFT_BACKWARDS = 1,
} armral_fft_direction_t;

typedef enum {
  ARMRAL_FFT_IO_R_F16,
  ARMRAL_FFT_IO_R_F32,
  ARMRAL_FFT_IO_R_Q0_7,
  ARMRAL_FFT_IO_R_UQ0_8,
  ARMRAL_FFT_IO_R_Q0_15,
  ARMRAL_FFT_IO_R_UQ0_16,
  ARMRAL_FFT_IO_R_Q0_31,
  ARMRAL_FFT_IO_R_UQ0_32,
  ARMRAL_FFT_IO_C_F16,
  ARMRAL_FFT_IO_C_F32,
  ARMRAL_FFT_IO_C_S16,
  ARMRAL_FFT_IO_C_Q0_15 = ARMRAL_FFT_IO_C_S16,
} armral_fft_io_type;

typedef enum {
  ARMRAL_FFT_COMPUTE_F16,
  ARMRAL_FFT_COMPUTE_F32,
  ARMRAL_FFT_COMPUTE_Q0_7,
  ARMRAL_FFT_COMPUTE_Q0_15,
} armral_fft_compute_type;

/* Unnormalised transforms, y[k] = sum_j x[j] exp(dir * 2 pi i jk / n). */
armral_status armral_fft_create_plan(armral_fft_plan_t **p, int n0,
                                     armral_fft_direction_t dir,
                                     armral_fft_io_type in_type,
                                     armral_fft_compute_type compute_type,
                                     armral_fft_io_type out_type);
armral_status armral_fft_create_plan_sme(armral_fft_plan_t **p, int n0,
                                         armral_fft_direction_t dir,
                                         armral_fft_io_type in_type,
                                         armral_fft_compute_type compute_type,
                                         armral_fft_io_type out_type);
armral_status armral_fft_create_2d_plan(armral_fft_plan_t **p, int n0, int n1,
                                        armral_fft_direction_t dir,
                                        armral_fft_io_type in_type,
                                        armral_fft_compute_type compute_type,
                                        armral_fft_io_type out_type);
armral_status armral_fft_create_2d_plan_sme(
    armral_fft_plan_t **p, int n0, int n1, armral_fft_direction_t dir,
    armral_fft_io_type in_type, armral_fft_compute_type compute_type,
    armral_fft_io_type out_type);
armral_status armral_fft_execute(const armral_fft_plan_t *p, const void *x,
                                 void *y);
armral_status armral_fft_destroy_plan(armral_fft_plan_t **p);

armral_status armral_fft_create_plan_cf32(armral_fft_plan_t **p, int n,
                                          armral_fft_direction_t dir);
armral_status armral_fft_create_2d_plan_cf32(armral_fft_plan_t **p, int n0,
                                             int n1,
                                             armral_fft_direction_t dir);
armral_status armral_fft_execute_cf32(const armral_fft_plan_t *p,
                                      const armral_cmplx_f32_t *x,
                                      armral_cmplx_f32_t *y);
armral_status armral_fft_destroy_plan_cf32(armral_fft_plan_t **p);

armral_status armral_fft_create_plan_cf16(armral_fft_plan_t **p, int n,
                                          armral_fft_direction_t dir);
armral_status armral_fft_create_2d_plan_cf16(armral_fft_plan_t **p, int n0,
                                             int n1,
                                             armral_fft_direction_t dir);
armral_status armral_fft_execute_cf16(const armral_fft_plan_t *p,
                                      const armral_cmplx_f16_t *x,
                                      armral_cmplx_f16_t *y);
armral_status armral_fft_destroy_plan_cf16(armral_fft_plan_t **p);

armral_status armral_fft_create_plan_cs16(armral_fft_plan_t **p, int n,
                                          armral_fft_direction_t dir);
armral_status armral_fft_create_2d_plan_cs16(armral_fft_plan_t **p, int n0,
                                             int n1,
                                             armral_fft_direction_t dir);
armral_status armral_fft_execute_cs16(const armral_fft_plan_t *p,
                                      const armral_cmplx_int16_t *x,
                                      armral_cmplx_int16_t *y);
armral_status armral_fft_destroy_plan_cs16(armral_fft_plan_t **p);

/* Real-to-complex (n / 2 + 1 outputs) and complex-to-real transforms. */
armral_status armral_fft_create_plan_f32_cf32(armral_fft_plan_t **p, int n);
armral_status armral_fft_create_2d_plan_f32_cf32(armral_fft_plan_t **p, int n0,
                                                 int n1);
armral_status armral_fft_execute_f32_cf32(const armral_fft_plan_t *p,
                                          const float32_t *x,
                                          armral_cmplx_f32_t *y);
armral_status armral_fft_destroy_plan_f32_cf32(armral_fft_plan_t **p);

armral_status armral_fft_create_plan_f16_cf32(armral_fft_plan_t **p, int n);
armral_status armral_fft_create_2d_plan_f16_cf32(armral_fft_plan_t **p, int n0,
                                                 int n1);
armral_status armral_fft_execute_f16_cf32(const armral_fft_plan_t *p,
                                          const armral_half *x,
                                          armral_cmplx_f32_t *y);
armral_status armral_fft_destroy_plan_f16_cf32(armral_fft_plan_t **p);

armral_status armral_fft_create_plan_cf32_f32(armral_fft_plan_t **p, int n);
armral_status armral_fft_create_2d_plan_cf32_f32(armral_fft_plan_t **p, int n0,
                                                 int n1);
armral_status armral_fft_execute_cf32_f32(const armral_fft_plan_t *p,
                                          const armral_cmplx_f32_t *x,
                                          float32_t *y);
armral_status armral_fft_destroy_plan_cf32_f32(armral_fft_plan_t **p);

armral_status armral_fft_create_plan_cf32_f16(armral_fft_plan_t **p, int n);
armral_status armral_fft_create_2d_plan_cf32_f16(armral_fft_plan_t **p, int n0,
                                                 int n1);
armral_status armral_fft_execute_cf32_f16(const armral_fft_plan_t *p,
                                          const armral_cmplx_f32_t *x,
                                          armral_half *y);
armral_status armral_fft_destroy_plan_cf32_f16(armral_fft_plan_t **p);

/* ---- DCT (float16) ------------------------------------------------------ */
typedef struct armral_dct_plan_t armral_dct_plan_t;
armral_status armral_dct_create_batch_plan_f16(armral_dct_plan_t **p, int n,
                                               int howmany, int istride,
                                               int idist, int ostride,
                                               int odist);
armral_status armral_dct_execute_f16(const armral_dct_plan_t *p,
                                     const armral_half *in, armral_half *out);
armral_status armral_dct_destroy_plan_f16(armral_dct_plan_t **p);
armral_status armral_dct_print_plan_f16(armral_dct_plan_t *p);

/* ---- LDPC (TS 38.212 5.2.2, 5.3.2, 5.4.2) -------------------------------- */
typedef enum {
  LDPC_BASE_GRAPH_1,
  LDPC_BASE_GRAPH_2
} armral_ldpc_graph_t;

/* Base graph in compressed-row form; shifts[row_start * 8 + i_ls * ncols
 * + j] is the shift of the j-th entry of a row for lifting set i_ls. */
typedef struct {
  uint32_t nrows;
  uint32_t nmessage_bits;
  uint32_t ncodeword_bits;
  const uint32_t *row_start_inds;
  const uint32_t *col_inds;
  const uint32_t *shifts;
} armral_ldpc_base_graph_t;

/* Decoder options (OR together at most one of each group). */
#define ARMRAL_LDPC_DEFAULT_OPTIONS 0
#define ARMRAL_LDPC_CRC_NO (1 << 1)
#define ARMRAL_LDPC_CRC_16 (1 << 2)
#define ARMRAL_LDPC_CRC_24A (1 << 3)
#define ARMRAL_LDPC_CRC_24B (1 << 4)
#define ARMRAL_LDPC_CRC_EVERY_ITER (1 << 5)
#define ARMRAL_LDPC_CRC_END_ITER (1 << 6)
#define ARMRAL_LDPC_FILLER_BITS_IMPLICIT (1 << 7)
#define ARMRAL_LDPC_FILLER_BITS_EXPLICIT (1 << 8)
#define ARMRAL_LDPC_PARITY_CHECK_ENABLE (1 << 9)
#define ARMRAL_LDPC_PARITY_CHECK_DISABLE (1 << 10)

const armral_ldpc_base_graph_t *
armral_ldpc_get_base_graph(armral_ldpc_graph_t bg);
/* data_in: K - len_filler_bits packed bits (K = 22z / 10z); data_out:
 * N = 66z / 50z packed bits (the first 2z columns are punctured). */
armral_status armral_ldpc_encode_block(const uint8_t *data_in,
                                       armral_ldpc_graph_t bg, uint32_t z,
                                       uint32_t len_filler_bits,
                                       uint8_t *data_out);
armral_status armral_ldpc_encode_block_noalloc(const uint8_t *data_in,
                                               armral_ldpc_graph_t bg,
                                               uint32_t z,
                                               uint32_t len_filler_bits,
                                               uint8_t *data_out, void *buffer);
uint32_t armral_ldpc_encode_block_noalloc_buffer_size(armral_ldpc_graph_t bg,
                                                      uint32_t z,
                                                      uint32_t len_filler_bits);
/* n LLRs from codeword position 2z on; data_out: K - len_filler_bits packed
 * bits. Returns ARMRAL_FAIL when a requested CRC does not pass. */
armral_status armral_ldpc_decode_block(uint32_t n, const int8_t *llrs,
                                       armral_ldpc_graph_t bg, uint32_t z,
                                       uint32_t len_filler_bits,
                                       uint8_t *data_out, uint32_t its_max,
                                       uint32_t *its_out, uint32_t options);
armral_status armral_ldpc_decode_block_noalloc(
    uint32_t n, const int8_t *llrs, armral_ldpc_graph_t bg, uint32_t z,
    uint32_t len_filler_bits, uint8_t *data_out, uint32_t its_max,
    uint32_t *its_out, uint32_t options, void *buffer);
uint32_t armral_ldpc_decode_block_noalloc_buffer_size(armral_ldpc_graph_t bg,
                                                      uint32_t z,
                                                      uint32_t its_max);
/* k: systematic bits including filler (22z / 10z); nref: limited buffer
 * size, 0 for none. */
armral_status armral_ldpc_rate_matching(armral_ldpc_graph_t bg, uint32_t z,
                                        uint32_t e, uint32_t nref,
                                        uint32_t len_filler_bits, uint32_t k,
                                        uint32_t rv, armral_modulation_type mod,
                                        const uint8_t *src, uint8_t *dst);
armral_status armral_ldpc_rate_matching_noalloc(
    armral_ldpc_graph_t bg, uint32_t z, uint32_t e, uint32_t nref,
    uint32_t len_filler_bits, uint32_t k, uint32_t rv,
    armral_modulation_type mod, const uint8_t *src, uint8_t *dst, void *buffer);
/* e LLRs -> N LLRs in dst; filler positions are set to +127. */
armral_status armral_ldpc_rate_recovery(armral_ldpc_graph_t bg, uint32_t z,
                                        uint32_t e, uint32_t nref,
                                        uint32_t len_filler_bits, uint32_t k,
                                        uint32_t rv, armral_modulation_type mod,
                                        const int8_t *src, int8_t *dst);
armral_status armral_ldpc_rate_recovery_noalloc(
    armral_ldpc_graph_t bg, uint32_t z, uint32_t e, uint32_t nref,
    uint32_t len_filler_bits, uint32_t k, uint32_t rv,
    armral_modulation_type mod, const int8_t *src, int8_t *dst, void *buffer);

/* ---- LTE turbo (TS 36.212 5.1.3.2, 5.1.4.1) ------------------------------ */
/* Fills 1065744 uint16_t with the QPP permutations of every block size. */
armral_status armral_turbo_perm_idx_init(uint16_t *buffer);
/* k packed bits -> three streams of k + 4 packed bits. */
armral_status armral_turbo_encode_block(const uint8_t *src, uint32_t k,
                                        uint8_t *dst0, uint8_t *dst1,
                                        uint8_t *dst2);
armral_status armral_turbo_encode_block_noalloc(const uint8_t *src, uint32_t k,
                                                uint8_t *dst0, uint8_t *dst1,
                                                uint8_t *dst2, void *buffer);
/* k + 4 LLRs per stream -> k packed hard bits. perm_idxs may be NULL. */
armral_status armral_turbo_decode_block(const int8_t *sys, const int8_t *par,
                                        const int8_t *itl, uint32_t k,
                                        uint8_t *dst, uint32_t max_iter,
                                        uint16_t *perm_idxs);
armral_status armral_turbo_decode_block_noalloc(
    const int8_t *sys, const int8_t *par, const int8_t *itl, uint32_t k,
    uint8_t *dst, uint32_t max_iter, uint16_t *perm_idxs, void *buffer);
uint32_t armral_turbo_decode_block_noalloc_buffer_size(uint32_t k);
/* num_blocks consecutive blocks (inputs k + 4 apart, outputs k / 8 bytes). */
armral_status armral_turbo_decode_batch(uint32_t num_blocks, const int8_t *sys,
                                        const int8_t *par, const int8_t *itl,
                                        uint32_t k, uint8_t *dst,
                                        uint32_t max_iter, uint16_t *perm_idxs);
armral_status
armral_turbo_decode_batch_noalloc(uint32_t num_blocks, const int8_t *sys,
                                  const int8_t *par, const int8_t *itl,
                                  uint32_t k, uint8_t *dst, uint32_t max_iter,
                                  uint16_t *perm_idxs, void *buffer);
uint32_t armral_turbo_decode_batch_noalloc_buffer_size(uint32_t k);
/* d = k + 4 bits per stream -> e bits. */
armral_status armral_turbo_rate_matching(uint32_t d, uint32_t e, uint32_t rv,
                                         const uint8_t *src0,
                                         const uint8_t *src1,
                                         const uint8_t *src2, uint8_t *dst);
armral_status armral_turbo_rate_matching_noalloc(
    uint32_t d, uint32_t e, uint32_t rv, const uint8_t *src0,
    const uint8_t *src1, const uint8_t *src2, uint8_t *dst, void *buffer);
uint32_t armral_turbo_rate_matching_noalloc_buffer_size(uint32_t d, uint32_t e,
                                                        uint32_t rv);
/* e LLRs, soft-combined (saturating) into the three d-LLR streams. */
armral_status armral_turbo_rate_recovery(uint32_t d, uint32_t e, uint32_t rv,
                                         const int8_t *src, int8_t *dst0,
                                         int8_t *dst1, int8_t *dst2);
armral_status armral_turbo_rate_recovery_noalloc(uint32_t d, uint32_t e,
                                                 uint32_t rv, const int8_t *src,
                                                 int8_t *dst0, int8_t *dst1,
                                                 int8_t *dst2, void *buffer);
uint32_t armral_turbo_rate_recovery_noalloc_buffer_size(uint32_t d, uint32_t e,
                                                        uint32_t rv);

/* ---- LTE tail-biting convolutional code (TS 36.212 5.1.3.1) -------------- */
/* k packed bits -> three streams of k packed bits. */
armral_status armral_tail_biting_convolutional_encode_block(const uint8_t *src,
                                                            uint32_t k,
                                                            uint8_t *dst0,
                                                            uint8_t *dst1,
                                                            uint8_t *dst2);
/* Three streams of k LLRs -> k packed bits. */
armral_status armral_tail_biting_convolutional_decode_block(
    const int8_t *src0, const int8_t *src1, const int8_t *src2, uint32_t k,
    uint32_t iter_max, uint8_t *dst);
armral_status armral_tail_biting_convolutional_decode_block_noalloc(
    const int8_t *src0, const int8_t *src1, const int8_t *src2, uint32_t k,
    uint32_t iter_max, uint8_t *dst, void *buffer);
uint32_t armral_tail_biting_convolutional_decode_block_noalloc_buffer_size(
    uint32_t k, uint32_t iter_max);

/* ---- Singular value decomposition --------------------------------------- */
/* A (m x n, m >= n, column-major, overwritten) = U diag(s) V^H; with vect,
 * U (m x n) and V^H (n x n) are returned as well. */
armral_status armral_svd_cf32(bool vect, uint32_t m, uint32_t n,
                              armral_cmplx_f32_t *a, float32_t *s,
                              armral_cmplx_f32_t *u, armral_cmplx_f32_t *vt);
armral_status armral_svd_cf32_noalloc(bool vect, uint32_t m, uint32_t n,
                                      armral_cmplx_f32_t *a, float32_t *s,
                                      armral_cmplx_f32_t *u,
                                      armral_cmplx_f32_t *vt, void *buffer);
uint32_t armral_svd_cf32_noalloc_buffer_size(bool vect, uint32_t m, uint32_t n);

/* ---- Scrambling (TS 38.211) ---------------------------------------------- */
/* dst = src XOR seq over num_bits packed bits. */
armral_status armral_scramble_code_block(const uint8_t *src, const uint8_t *seq,
                                         uint32_t num_bits, uint8_t *dst);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif /* ARMRAL_COMPAT_ARMRAL_H */
