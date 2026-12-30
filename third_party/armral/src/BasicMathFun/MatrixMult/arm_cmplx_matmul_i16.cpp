/*
    Arm RAN Acceleration Library
    SPDX-FileCopyrightText: <text>Copyright 2020-2026 Arm Limited and/or its
    affiliates <open-source-office@arm.com></text>
    SPDX-License-Identifier: BSD-3-Clause
*/
#include "armral.h"
#include "cmplx_matmul_i16.hpp"

armral_status
armral_cmplx_matmul_i16(const uint16_t m, const uint16_t n, const uint16_t k,
                        const armral_cmplx_int16_t *__restrict p_src_a,
                        const armral_cmplx_int16_t *__restrict p_src_b,
                        armral_cmplx_int16_t *p_dst) {
  heap_allocator allocator{};
  return cmplx_matmul_i16(m, n, k, p_src_a, p_src_b, p_dst, allocator);
}

armral_status
armral_cmplx_matmul_i16_noalloc(const uint16_t m, const uint16_t n,
                                const uint16_t k,
                                const armral_cmplx_int16_t *__restrict p_src_a,
                                const armral_cmplx_int16_t *__restrict p_src_b,
                                armral_cmplx_int16_t *p_dst, void *buffer) {
  buffer_bump_allocator allocator{buffer};
  return cmplx_matmul_i16(m, n, k, p_src_a, p_src_b, p_dst, allocator);
}
