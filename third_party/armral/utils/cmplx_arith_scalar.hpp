/*
    Arm RAN Acceleration Library
    SPDX-FileCopyrightText: <text>Copyright 2025-2026 Arm Limited and/or its
    affiliates <open-source-office@arm.com></text>
    SPDX-License-Identifier: BSD-3-Clause
*/
#pragma once

#include "armral.h"
#include "armral_concepts.hpp"

#include <cmath>
#include <type_traits>

template<typename T>
struct real_type;

template<>
struct real_type<armral_cmplx_f32_t> {
  using type = float;
};

template<>
struct real_type<armral_cmplx_f16_t> {
  using type = armral_half;
};

template<>
struct real_type<armral_cmplx_int16_t> {
  using type = int16_t;
};

template<typename T>
using real_t = typename real_type<T>::type;

// scalar operators
// to avoid touching the usual operators, we template such that at least one
// type is an armral_cmplx.

// +
// cmplx, cmplx
template<armral::Complex cmplx_t>
static inline cmplx_t operator+(const cmplx_t &a, const cmplx_t &b) {
  return cmplx_t{a.re + b.re, a.im + b.im};
}

// cmplx, real
template<armral::Complex cmplx_t, armral::Arithmetic real_t>
static inline cmplx_t operator+(const cmplx_t &a, real_t b) {
  return cmplx_t{a.re + b, a.im};
}

template<armral::Complex cmplx_t, armral::Arithmetic real_t>
static inline cmplx_t operator+(real_t b, const cmplx_t &a) {
  return a + b;
}

// +=
template<armral::Complex cmplx_t, typename T>
static inline void operator+=(cmplx_t &a, const T &b) {
  a = a + b;
}

// *
// cmplx, cmplx
template<armral::Complex cmplx_t>
static inline cmplx_t operator*(const cmplx_t &a, const cmplx_t &b) {
  return cmplx_t{a.re * b.re - a.im * b.im, a.im * b.re + a.re * b.im};
}

// cmplx, real
template<armral::Complex cmplx_t, armral::Arithmetic real_t>
static inline cmplx_t operator*(const cmplx_t &a, real_t b) {
  return cmplx_t{b * a.re, b * a.im};
}

template<armral::Complex cmplx_t, armral::Arithmetic real_t>
static inline cmplx_t operator*(real_t b, const cmplx_t &a) {
  return a * b;
}

// *=
template<armral::Complex cmplx_t, typename T>
static inline void operator*=(cmplx_t &a, const T &b) {
  a = a * b;
}

// -
// cmplx, cmplx
template<armral::Complex cmplx_t>
static inline cmplx_t operator-(const cmplx_t &a, const cmplx_t &b) {
  return cmplx_t{a.re - b.re, a.im - b.im};
}

// cmplx, real
template<armral::Complex cmplx_t, armral::Arithmetic real_t>
static inline cmplx_t operator-(const cmplx_t &a, real_t b) {
  return cmplx_t{a.re - b, a.im};
}

template<armral::Complex cmplx_t, armral::Arithmetic real_t>
static inline cmplx_t operator-(real_t b, const cmplx_t &a) {
  return cmplx_t{b - a.re, -a.im};
}

// /
// cmplx, real
template<armral::Complex cmplx_t, armral::Arithmetic real_t>
static inline cmplx_t operator/(const cmplx_t &a, real_t b) {
  return cmplx_t{a.re / b, a.im / b};
}

// Returns the modulus^2, ∣c∣^2 = c.re^2 + c.im^2
template<armral::Complex cmplx_t>
inline real_t<cmplx_t> norm_squared(cmplx_t c) {
  return c.re * c.re + c.im * c.im;
}

// Returns the modulus, ∣c∣ = sqrt(c.re^2 + c.im^2)
inline float32_t norm(armral_cmplx_f32_t c) {
  return std::sqrt(norm_squared(c));
}

inline armral_half norm(armral_cmplx_f16_t c) {
  return static_cast<armral_half>(sqrtf(norm_squared(c)));
}
