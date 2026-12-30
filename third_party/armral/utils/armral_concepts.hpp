/*
    Arm RAN Acceleration Library
    SPDX-FileCopyrightText: <text>Copyright 2025-2026 Arm Limited and/or its
    affiliates <open-source-office@arm.com></text>
    SPDX-License-Identifier: BSD-3-Clause
*/
#pragma once

#include "armral.h"

#include <type_traits>

namespace armral {
template<typename T>
concept Complex = std::is_same_v<T, armral_cmplx_int16_t> ||
                  std::is_same_v<T, armral_cmplx_f16_t> ||
                  std::is_same_v<T, armral_cmplx_f32_t>;

template<typename T>
concept Arithmetic = std::is_arithmetic_v<T> || std::is_same_v<T, armral_half>;

template<typename T>
concept FloatingPoint =
    std::is_floating_point_v<T> || std::is_same_v<T, armral_half>;

template<typename T>
concept Integral = std::is_integral_v<T>;
} // namespace armral
