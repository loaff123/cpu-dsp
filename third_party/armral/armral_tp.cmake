# SPDX-License-Identifier: Apache-2.0
# Kernels copied from the Arm RAN Acceleration Library 26.10 (BSD-3-Clause,
# see LICENSE), built as internal objects of a cpu-dsp library on AArch64.
#
#   cpudsp_armral_objects(<object library> <file relative to this dir> ...)
#
# creates the OBJECT library when the target is AArch64 and a C++ compiler is
# available, and sets <object library>_ENABLED in the caller. The copies are
# compiled as ArmRAL builds them (C++20, -O3 -DNDEBUG), without exceptions or
# RTTI, hidden, and with cpudsp/rename.h force-included so that every
# armral_* function is named cpudsp_armral_*. Callers declare what they use in
# cpudsp/armral_tp.h and keep their own C path for every other target.
include_guard(GLOBAL)
set(CPUDSP_ARMRAL_TP_DIR ${CMAKE_CURRENT_LIST_DIR})
option(CPUDSP_ARMRAL_TP "AArch64: use the ArmRAL-derived kernels in third_party/armral" ON)

function(cpudsp_armral_objects name)
  set(${name}_ENABLED OFF PARENT_SCOPE)
  if(NOT CPUDSP_ARMRAL_TP OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    return()
  endif()
  if(NOT CMAKE_CXX_COMPILER)
    include(CheckLanguage)
    check_language(CXX)
    if(NOT CMAKE_CXX_COMPILER)
      message(STATUS "${name}: no C++ compiler, ArmRAL-derived kernels not built")
      return()
    endif()
  endif()
  enable_language(CXX)
  if(TARGET ${name})
    set(${name}_ENABLED ON PARENT_SCOPE)
    return()
  endif()
  set(_d ${CPUDSP_ARMRAL_TP_DIR})
  set(_src "")
  foreach(f ${ARGN})
    list(APPEND _src ${_d}/${f})
  endforeach()
  add_library(${name} OBJECT ${_src})
  target_include_directories(${name} PRIVATE ${_d}/include ${_d}/src ${_d}/utils)
  target_compile_options(${name} PRIVATE -O3 -include ${_d}/cpudsp/rename.h
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++20 -fno-exceptions -fno-rtti -fno-threadsafe-statics>
    $<$<C_COMPILER_ID:GNU>:-frename-registers> -w)
  target_compile_definitions(${name} PRIVATE NDEBUG)
  set_target_properties(${name} PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden
                        VISIBILITY_INLINES_HIDDEN ON)
  if(BUILD_SHARED_LIBS)
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  endif()
  # TBCC encoder: PMULL (callers check HWCAP_PMULL before using it).
  set(_cpu cortex-a55)
  if(CPUFEC_ARM_CPU)
    set(_cpu ${CPUFEC_ARM_CPU})
  endif()
  set_source_files_properties(${_d}/src/UpperPHY/ConvolutionalEncoder/arm_convolutional_encoder.cpp
    PROPERTIES COMPILE_OPTIONS "-mcpu=${_cpu}+crypto")
  set(${name}_ENABLED ON PARENT_SCOPE)
endfunction()
