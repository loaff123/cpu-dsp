# ArmRAL-compatible API layer of cpu-dsp: libarmral_compat.
#
# Built from the cpu-dsp root (add_subdirectory(compat/armral)) or
# standalone (cmake -S compat/armral -B build), in which case the root is
# pulled in for the cpu-fec objects. Target: cpudsp::armral_compat.
cmake_minimum_required(VERSION 3.16)

if(NOT TARGET nr5g_core)
  # Standalone: add the cpu-dsp root without re-entering this directory.
  project(armral_compat C)
  set(CPUDSP_ARMRAL_COMPAT OFF)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. cpudsp EXCLUDE_FROM_ALL)
  set(ARMRAL_COMPAT_TOP ON)
  enable_testing()
endif()

option(ARMRAL_COMPAT_INSTALL_AS_LIBARMRAL
       "install as libarmral + <prefix>/include/armral.h (drop-in replacement)" OFF)
set(ARMRAL_COMPAT_REF_LIB "" CACHE FILEPATH
    "AArch64: path to a real libarmral.a; builds the side-by-side compatibility tests")
set(ARMRAL_COMPAT_REF_CXX_LINK "" CACHE STRING
    "extra link items the reference library needs (default: stdc++ and m)")

set(_ac ${CMAKE_CURRENT_SOURCE_DIR})
set(ARMRAL_COMPAT_SOURCES
  src/common.c src/crc.c src/ldpc.c src/polar.c src/turbo.c src/tbcc.c src/vec.c src/matmul.c src/matinv.c src/solve.c src/svd.c src/lowphy.c src/fir.c src/compress.c src/fft.c)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  enable_language(ASM)
  list(APPEND ARMRAL_COMPAT_SOURCES src/matinv_a55.S)   # tools/gen_matinv_a55.py
endif()

# Sibling cpu-dsp libraries back the FFT, FIR and fronthaul wrappers when
# present (fft/, filter/); otherwise the compat layer's own code is used.
set(_ac_objs $<TARGET_OBJECTS:nr5g_core>)
set(_ac_defs "")
set(_ac_incs "")
if(TARGET dsp_fft_core)
  list(APPEND _ac_objs $<TARGET_OBJECTS:dsp_fft_core>)
  list(APPEND _ac_defs ARMRAL_COMPAT_HAVE_DSP_FFT)
  list(APPEND _ac_incs ${_ac}/../../fft/include)
endif()
if(TARGET dsp_ofdm_core)
  list(APPEND _ac_objs $<TARGET_OBJECTS:dsp_ofdm_core>)
  list(APPEND _ac_defs ARMRAL_COMPAT_HAVE_DSP_OFDM)
  list(APPEND _ac_incs ${_ac}/../../ofdm/include)
endif()
if(TARGET dsp_filter_core)
  list(APPEND _ac_objs $<TARGET_OBJECTS:dsp_filter_core>)
  list(APPEND _ac_defs ARMRAL_COMPAT_HAVE_DSP_FILTER)
  list(APPEND _ac_incs ${_ac}/../../filter/include)
endif()

# AArch64: kernels copied from ArmRAL 26.10 (third_party/armral), used per
# core class where they are faster (see the AC_TP_* conditions in src/).
include(${_ac}/../../third_party/armral/armral_tp.cmake)
cpudsp_armral_objects(armral_tp_compat
  src/UpperPHY/Polar/arm_polar_encoder.c
  src/UpperPHY/Polar/arm_polar_decoder.cpp
  src/UpperPHY/Polar/arm_polar_rate_recovery.cpp
  src/UpperPHY/ConvolutionalEncoder/arm_convolutional_encoder.cpp
  src/UpperPHY/Modulation/arm_modulation.c
  src/UpperPHY/Demodulation/arm_demodulation.c
  src/BasicMathFun/VectorMult/arm_cmplx_vecmul_i16.cpp
  src/BasicMathFun/VectorMult/arm_cmplx_vecmul_f32.c
  src/BasicMathFun/VectorDotProd/arm_cmplx_vecdot_i16_32bit.c
  src/BasicMathFun/VectorDotProd/arm_cmplx_vecdot_f32.c
  src/BasicMathFun/MatrixMult/arm_cmplx_matmul_f32.cpp
  src/BasicMathFun/MatrixMult/arm_cmplx_matmul_i16.cpp
  src/BasicMathFun/MatrixMult/arm_cmplx_matmul_aah_f32.cpp
  src/BasicMathFun/MatrixMult/arm_cmplx_matmul_ahb_f32.cpp
  src/BasicMathFun/MatrixMult/arm_cmplx_mat_vec_mult_i16.c
  src/BasicMathFun/MatrixMult/arm_solve_f32.c
  src/BasicMathFun/MatrixMult/arm_solve_1sc.c
  src/BasicMathFun/MatrixMult/arm_solve_4sc.c
  src/BasicMathFun/MatrixMult/arm_solve_6sc.c
  src/BasicMathFun/MatrixInv/arm_cmplx_hermitian_mat_inversion_f32.cpp
  src/BasicMathFun/MatrixPseudoInv/arm_cmplx_pseudo_inverse_direct_f32.cpp
  src/LowerPHY/FIR/arm_fir_filter_cs16.c
  src/DuRuInterface/ORanBlockFloat/arm_block_float_compression.cpp
  src/DuRuInterface/ORanBlockScaling/arm_block_scaling_compression.cpp)
if(armral_tp_compat_ENABLED)
  list(APPEND _ac_objs $<TARGET_OBJECTS:armral_tp_compat>)
  list(APPEND _ac_defs CPUDSP_ARMRAL_TP)
  list(APPEND _ac_incs ${_ac}/../../third_party/armral/cpudsp)
endif()

add_library(armral_compat_obj OBJECT ${ARMRAL_COMPAT_SOURCES})
target_compile_definitions(armral_compat_obj PRIVATE ${_ac_defs})
target_include_directories(armral_compat_obj PRIVATE ${_ac_incs})
target_include_directories(armral_compat_obj
  PUBLIC $<BUILD_INTERFACE:${_ac}/include>
  PRIVATE ${_ac}/src ${_ac}/../../fec/include ${_ac}/../../fec/src)
set_target_properties(armral_compat_obj PROPERTIES C_VISIBILITY_PRESET hidden C_STANDARD 11)
target_compile_options(armral_compat_obj PRIVATE -Wall -Wextra -Wno-unused-parameter)
if(BUILD_SHARED_LIBS)
  set_target_properties(armral_compat_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Internal static library for this directory's tests (all symbols visible).
add_library(armral_compat_internal STATIC $<TARGET_OBJECTS:armral_compat_obj> ${_ac_objs})
target_include_directories(armral_compat_internal PUBLIC ${_ac}/include PRIVATE ${_ac}/src)
find_package(Threads REQUIRED)
target_link_libraries(armral_compat_internal PUBLIC m Threads::Threads)

# The library: cpu-fec objects included, only armral_* exported.
add_library(armral_compat $<TARGET_OBJECTS:armral_compat_obj> ${_ac_objs})
add_library(cpudsp::armral_compat ALIAS armral_compat)
target_link_libraries(armral_compat PRIVATE m Threads::Threads)
if(ARMRAL_COMPAT_INSTALL_AS_LIBARMRAL)
  set(_ac_incdir ${CMAKE_INSTALL_INCLUDEDIR})
  set_target_properties(armral_compat PROPERTIES OUTPUT_NAME armral)
else()
  set(_ac_incdir ${CMAKE_INSTALL_INCLUDEDIR}/armral_compat)
endif()
target_include_directories(armral_compat PUBLIC $<BUILD_INTERFACE:${_ac}/include>
                                                $<INSTALL_INTERFACE:${_ac_incdir}>)
set_target_properties(armral_compat PROPERTIES C_VISIBILITY_PRESET hidden
                      VERSION 26.10.0 SOVERSION 26)
if(BUILD_SHARED_LIBS)
  # cpu-fec's nr5g_* / lte_* / dvb_* have default visibility: hide them too.
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/armral_compat.map "{ global: armral_*; local: *; };\n")
  target_link_options(armral_compat PRIVATE
                      -Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/armral_compat.map)
elseif(CMAKE_OBJCOPY AND NOT APPLE)
  # Static: one relocatable object with every symbol but armral_* local, so
  # the archive links next to libnr5g (or anything else) without clashes.
  set(_all ${CMAKE_CURRENT_BINARY_DIR}/armral_compat_all.o)
  add_custom_command(TARGET armral_compat POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_all}
            -Wl,--whole-archive $<TARGET_FILE:armral_compat> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --wildcard --keep-global-symbol=armral_* ${_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:armral_compat>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:armral_compat> ${_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:armral_compat>
    VERBATIM)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(TARGETS armral_compat EXPORT armral_compatTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/armral.h DESTINATION ${_ac_incdir})
install(EXPORT armral_compatTargets NAMESPACE cpudsp::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/armral_compat)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/armral_compatConfig.cmake
     "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\n"
     "include(\${CMAKE_CURRENT_LIST_DIR}/armral_compatTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/armral_compatConfigVersion.cmake
                                 VERSION 26.10.0 COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/armral_compatConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/armral_compatConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/armral_compat)

# ---- tests ----
include(test/tests.cmake)
