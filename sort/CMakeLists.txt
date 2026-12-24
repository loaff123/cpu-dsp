# dsp_sort: sorting, selection and searching primitives.
# Builds standalone (cmake -S sort -B build-sort) or as part of cpu-dsp
# (add_subdirectory(sort)). Target: cpudsp::sort (libdsp_sort).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(cpudsp_sort VERSION 0.1.0 LANGUAGES C)
  set(DSP_SORT_STANDALONE ON)
  include(GNUInstallDirs)
  set(CMAKE_C_STANDARD 11)
  set(CMAKE_C_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(CMAKE_C_FLAGS_RELEASE "-O3")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_compile_options(-mcpu=cortex-a55)
  endif()
  add_compile_options(-Wall -Wextra -Wno-unused-parameter)
  enable_testing()
else()
  set(DSP_SORT_STANDALONE OFF)
  include(GNUInstallDirs)
endif()
set(DSP_SORT_VERSION 0.1.0)

option(DSP_SORT_SCALAR "build only the portable scalar kernels (reference/testing)" OFF)

set(_src src/dispatch.c src/radix.c src/sort_api.c src/select_api.c src/search_api.c)
add_library(dsp_sort_core OBJECT ${_src})
target_include_directories(dsp_sort_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> PRIVATE src)

include(CheckCCompilerFlag)
# kern.c once per variant
add_library(dsp_sort_k0 OBJECT src/kern.c)
target_compile_definitions(dsp_sort_k0 PRIVATE KVAR=0)
set(_kobjs $<TARGET_OBJECTS:dsp_sort_core> $<TARGET_OBJECTS:dsp_sort_k0>)
set(_klibs dsp_sort_core dsp_sort_k0)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND NOT DSP_SORT_SCALAR)
  add_library(dsp_sort_k1 OBJECT src/kern.c)
  target_compile_definitions(dsp_sort_k1 PRIVATE KVAR=1)
  target_compile_options(dsp_sort_k1 PRIVATE -mtune=cortex-a55)
  check_c_compiler_flag("--param=aarch64-ldp-policy=never" DSP_SORT_HAVE_LDP_POLICY)   # GCC >= 14
  if(DSP_SORT_HAVE_LDP_POLICY)
    # Cortex-A55: LDP Q issues as 6 load cycles against 1 per LDR Q
    target_compile_options(dsp_sort_k1 PRIVATE --param=aarch64-ldp-policy=never)
    target_compile_options(dsp_sort_core PRIVATE --param=aarch64-ldp-policy=never)
  endif()
  add_library(dsp_sort_k2 OBJECT src/kern.c)
  target_compile_definitions(dsp_sort_k2 PRIVATE KVAR=2)
  # same ISA as the A55 build (a thread may migrate between core types)
  target_compile_options(dsp_sort_k2 PRIVATE -mtune=cortex-a78)
  list(APPEND _kobjs $<TARGET_OBJECTS:dsp_sort_k1> $<TARGET_OBJECTS:dsp_sort_k2>)
  list(APPEND _klibs dsp_sort_k1 dsp_sort_k2)
endif()
check_c_compiler_flag(-fno-stack-protector DSP_SORT_HAVE_NOSSP)
foreach(t ${_klibs})
  if(DSP_SORT_HAVE_NOSSP AND NOT t STREQUAL dsp_sort_core)
    # kernels: fixed-size local buffers with bounded indices; the canary
    # check costs ~10 instructions per call of a 16-key sort
    target_compile_options(${t} PRIVATE -fno-stack-protector)
  endif()
  target_include_directories(${t} PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> src)
  set_target_properties(${t} PROPERTIES C_VISIBILITY_PRESET hidden)
  if(DSP_SORT_SCALAR)
    target_compile_definitions(${t} PRIVATE DSP_SORT_NO_SIMD)
  endif()
  if(BUILD_SHARED_LIBS)
    set_target_properties(${t} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  endif()
endforeach()

# tests and benchmarks reach into internals
add_library(dsp_sort_internal STATIC ${_kobjs})
target_include_directories(dsp_sort_internal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE src)

add_library(dsp_sort ${_kobjs})
add_library(cpudsp::sort ALIAS dsp_sort)
target_include_directories(dsp_sort PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(dsp_sort PROPERTIES C_VISIBILITY_PRESET hidden EXPORT_NAME sort
                      VERSION ${DSP_SORT_VERSION} SOVERSION 0)
option(DSP_SORT_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND DSP_SORT_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_all ${CMAKE_CURRENT_BINARY_DIR}/dsp_sort_all.o)
  add_custom_command(TARGET dsp_sort POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_all}
            -Wl,--whole-archive $<TARGET_FILE:dsp_sort> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:dsp_sort>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:dsp_sort> ${_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:dsp_sort>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS dsp_sort EXPORT cpudsp_sortTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dsp/sort.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dsp)
install(EXPORT cpudsp_sortTargets NAMESPACE cpudsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_sort)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_sortConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/cpudsp_sortTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cpudsp_sortConfigVersion.cmake
                                 VERSION ${DSP_SORT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_sortConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_sortConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_sort)
configure_file(cmake/dsp_sort.pc.in ${CMAKE_CURRENT_BINARY_DIR}/dsp_sort.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dsp_sort.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

add_executable(test_sort test/test_sort.c)
target_link_libraries(test_sort dsp_sort_internal)
target_include_directories(test_sort PRIVATE src)
add_test(NAME test_sort COMMAND test_sort)
add_executable(test_sort_api test/test_sort.c)
target_compile_definitions(test_sort_api PRIVATE PUBLIC_ONLY)
target_link_libraries(test_sort_api dsp_sort)
add_test(NAME test_sort_api COMMAND test_sort_api quick)

add_executable(bench_sort bench/bench_sort.c)
target_link_libraries(bench_sort dsp_sort_internal)
target_include_directories(bench_sort PRIVATE src)
