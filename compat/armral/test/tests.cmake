# Tests of the ArmRAL-compatible layer (included from ../CMakeLists.txt).

# Side-by-side comparison against a real ArmRAL build (AArch64 only).
if(ARMRAL_COMPAT_REF_LIB)
  enable_language(CXX)
  set(_ref ${CMAKE_CURRENT_BINARY_DIR}/libarmral_ref.a)
  string(REGEX REPLACE "gcc$|cc$" "" _xpfx "${CMAKE_C_COMPILER}")
  get_filename_component(_xpfx_name "${_xpfx}" NAME)
  add_custom_command(OUTPUT ${_ref}
    COMMAND ${_ac}/tools/make_ref_lib.sh ${ARMRAL_COMPAT_REF_LIB} ${_ref} ${_xpfx_name}
    DEPENDS ${ARMRAL_COMPAT_REF_LIB} ${_ac}/tools/make_ref_lib.sh VERBATIM)
  add_custom_target(armral_ref_lib DEPENDS ${_ref})
  file(GLOB _refsrc ${_ac}/test/ref/*.c)
  add_executable(compat_ref ${_refsrc})
  add_dependencies(compat_ref armral_ref_lib)
  target_include_directories(compat_ref PRIVATE ${_ac}/test/ref)
  if(ARMRAL_COMPAT_REF_CXX_LINK)
    set(_cxx ${ARMRAL_COMPAT_REF_CXX_LINK})
  else()
    set(_cxx stdc++ m)
  endif()
  target_link_libraries(compat_ref armral_compat ${_ref} ${_cxx} Threads::Threads)
  set_target_properties(compat_ref PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME armral_compat_vs_ref COMMAND compat_ref)
endif()

# Golden vectors (bit-exact functions, any target): test/golden/golden.h
# was generated from real ArmRAL with the golden_gen target below.
add_executable(armral_compat_golden ${_ac}/test/golden/golden.c)
target_include_directories(armral_compat_golden PRIVATE ${_ac}/test/golden)
target_link_libraries(armral_compat_golden armral_compat)
add_test(NAME armral_compat_golden COMMAND armral_compat_golden)
if(ARMRAL_COMPAT_REF_LIB)
  add_executable(golden_gen ${_ac}/test/golden/golden.c)
  target_compile_definitions(golden_gen PRIVATE GOLDEN_GEN)
  target_include_directories(golden_gen PRIVATE ${_ac}/test/ref)
  add_dependencies(golden_gen armral_ref_lib)
  target_link_libraries(golden_gen armral_compat ${_ref} ${_cxx} Threads::Threads)
  set_target_properties(golden_gen PROPERTIES LINKER_LANGUAGE CXX)
endif()

# ArmRAL vs cpu-dsp benchmark (bench/compat_bench.c), also the input of
# tools/mca_trace.py for llvm-mca cycle estimates.
if(ARMRAL_COMPAT_REF_LIB)
  add_executable(compat_bench ${_ac}/bench/compat_bench.c)
  target_include_directories(compat_bench PRIVATE ${_ac}/test/ref)
  add_dependencies(compat_bench armral_ref_lib)
  target_link_libraries(compat_bench armral_compat ${_ref} ${_cxx} Threads::Threads m)
  set_target_properties(compat_bench PROPERTIES LINKER_LANGUAGE CXX)
endif()
