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
