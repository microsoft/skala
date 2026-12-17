# skalaxc-gauxc.cmake
#
# Brings in an UNMODIFIED GauXC master source tree as a build-tree dependency so
# SkalaXC can reuse GauXC's internal components (LocalWorkDriver, LoadBalancer,
# MolecularWeights, collocation, HDF5 I/O, ...).
#
# GauXC is fetched at the exact commit the ML port was validated against
# (SKALAXC_GAUXC_GIT_TAG). To build against an existing checkout instead, set
# SKALAXC_GAUXC_SOURCE_DIR.
#
# GauXC's `gauxc` target publishes ${GauXC}/src on its PUBLIC BUILD_INTERFACE
# include path, so a source-tree (add_subdirectory) build is what grants SkalaXC
# access to GauXC's private headers. An installed GauXC would NOT expose them --
# that is intentional: SkalaXC only reuses internals, it never ships them.
#
# The GauXC source checkout is never modified.

# Optional path to an existing, unmodified GauXC master source tree. When empty
# (the default) the pinned revision below is fetched.
set(SKALAXC_GAUXC_SOURCE_DIR "" CACHE PATH
    "Use this GauXC source tree instead of fetching the pinned revision")

# The GauXC commit SkalaXC is validated against.
set(_skalaxc_validated_gauxc_revision "f8f11be83d8916772cdc822f8568ac5da7684b5f")
set(SKALAXC_GAUXC_GIT_TAG "${_skalaxc_validated_gauxc_revision}"
    CACHE STRING "GauXC commit to fetch")

# GauXC build options. Master has no ONEDFT/skala option -- SkalaXC provides the
# ML functional itself. Match GauXC's HDF5 support to the public SkalaXC option
# because the SkalaXC molecule and basis readers reuse GauXC's implementation.
set(GAUXC_ENABLE_TESTS  OFF                     CACHE BOOL "" FORCE)
set(GAUXC_ENABLE_C      OFF                     CACHE BOOL "" FORCE)
set(GAUXC_ENABLE_HDF5   ${SKALAXC_ENABLE_HDF5} CACHE BOOL "" FORCE)
set(GAUXC_ENABLE_OPENMP ${SKALAXC_ENABLE_OPENMP} CACHE BOOL "" FORCE)
set(GAUXC_ENABLE_MPI    ${SKALAXC_ENABLE_MPI}    CACHE BOOL "" FORCE)
set(GAUXC_ENABLE_CUDA   ${SKALAXC_ENABLE_CUDA}   CACHE BOOL "" FORCE)
set(GAUXC_ENABLE_MAGMA  OFF                      CACHE BOOL "" FORCE)

# GauXC and its dependencies are private, statically embedded build inputs.
# EXCLUDE_FROM_ALL does not stop their install() rules from running, so skip
# them while these directories are configured; otherwise `cmake --install`
# would place GauXC, ExchCXX, IntegratorXX and HighFive headers, archives and
# CMake packages in the SkalaXC prefix and could overwrite a user's own copies.
set(CMAKE_SKIP_INSTALL_RULES TRUE)

# They must also be static even when the user configures BUILD_SHARED_LIBS=ON:
# libskalaxc would otherwise record shared GauXC, ExchCXX and IntegratorXX
# libraries as NEEDED even though they are never installed.
if(DEFINED BUILD_SHARED_LIBS)
  set(_skalaxc_build_shared_libs "${BUILD_SHARED_LIBS}")
  set(_skalaxc_build_shared_libs_defined TRUE)
endif()
set(BUILD_SHARED_LIBS OFF)

# GauXC puts __FILE__ into its exception messages, which SkalaXC re-throws.
# Make those paths relative too, instead of naming the build machine's
# directories. The options are added as directory compile options so they only
# reach the directories configured below, and are removed again afterwards.
if(SKALAXC_HAS_MACRO_PREFIX_MAP)
  if(FETCHCONTENT_BASE_DIR)
    _skalaxc_add_prefix_map("${FETCHCONTENT_BASE_DIR}" "_deps")
  else()
    _skalaxc_add_prefix_map("${CMAKE_BINARY_DIR}/_deps" "_deps")
  endif()
  if(SKALAXC_GAUXC_SOURCE_DIR)
    _skalaxc_add_prefix_map("${SKALAXC_GAUXC_SOURCE_DIR}" "GauXC")
  elseif(FETCHCONTENT_SOURCE_DIR_GAUXC)
    _skalaxc_add_prefix_map("${FETCHCONTENT_SOURCE_DIR_GAUXC}" "GauXC")
  endif()
endif()
get_directory_property(_skalaxc_saved_compile_options COMPILE_OPTIONS)
foreach(_skalaxc_map IN LISTS SKALAXC_PATH_PREFIX_MAPS)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fmacro-prefix-map=${_skalaxc_map}>")
endforeach()
unset(_skalaxc_map)

# Pre-existing targets bypass find_package controls and can supply host DSOs.
foreach(_dep IN ITEMS gauxc exchcxx ExchCXX::ExchCXX integratorxx
                      IntegratorXX::IntegratorXX gau2grid::gg)
  if(TARGET ${_dep})
    message(FATAL_ERROR
      "SkalaXC requires its own private ${_dep} build. Build SkalaXC separately "
      "and use find_package(SkalaXC) in the host project.")
  endif()
endforeach()
set(CMAKE_DISABLE_FIND_PACKAGE_ExchCXX TRUE)
set(CMAKE_DISABLE_FIND_PACKAGE_IntegratorXX TRUE)
set(CMAKE_DISABLE_FIND_PACKAGE_gau2grid TRUE)
set(ExchCXX_FOUND FALSE)
set(IntegratorXX_FOUND FALSE)
set(gau2grid_FOUND FALSE)
# GauXC compiles the pregenerated Gau2Grid C sources into its archive. SkalaXC
# uses only ExchCXX's builtin backend, so do not link its optional LibXC backend.
set(GAUXC_FORCE_EXTERNAL_GAU2GRID OFF)
set(EXCHCXX_ENABLE_LIBXC OFF)

include(FetchContent)

# GauXC pins an older IntegratorXX revision. FetchContent uses the first
# declaration of a dependency, so declaring it here overrides that pin without
# modifying the GauXC source tree.
set(SKALAXC_INTEGRATORXX_GIT_TAG "2620fbf3ec6c1556e28f90113e82017c63e6eafb"
    CACHE STRING "IntegratorXX commit to fetch instead of GauXC's pin")
message(STATUS "SkalaXC: using IntegratorXX at ${SKALAXC_INTEGRATORXX_GIT_TAG}")
FetchContent_Declare(
  integratorxx
  GIT_REPOSITORY https://github.com/wavefunction91/IntegratorXX.git
  GIT_TAG        ${SKALAXC_INTEGRATORXX_GIT_TAG}
)

# GauXC currently declares HighFive with an older revision that can be slow or
# unreliable to fetch on some networks. Bootstrap a shallow clone here and
# force GauXC's FetchContent to reuse this local source tree, without modifying
# the vendored GauXC source files.
if(SKALAXC_ENABLE_HDF5 AND
  NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHFIVE)
  # Force these cache entries so existing build trees recover from stale values
  # left by previous configure attempts.
  set(HIGHFIVE_USE_BOOST OFF CACHE BOOL "" FORCE)
  set(HIGHFIVE_UNIT_TESTS OFF CACHE STRING "" FORCE)
  set(HIGHFIVE_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(HIGHFIVE_BUILD_DOCS OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(
    skalaxc_highfive_bootstrap
    GIT_REPOSITORY https://github.com/highfive-devs/HighFive.git
    GIT_TAG        v2.9.0
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
    # Populate only; GauXC adds HighFive from this source tree below.
    SOURCE_SUBDIR  _skalaxc_source_only
  )
  FetchContent_MakeAvailable(skalaxc_highfive_bootstrap)
  set(FETCHCONTENT_SOURCE_DIR_HIGHFIVE
      "${skalaxc_highfive_bootstrap_SOURCE_DIR}"
      CACHE PATH
      "Local HighFive source directory used by GauXC FetchContent"
      FORCE)
endif()

# GauXC transitively uses deprecated CMake APIs and fetches an older HighFive
# release whose minimum CMake version triggers a deprecation warning on CMake
# 4.x. Suppress developer and deprecation warnings only while configuring this
# external dependency tree.
if(DEFINED CACHE{CMAKE_WARN_DEPRECATED})
  set(_skalaxc_cmake_warn_deprecated_defined TRUE)
  get_property(_skalaxc_cmake_warn_deprecated
    CACHE CMAKE_WARN_DEPRECATED PROPERTY VALUE)
else()
  set(_skalaxc_cmake_warn_deprecated_defined FALSE)
endif()
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL
    "Suppress deprecation warnings while configuring GauXC dependencies" FORCE)

if(DEFINED CACHE{CMAKE_SUPPRESS_DEVELOPER_WARNINGS})
  set(_skalaxc_cmake_suppress_developer_warnings_defined TRUE)
  get_property(_skalaxc_cmake_suppress_developer_warnings
    CACHE CMAKE_SUPPRESS_DEVELOPER_WARNINGS PROPERTY VALUE)
else()
  set(_skalaxc_cmake_suppress_developer_warnings_defined FALSE)
endif()
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL
    "Suppress developer warnings while configuring GauXC dependencies" FORCE)

# CMake 4 no longer accepts HighFive 2.9's CMake 3.1 policy baseline.
if(DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(_skalaxc_policy_version_minimum_defined TRUE)
  set(_skalaxc_policy_version_minimum "${CMAKE_POLICY_VERSION_MINIMUM}")
else()
  set(_skalaxc_policy_version_minimum_defined FALSE)
endif()
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM OR
   CMAKE_POLICY_VERSION_MINIMUM VERSION_LESS 3.5)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

if(SKALAXC_GAUXC_SOURCE_DIR)
  if(NOT EXISTS "${SKALAXC_GAUXC_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
      "SKALAXC_GAUXC_SOURCE_DIR=${SKALAXC_GAUXC_SOURCE_DIR} is not a GauXC "
      "source tree (no CMakeLists.txt). Unset it to fetch ${SKALAXC_GAUXC_GIT_TAG}.")
  endif()
  message(STATUS "SkalaXC: using GauXC source tree at ${SKALAXC_GAUXC_SOURCE_DIR}")
  set(_skalaxc_gauxc_source_dir "${SKALAXC_GAUXC_SOURCE_DIR}")
  set(_skalaxc_gauxc_binary_dir "${CMAKE_BINARY_DIR}/gauxc-master")
  add_subdirectory(
    ${SKALAXC_GAUXC_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}/gauxc-master
    EXCLUDE_FROM_ALL
  )
else()
  message(STATUS "SkalaXC: fetching GauXC at ${SKALAXC_GAUXC_GIT_TAG}")
  set(FETCHCONTENT_UPDATES_DISCONNECTED ON CACHE BOOL "Disable FC Updates")
  FetchContent_Declare(
    gauxc
    GIT_REPOSITORY https://github.com/wavefunction91/GauXC.git
    GIT_TAG        ${SKALAXC_GAUXC_GIT_TAG}
  )
  FetchContent_MakeAvailable(gauxc)
  set(_skalaxc_gauxc_source_dir "${gauxc_SOURCE_DIR}")
  set(_skalaxc_gauxc_binary_dir "${gauxc_BINARY_DIR}")
endif()

# Keep the requested source path distinct from the acquired checkout.
set(SKALAXC_GAUXC_RESOLVED_SOURCE_DIR "${_skalaxc_gauxc_source_dir}")
#
# Use the same patched shell and cutoff search in every translation unit.
function(_skalaxc_patch_shell_headers)
  find_package(Git REQUIRED)
  set(patch "${CMAKE_CURRENT_LIST_DIR}/gauxc-shell-tolerance.patch")
  set(work "${CMAKE_CURRENT_BINARY_DIR}/gauxc-shell-patch")
  set(include "${work}/include")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch}")
  configure_file("${SKALAXC_GAUXC_RESOLVED_SOURCE_DIR}/include/gauxc/shell.hpp"
                 "${work}/gauxc/shell.hpp" COPYONLY)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
            "${GIT_EXECUTABLE}" apply --no-index --whitespace=fix "${patch}"
    WORKING_DIRECTORY "${work}"
    RESULT_VARIABLE status ERROR_VARIABLE error)
  if(NOT status EQUAL 0)
    message(FATAL_ERROR
      "Cannot apply SkalaXC's shell screening patch to ${SKALAXC_GAUXC_RESOLVED_SOURCE_DIR}. "
      "Use an unmodified GauXC checkout at ${_skalaxc_validated_gauxc_revision}, "
      "or unset SKALAXC_GAUXC_SOURCE_DIR and SKALAXC_GAUXC_GIT_TAG to fetch "
      "the validated revision.\n${error}")
  endif()
  configure_file("${CMAKE_CURRENT_LIST_DIR}/gauxc-shell-cutoff.hpp"
                 "${include}/gauxc/util/skalaxc_shell_cutoff.hpp" COPYONLY)
  file(COPY_FILE "${work}/gauxc/shell.hpp" "${include}/gauxc/shell.hpp" ONLY_IF_DIFFERENT)
  target_include_directories(gauxc BEFORE PUBLIC "$<BUILD_INTERFACE:${include}>")
endfunction()
# The archive builder applies the patch to its private copy before packaging.
if(NOT EXISTS "${PROJECT_SOURCE_DIR}/vendor/SkalaXC-source" OR
   NOT _skalaxc_gauxc_source_dir STREQUAL "${PROJECT_SOURCE_DIR}/vendor/gauxc")
  _skalaxc_patch_shell_headers()
endif()
unset(_skalaxc_gauxc_source_dir)

unset(CMAKE_SKIP_INSTALL_RULES)
set_directory_properties(PROPERTIES
  COMPILE_OPTIONS "${_skalaxc_saved_compile_options}")
unset(_skalaxc_saved_compile_options)
if(_skalaxc_build_shared_libs_defined)
  set(BUILD_SHARED_LIBS "${_skalaxc_build_shared_libs}")
else()
  unset(BUILD_SHARED_LIBS)
endif()
unset(_skalaxc_build_shared_libs)
unset(_skalaxc_build_shared_libs_defined)
# CMake does not generate an install script for a directory configured with
# CMAKE_SKIP_INSTALL_RULES, but this directory's parent still includes it, so
# provide an empty script to keep `cmake --install` working.
file(WRITE "${_skalaxc_gauxc_binary_dir}/cmake_install.cmake"
  "# Private SkalaXC dependency: nothing is installed.\n")
unset(_skalaxc_gauxc_binary_dir)

if(_skalaxc_policy_version_minimum_defined)
  set(CMAKE_POLICY_VERSION_MINIMUM "${_skalaxc_policy_version_minimum}")
else()
  unset(CMAKE_POLICY_VERSION_MINIMUM)
endif()
unset(_skalaxc_policy_version_minimum)
unset(_skalaxc_policy_version_minimum_defined)

if(_skalaxc_cmake_warn_deprecated_defined)
  set(CMAKE_WARN_DEPRECATED "${_skalaxc_cmake_warn_deprecated}"
      CACHE BOOL "Whether to issue warnings for deprecated functionality" FORCE)
else()
  set(CMAKE_WARN_DEPRECATED ON CACHE BOOL
      "Whether to issue warnings for deprecated functionality" FORCE)
  unset(CMAKE_WARN_DEPRECATED CACHE)
endif()
unset(_skalaxc_cmake_warn_deprecated)
unset(_skalaxc_cmake_warn_deprecated_defined)

if(_skalaxc_cmake_suppress_developer_warnings_defined)
  set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS
      "${_skalaxc_cmake_suppress_developer_warnings}" CACHE BOOL
      "Suppress CMake developer warnings" FORCE)
else()
  set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS OFF CACHE BOOL
      "Suppress CMake developer warnings" FORCE)
  unset(CMAKE_SUPPRESS_DEVELOPER_WARNINGS CACHE)
endif()
unset(_skalaxc_cmake_suppress_developer_warnings)
unset(_skalaxc_cmake_suppress_developer_warnings_defined)

foreach(_dep IN ITEMS gauxc exchcxx integratorxx)
  get_target_property(_type ${_dep} TYPE)
  get_target_property(_imported ${_dep} IMPORTED)
  if(_imported OR NOT _type STREQUAL "STATIC_LIBRARY")
    message(FATAL_ERROR "SkalaXC requires a private static build of ${_dep}")
  endif()
endforeach()
get_target_property(_links exchcxx LINK_LIBRARIES)
if(NOT GAUXC_HAS_GAU2GRID STREQUAL "Vendored" OR _links MATCHES "Libxc::xc")
  message(FATAL_ERROR "SkalaXC requires bundled Gau2Grid and the builtin ExchCXX backend")
endif()
unset(_links)
unset(_type)
unset(_imported)

# Keep warnings actionable by silencing the unmodified external GauXC target
# without affecting SkalaXC sources or consumers.
if(MSVC)
  set(_skalaxc_gauxc_host_disable_warnings /w)
else()
  set(_skalaxc_gauxc_host_disable_warnings -w)
endif()
target_compile_options(gauxc PRIVATE
  "$<$<COMPILE_LANGUAGE:C>:${_skalaxc_gauxc_host_disable_warnings}>"
  "$<$<COMPILE_LANGUAGE:CXX>:${_skalaxc_gauxc_host_disable_warnings}>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-w>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_skalaxc_gauxc_host_disable_warnings}>"
)
unset(_skalaxc_gauxc_host_disable_warnings)

# SkalaXC privately embeds GauXC and ExchCXX static CUDA archives in its shared
# library, so their host and device objects must be PIC.
set_target_properties(gauxc PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(TARGET exchcxx)
  set_target_properties(exchcxx PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Treat third-party dependency headers as system includes for downstream
# consumers to reduce warning noise from external templates.
function(_skalaxc_mark_interface_includes_system target_name)
  if(NOT TARGET ${target_name})
    return()
  endif()

  get_target_property(_skalaxc_iface_includes ${target_name} INTERFACE_INCLUDE_DIRECTORIES)
  if(_skalaxc_iface_includes)
    set_target_properties(${target_name} PROPERTIES
      INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_skalaxc_iface_includes}")
  endif()
endfunction()

_skalaxc_mark_interface_includes_system(integratorxx)
_skalaxc_mark_interface_includes_system(exchcxx)
_skalaxc_mark_interface_includes_system(gauxc)

# Sanity: master must NOT carry the skala/onedft surface API -- SkalaXC owns that.
if(GAUXC_HAS_ONEDFT)
  message(FATAL_ERROR
    "SkalaXC: GauXC source tree reports GAUXC_HAS_ONEDFT. SkalaXC must build "
    "against an unmodified GauXC master (no onedft/skala surface API).")
endif()
