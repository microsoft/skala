cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(SkalaXCInstalledConsumers LANGUAGES C CXX)

option(SKALAXC_TEST_FORTRAN "Build the installed Fortran consumer" ON)
option(SKALAXC_EXPECT_FORTRAN_UNAVAILABLE
  "Verify that the installed package does not provide Fortran" OFF)
if(SKALAXC_TEST_FORTRAN AND SKALAXC_EXPECT_FORTRAN_UNAVAILABLE)
  message(FATAL_ERROR
    "SKALAXC_TEST_FORTRAN and SKALAXC_EXPECT_FORTRAN_UNAVAILABLE are mutually exclusive")
endif()

if(SKALAXC_EXPECT_FORTRAN_UNAVAILABLE)
  find_package(SkalaXC REQUIRED CONFIG COMPONENTS C CXX)
  find_package(SkalaXC QUIET CONFIG COMPONENTS Fortran)
  if(SkalaXC_Fortran_FOUND OR TARGET SkalaXC::skalaxc_fortran)
    message(FATAL_ERROR
      "The core-only SkalaXC install unexpectedly provides Fortran")
  endif()
elseif(SKALAXC_TEST_FORTRAN)
  enable_language(Fortran)
  find_package(SkalaXC REQUIRED CONFIG COMPONENTS C CXX Fortran)
else()
  find_package(SkalaXC REQUIRED CONFIG COMPONENTS C CXX)
endif()

enable_testing()

get_target_property(include_dirs SkalaXC::skalaxc INTERFACE_INCLUDE_DIRECTORIES)
list(GET include_dirs 0 include_dir)
cmake_path(GET include_dir PARENT_PATH prefix)
get_property(imports DIRECTORY PROPERTY IMPORTED_TARGETS)
foreach(target IN LISTS imports)
  string(TOLOWER "${target}" name)
  if(name MATCHES "^(gauxc|integratorxx|exchcxx|libxc|gau2grid|skalaxc::core)(::|$)")
    message(FATAL_ERROR "SkalaXC imported a private target: ${target}")
  endif()
endforeach()

foreach(target IN ITEMS SkalaXC::skalaxc SkalaXC::skalaxc_fortran)
  if(NOT TARGET ${target})
    continue()
  endif()
  foreach(property IN ITEMS INCLUDE_DIRECTORIES SYSTEM_INCLUDE_DIRECTORIES
                            COMPILE_OPTIONS COMPILE_DEFINITIONS LINK_OPTIONS LINK_LIBRARIES)
    get_target_property(value ${target} INTERFACE_${property})
    string(REPLACE "${prefix}/" "" value "${value}")
    string(TOLOWER "${value}" value)
    if(value MATCHES "gauxc|exchcxx|integratorxx|gau2grid|libxc([.:/]|$)|libgg[.]|skalaxc_core")
      message(FATAL_ERROR "${target} leaks private INTERFACE_${property}: ${value}")
    endif()
  endforeach()
endforeach()

# Compile each installed header as the only include in its own translation unit.
file(GLOB_RECURSE headers RELATIVE "${include_dir}" "${include_dir}/skalaxc/*.h"
     "${include_dir}/skalaxc/*.hpp")
add_library(installed_headers OBJECT)
target_link_libraries(installed_headers PRIVATE SkalaXC::skalaxc)
foreach(header IN LISTS headers)
  if(header MATCHES "[.]hpp$")
    set(ext cpp)
  else()
    set(ext c)
  endif()
  set(source "${CMAKE_CURRENT_BINARY_DIR}/headers/${header}.${ext}")
  file(WRITE "${source}" "#include <${header}>\n")
  target_sources(installed_headers PRIVATE "${source}")
endforeach()

add_executable(installed_consumer_cpp consumer.cpp)
# Verify that installed public headers do not require std::format.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/no-format/format"
  "#error The public SkalaXC API must not depend on <format>\n")
target_include_directories(installed_consumer_cpp PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/no-format")
target_link_libraries(installed_consumer_cpp PRIVATE SkalaXC::skalaxc)
target_compile_features(installed_consumer_cpp PRIVATE cxx_std_20)
add_test(NAME installed_consumer_cpp COMMAND installed_consumer_cpp)
set_tests_properties(installed_consumer_cpp PROPERTIES
  ENVIRONMENT "SKALAXC_MODEL_PATH=${SkalaXC_MODEL_DIR}")

add_executable(installed_consumer_c consumer.c)
target_link_libraries(installed_consumer_c PRIVATE SkalaXC::skalaxc)
add_test(NAME installed_consumer_c COMMAND installed_consumer_c)
set_tests_properties(installed_consumer_c PROPERTIES
  ENVIRONMENT "SKALAXC_MODEL_PATH=${SkalaXC_MODEL_DIR}")

if(SKALAXC_TEST_FORTRAN)
  add_executable(installed_consumer_fortran consumer.F90)
  set_source_files_properties(consumer.F90 PROPERTIES Fortran_PREPROCESS ON)
  if(SkalaXC_MPI_ENABLED)
    target_compile_definitions(installed_consumer_fortran PRIVATE SKALAXC_HAS_MPI)
  endif()
  target_link_libraries(installed_consumer_fortran PRIVATE
    SkalaXC::skalaxc_fortran)
  add_test(NAME installed_consumer_fortran COMMAND installed_consumer_fortran)
  set_tests_properties(installed_consumer_fortran PROPERTIES
    ENVIRONMENT "SKALAXC_MODEL_PATH=${SkalaXC_MODEL_DIR}")
endif()
