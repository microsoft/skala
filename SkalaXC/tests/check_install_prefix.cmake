# Checks that an installed SkalaXC prefix contains only SkalaXC files and that
# the installed library has a clean RPATH/RUNPATH.
#
# Usage: cmake -DPREFIX=<install prefix> [-DREADELF_EXECUTABLE=<readelf>]
#              [-DEXPECT_FORTRAN=ON|OFF] [-DEXPECT_HDF5=ON|OFF]
#              -P check_install_prefix.cmake
#
# EXPECT_FORTRAN and EXPECT_HDF5 state what the build was asked for, so a
# configuration that silently resolved to something else is caught.

if(NOT PREFIX OR NOT IS_DIRECTORY "${PREFIX}")
  message(FATAL_ERROR "PREFIX must name an installed SkalaXC prefix")
endif()

# Private build inputs must not install headers or packages into the prefix.
file(GLOB include_entries RELATIVE "${PREFIX}/include" "${PREFIX}/include/*")
# skalaxc.mod is the module file of SkalaXC's own Fortran binding.
list(REMOVE_ITEM include_entries skalaxc skalaxc.mod SKALAXC.mod)
if(include_entries)
  message(FATAL_ERROR
    "Unexpected entries in ${PREFIX}/include: ${include_entries}")
endif()

file(GLOB_RECURSE headers RELATIVE "${PREFIX}/include" "${PREFIX}/include/skalaxc/*")
foreach(header IN LISTS headers)
  if(NOT header MATCHES "^skalaxc/(c/[^/]+[.]h|detail/integrator_core[.]hpp|skalaxc([.]hpp|[.]h|_export[.]h))$")
    message(FATAL_ERROR "Unexpected installed header: ${header}")
  endif()
  file(STRINGS "${PREFIX}/include/${header}" includes REGEX "^[ \t]*#[ \t]*include")
  string(TOLOWER "${includes}" includes)
  if(includes MATCHES "[<\"](gauxc|exchcxx|integratorxx|gau2grid|libxc|xc[_.]|highfive|eigen|nlohmann|torch)")
    message(FATAL_ERROR "${header} includes a private dependency: ${includes}")
  endif()
endforeach()

# Only libskalaxc (any version suffix) and its Fortran archive may be
# installed, whatever the library directory is called (lib, lib64, a multiarch
# lib/<triplet>, ...): any other library is a leaked dependency.
file(GLOB_RECURSE libraries_found
  "${PREFIX}/*.a" "${PREFIX}/*.so" "${PREFIX}/*.so.*" "${PREFIX}/*.dylib")
list(FILTER libraries_found EXCLUDE REGEX
  "/libskalaxc(_fortran\\.a|\\.so(\\.[0-9]+)*|(\\.[0-9]+)*\\.dylib)$")
if(libraries_found)
  message(FATAL_ERROR "Unexpected libraries installed: ${libraries_found}")
endif()

# Nor may there be tools, pkg-config files or foreign CMake packages.
file(GLOB tools "${PREFIX}/bin/*" "${PREFIX}/sbin/*")
file(GLOB_RECURSE pkgconfig_files "${PREFIX}/*.pc")
if(tools OR pkgconfig_files)
  message(FATAL_ERROR
    "Unexpected files installed: ${tools} ${pkgconfig_files}")
endif()

file(GLOB cmake_dirs "${PREFIX}/lib/cmake" "${PREFIX}/lib64/cmake"
  "${PREFIX}/lib/*/cmake")
foreach(cmake_dir IN LISTS cmake_dirs)
  file(GLOB cmake_entries RELATIVE "${cmake_dir}" "${cmake_dir}/*")
  list(REMOVE_ITEM cmake_entries SkalaXC)
  if(cmake_entries)
    message(FATAL_ERROR
      "Unexpected CMake packages in ${cmake_dir}: ${cmake_entries}")
  endif()
endforeach()

file(GLOB share_entries RELATIVE "${PREFIX}/share" "${PREFIX}/share/*")
list(REMOVE_ITEM share_entries skalaxc)
if(share_entries)
  message(FATAL_ERROR "Unexpected entries in ${PREFIX}/share: ${share_entries}")
endif()

set(notice_dir "${PREFIX}/share/skalaxc")
foreach(notice_file LICENSE.txt NOTICE.md)
  if(NOT EXISTS "${notice_dir}/${notice_file}")
    message(FATAL_ERROR "Missing installed license file: ${notice_dir}/${notice_file}")
  endif()
endforeach()
file(STRINGS "${notice_dir}/NOTICE.md" notice_lines REGEX "\\(SkalaXC/licenses/")
string(REGEX MATCHALL "SkalaXC/licenses/[^)]+" notice_links "${notice_lines}")
foreach(notice_link IN LISTS notice_links)
  if(NOT EXISTS "${notice_dir}/${notice_link}")
    message(FATAL_ERROR "Installed notice links to a missing path: ${notice_dir}/${notice_link}")
  endif()
endforeach()

if(DEFINED EXPECT_FORTRAN)
  file(GLOB_RECURSE fortran_archive "${PREFIX}/*/libskalaxc_fortran.a")
  file(GLOB_RECURSE fortran_targets "${PREFIX}/*/SkalaXCFortranTargets.cmake")
  file(GLOB_RECURSE fortran_modules "${PREFIX}/*.mod")
  if(EXPECT_FORTRAN AND
     (NOT fortran_archive OR NOT fortran_targets OR NOT fortran_modules))
    message(FATAL_ERROR
      "EXPECT_FORTRAN is ON but the install lacks the Fortran archive, "
      "module or CMake targets")
  elseif(NOT EXPECT_FORTRAN AND
         (fortran_archive OR fortran_targets OR fortran_modules))
    message(FATAL_ERROR
      "EXPECT_FORTRAN is OFF but Fortran files were installed: "
      "${fortran_archive} ${fortran_targets} ${fortran_modules}")
  endif()
endif()

if(DEFINED EXPECT_HDF5)
  file(READ "${PREFIX}/include/skalaxc/c/config.h" installed_config_header)
  file(GLOB_RECURSE installed_package_configs
    "${PREFIX}/*/SkalaXCConfig.cmake")
  list(LENGTH installed_package_configs package_config_count)
  if(NOT package_config_count EQUAL 1)
    message(FATAL_ERROR
      "Expected one installed SkalaXCConfig.cmake: ${installed_package_configs}")
  endif()
  file(READ "${installed_package_configs}" installed_package_config)
  string(REGEX MATCH "(^|\n)#[ \t]*define[ \t]+SKALAXC_HAS_HDF5([ \t]|\n|$)"
    header_has_hdf5 "${installed_config_header}")
  string(REGEX MATCH "set\\(SkalaXC_HDF5_ENABLED[ \t]+(1|ON|TRUE)\\)"
    package_has_hdf5 "${installed_package_config}")
  if(EXPECT_HDF5 AND (NOT header_has_hdf5 OR NOT package_has_hdf5))
    message(FATAL_ERROR "The installed package does not report HDF5 as ON")
  elseif(NOT EXPECT_HDF5 AND (header_has_hdf5 OR package_has_hdf5))
    message(FATAL_ERROR "The installed package does not report HDF5 as OFF")
  endif()
endif()

# RPATH hygiene: no empty entries (which mean the current directory) and no
# absolute entries that do not exist.
if(READELF_EXECUTABLE)
  file(GLOB_RECURSE libraries
    "${PREFIX}/lib/libskalaxc.so.*" "${PREFIX}/lib64/libskalaxc.so.*")
  if(NOT libraries)
    message(FATAL_ERROR "No installed libskalaxc.so found under ${PREFIX}")
  endif()
  list(GET libraries 0 library)
  set(LIBRARY_PATH "${library}")
  include("${CMAKE_CURRENT_LIST_DIR}/check_installed_abi.cmake")
  execute_process(
    COMMAND "${READELF_EXECUTABLE}" -d "${library}"
    RESULT_VARIABLE readelf_result
    OUTPUT_VARIABLE readelf_output)
  if(NOT readelf_result EQUAL 0)
    message(FATAL_ERROR "readelf failed for ${library}")
  endif()
  string(REGEX MATCHALL "\\((RPATH|RUNPATH)\\)[^\n]*\\[[^]\n]*\\]"
    path_lines "${readelf_output}")
  foreach(line IN LISTS path_lines)
    string(REGEX REPLACE "^[^[]*\\[(.*)\\]$" "\\1" path_value "${line}")
    if(path_value STREQUAL "")
      message(FATAL_ERROR "${library} has an empty RPATH/RUNPATH")
    endif()
    string(REPLACE ":" ";" path_entries "${path_value}")
    # A trailing or doubled ':' is an empty entry; list() drops those, so
    # test the raw string as well.
    if(path_value MATCHES "(^:|::|:$)")
      message(FATAL_ERROR "${library} has an empty RPATH/RUNPATH entry: ${path_value}")
    endif()
    foreach(entry IN LISTS path_entries)
      if(entry MATCHES "^(\\$ORIGIN|\\$\\{ORIGIN\\}|@loader_path)(/|$)")
        continue()
      endif()
      if(NOT IS_ABSOLUTE "${entry}" OR NOT IS_DIRECTORY "${entry}")
        message(FATAL_ERROR
          "${library} has a relative or nonexistent RPATH/RUNPATH entry '${entry}': ${path_value}")
      endif()
    endforeach()
  endforeach()
endif()

message(STATUS "Verified installed prefix contents and RPATH hygiene")
