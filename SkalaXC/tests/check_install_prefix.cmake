# Checks that an installed SkalaXC prefix contains only SkalaXC files and that
# the installed library has a clean RPATH/RUNPATH.
#
# Usage: cmake -DPREFIX=<install prefix> [-DREADELF_EXECUTABLE=<readelf>]
#              -P check_install_prefix.cmake

if(NOT PREFIX OR NOT IS_DIRECTORY "${PREFIX}")
  message(FATAL_ERROR "PREFIX must name an installed SkalaXC prefix")
endif()

# GauXC, ExchCXX, IntegratorXX and HighFive are private, statically embedded
# build inputs; their headers and packages must not leak into the prefix.
file(GLOB include_entries RELATIVE "${PREFIX}/include" "${PREFIX}/include/*")
# skalaxc.mod is the module file of SkalaXC's own Fortran binding.
list(REMOVE_ITEM include_entries skalaxc skalaxc.mod)
if(include_entries)
  message(FATAL_ERROR
    "Unexpected entries in ${PREFIX}/include: ${include_entries}")
endif()

# libskalaxc_fortran.a is SkalaXC's own Fortran binding; any other archive is a
# leaked dependency.
file(GLOB static_archives "${PREFIX}/lib/*.a" "${PREFIX}/lib64/*.a")
list(FILTER static_archives EXCLUDE REGEX "/libskalaxc[^/]*\\.a$")
if(static_archives)
  message(FATAL_ERROR "Unexpected static archives installed: ${static_archives}")
endif()

foreach(dir IN ITEMS lib lib64)
  file(GLOB cmake_entries RELATIVE "${PREFIX}/${dir}/cmake"
    "${PREFIX}/${dir}/cmake/*")
  list(REMOVE_ITEM cmake_entries SkalaXC)
  if(cmake_entries)
    message(FATAL_ERROR
      "Unexpected CMake packages in ${PREFIX}/${dir}/cmake: ${cmake_entries}")
  endif()
endforeach()

file(GLOB share_entries RELATIVE "${PREFIX}/share" "${PREFIX}/share/*")
list(REMOVE_ITEM share_entries skalaxc)
if(share_entries)
  message(FATAL_ERROR "Unexpected entries in ${PREFIX}/share: ${share_entries}")
endif()

# RPATH hygiene: no empty entries (which mean the current directory) and no
# absolute entries that do not exist.
if(READELF_EXECUTABLE)
  file(GLOB libraries "${PREFIX}/lib/libskalaxc.so.*" "${PREFIX}/lib64/libskalaxc.so.*")
  if(NOT libraries)
    message(FATAL_ERROR "No installed libskalaxc.so found under ${PREFIX}")
  endif()
  list(GET libraries 0 library)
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
    string(REPLACE ":" ";" path_entries "${path_value}")
    # A trailing or doubled ':' is an empty entry; list() drops those, so
    # test the raw string as well.
    if(path_value MATCHES "(^:|::|:$)")
      message(FATAL_ERROR "${library} has an empty RPATH/RUNPATH entry: ${path_value}")
    endif()
    foreach(entry IN LISTS path_entries)
      if(entry MATCHES "^(\\$ORIGIN|@loader_path)")
        continue()
      endif()
      if(NOT IS_DIRECTORY "${entry}")
        message(FATAL_ERROR
          "${library} has a nonexistent RPATH/RUNPATH entry '${entry}': ${path_value}")
      endif()
    endforeach()
  endforeach()
endif()

message(STATUS "Verified installed prefix contents and RPATH hygiene")
