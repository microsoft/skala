# Verify that the built shared library exposes only SkalaXC's public C and C++
# ABI. The CTest registration supplies the platform's nm executable, the
# library path, and either MACHO or ELF mode. This script normalizes the two nm
# output conventions, rejects leaked dependency/private symbols, and confirms
# that both the C and C++ API surfaces have at least one exported symbol. On ELF
# it also compares the exported C functions with those declared in the public C
# headers (C_HEADER_DIR): an exported function that no header declares, or a
# declared one that is not exported, fails. Entry points that exist only in some
# builds are required only there: the MPI communicator ones (names ending in _f)
# when EXPECT_MPI is true, and the HDF5 readers (names containing hdf5) when
# EXPECT_HDF5 is true.

if(NOT NM_EXECUTABLE OR NOT LIBRARY_PATH)
  message(FATAL_ERROR "NM_EXECUTABLE and LIBRARY_PATH are required")
endif()

if(NM_MODE STREQUAL "MACHO")
  # Apple nm need not support GNU nm's -C. Match Itanium namespace encodings.
  set(dynamic_arguments -g -P)
  set(private_namespace "5GauXC|7ExchCXX|12IntegratorXX")
  set(nm_arguments -gU -P)
  # Depending on whether CMAKE_NM resolves to Apple nm or llvm-nm, and whether
  # POSIX output mode canonicalizes Mach-O names, an Itanium C++ symbol can be
  # reported as __ZN..., _ZN..., or ZN.... Match those equivalent spellings
  # directly rather than stripping an underscore that may already be absent.
  set(c_symbol_pattern "^_*skalaxc_")
  set(cxx_symbol_pattern
      "^_*Z(N7SkalaXC|NK7SkalaXC|TIN7SkalaXC|TSN7SkalaXC|TVN7SkalaXC)")
else()
  set(dynamic_arguments -D -C --format=posix)
  set(private_namespace "GauXC::|ExchCXX::|IntegratorXX::")
  set(nm_arguments -D --defined-only --format=posix)
  set(c_symbol_pattern "^skalaxc_")
  set(cxx_symbol_pattern
      "^(_ZN7SkalaXC|_ZNK7SkalaXC|_ZTIN7SkalaXC|_ZTSN7SkalaXC|_ZTVN7SkalaXC)")
endif()

# Inspect imports too. A permitted SkalaXC mangled prefix can also hide a
# dependency type in a public C++ signature.
execute_process(
  COMMAND "${NM_EXECUTABLE}" ${dynamic_arguments} "${LIBRARY_PATH}"
  RESULT_VARIABLE nm_result OUTPUT_VARIABLE dynamic_symbols ERROR_VARIABLE nm_error)
if(NOT nm_result EQUAL 0)
  message(FATAL_ERROR "nm failed for ${LIBRARY_PATH}: ${nm_error}")
endif()
if(dynamic_symbols MATCHES "(^|\n)([^\n]*(${private_namespace})|_?(gauxc|xc|gg)_)[^\n]*")
  message(FATAL_ERROR "${LIBRARY_PATH} exposes a private dynamic symbol: ${CMAKE_MATCH_0}")
endif()

execute_process(
  COMMAND "${NM_EXECUTABLE}" ${nm_arguments} "${LIBRARY_PATH}"
  RESULT_VARIABLE nm_result
  OUTPUT_VARIABLE nm_output
  ERROR_VARIABLE nm_error)
if(NOT nm_result EQUAL 0)
  message(FATAL_ERROR "nm failed for ${LIBRARY_PATH}: ${nm_error}")
endif()

string(REPLACE "\n" ";" symbol_lines "${nm_output}")
set(c_symbol_count 0)
set(cxx_symbol_count 0)
set(unexpected_symbols)
set(exported_c_functions)
foreach(symbol_line IN LISTS symbol_lines)
  string(STRIP "${symbol_line}" symbol_line)
  if(symbol_line STREQUAL "")
    continue()
  endif()

  string(REGEX MATCH "^([^ \t]+)[ \t]" symbol_match "${symbol_line}")
  if(NOT symbol_match)
    list(APPEND unexpected_symbols "${symbol_line}")
    continue()
  endif()
  set(symbol "${CMAKE_MATCH_1}")
  if(symbol MATCHES "${c_symbol_pattern}")
    math(EXPR c_symbol_count "${c_symbol_count} + 1")
    list(APPEND exported_c_functions "${symbol}")
  elseif(symbol MATCHES "${cxx_symbol_pattern}")
    math(EXPR cxx_symbol_count "${cxx_symbol_count} + 1")
  else()
    list(APPEND unexpected_symbols "${symbol}")
  endif()
endforeach()

if(unexpected_symbols)
  list(JOIN unexpected_symbols "\n  " unexpected_lines)
  message(FATAL_ERROR
    "${LIBRARY_PATH} exports symbols outside the SkalaXC ABI:\n  "
    "${unexpected_lines}")
endif()
if(c_symbol_count EQUAL 0 OR cxx_symbol_count EQUAL 0)
  message(FATAL_ERROR
    "Expected both C and C++ SkalaXC exports, found ${c_symbol_count} C and "
    "${cxx_symbol_count} C++ symbols")
endif()

if(NM_MODE STREQUAL "ELF" AND C_HEADER_DIR)
  # A declaration starts in the first column with its return type; doc comments
  # and continuation lines are indented, so they are not matched.
  file(GLOB c_headers "${C_HEADER_DIR}/*.h")
  set(declared_c_functions)
  foreach(header IN LISTS c_headers)
    file(STRINGS "${header}" declaration_lines
         REGEX "^[A-Za-z_][A-Za-z0-9_ \t*]*[ *]skalaxc_[a-z0-9_]+\\(")
    foreach(line IN LISTS declaration_lines)
      # Inline helpers and typedefs are not part of the exported surface.
      if(line MATCHES "^(static|typedef)[ \t]")
        continue()
      endif()
      if(line MATCHES "(skalaxc_[a-z0-9_]+)\\(")
        list(APPEND declared_c_functions "${CMAKE_MATCH_1}")
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES declared_c_functions)
  if(NOT declared_c_functions)
    message(FATAL_ERROR "Found no function declarations in ${C_HEADER_DIR}")
  endif()

  # The functions this build must export. Entry points that exist only with
  # MPI or HDF5 are left out when the feature is off, so that exporting one
  # anyway is reported as an undeclared export below.
  set(expected_c_functions)
  foreach(symbol IN LISTS declared_c_functions)
    if(symbol MATCHES "_f$" AND NOT EXPECT_MPI)
      continue()
    endif()
    if(symbol MATCHES "hdf5" AND NOT EXPECT_HDF5)
      continue()
    endif()
    list(APPEND expected_c_functions "${symbol}")
  endforeach()
  list(LENGTH expected_c_functions declared_count)

  set(undeclared_exports)
  foreach(symbol IN LISTS exported_c_functions)
    list(FIND expected_c_functions "${symbol}" found)
    if(found EQUAL -1)
      list(APPEND undeclared_exports "${symbol}")
    endif()
  endforeach()
  set(missing_exports)
  foreach(symbol IN LISTS expected_c_functions)
    list(FIND exported_c_functions "${symbol}" found)
    if(found EQUAL -1)
      list(APPEND missing_exports "${symbol}")
    endif()
  endforeach()
  if(undeclared_exports)
    list(JOIN undeclared_exports "\n  " lines)
    message(FATAL_ERROR
      "Exported C functions that no public header declares, or that this "
      "build (MPI=${EXPECT_MPI}, HDF5=${EXPECT_HDF5}) should not have:\n  ${lines}")
  endif()
  if(missing_exports)
    list(JOIN missing_exports "\n  " lines)
    message(FATAL_ERROR
      "Functions declared in the public C headers but not exported "
      "(missing SKALAXC_EXPORT?):\n  ${lines}")
  endif()
  message(STATUS
    "Verified ${declared_count} expected C functions match the exports")
endif()

message(STATUS
  "Verified ${c_symbol_count} C and ${cxx_symbol_count} C++ SkalaXC exports")
