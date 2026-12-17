if(NOT LIBRARY_PATH OR (NOT READELF_EXECUTABLE AND NOT OTOOL_EXECUTABLE))
  message(FATAL_ERROR
    "LIBRARY_PATH and either READELF_EXECUTABLE or OTOOL_EXECUTABLE are required")
endif()

if(OTOOL_EXECUTABLE)
  execute_process(
    COMMAND "${OTOOL_EXECUTABLE}" -L "${LIBRARY_PATH}"
    RESULT_VARIABLE inspector_result
    OUTPUT_VARIABLE inspector_output
    ERROR_VARIABLE inspector_error)
  set(inspector_name "otool")
else()
  execute_process(
    COMMAND "${READELF_EXECUTABLE}" -d "${LIBRARY_PATH}"
    RESULT_VARIABLE inspector_result
    OUTPUT_VARIABLE inspector_output
    ERROR_VARIABLE inspector_error)
  set(inspector_name "readelf")
endif()
if(NOT inspector_result EQUAL 0)
  message(FATAL_ERROR
    "${inspector_name} failed for ${LIBRARY_PATH}: ${inspector_error}")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/check_private_dependencies.cmake")
check_private_dependencies("${LIBRARY_PATH}" "${inspector_output}")

message(STATUS "Verified libskalaxc dynamic dependency isolation")
