# Runs skalaxc_fortran_timing_test with one mode and checks both its exit status
# and what it prints. Debug logging goes to stderr, the verdict to stdout, so
# they are checked separately; a regular expression on the merged output would
# let a crash after the first log line pass.
#
# Usage: cmake -DEXECUTABLE=<test> -DMODE=<debug|quiet> -P check_timing_output.cmake

if(NOT DEFINED EXECUTABLE OR NOT DEFINED MODE)
  message(FATAL_ERROR "EXECUTABLE and MODE are required")
endif()

execute_process(
  COMMAND "${EXECUTABLE}" "${MODE}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE standard_output
  ERROR_VARIABLE standard_error)

if(NOT result EQUAL 0)
  message(FATAL_ERROR
    "${EXECUTABLE} ${MODE} exited with '${result}'\n"
    "stdout:\n${standard_output}\nstderr:\n${standard_error}")
endif()

string(FIND "${standard_output}"
  "[PASS] Fortran timing settings, mode: ${MODE}" verdict_position)
if(verdict_position EQUAL -1)
  message(FATAL_ERROR
    "Missing the pass line for mode ${MODE}:\n${standard_output}\n${standard_error}")
endif()

string(FIND "${standard_output}" "phase=" output_log_position)
string(FIND "${standard_error}" "phase=" log_position)
if(MODE STREQUAL "debug" AND log_position EQUAL -1)
  message(FATAL_ERROR
    "debug_logging was set but the library wrote no debug log:\n${standard_error}")
endif()
if(NOT MODE STREQUAL "debug" AND
   (NOT log_position EQUAL -1 OR NOT output_log_position EQUAL -1))
  message(FATAL_ERROR
    "debug_logging was not set but the library wrote a debug log:\n"
    "stdout:\n${standard_output}\nstderr:\n${standard_error}")
endif()
