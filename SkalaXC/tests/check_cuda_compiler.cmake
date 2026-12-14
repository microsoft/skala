if(DEFINED CUDA_VERSION)
  include("${CHECK_MODULE}")
  _skalaxc_check_cuda_compiler_compatibility("${CUDA_VERSION}")
  return()
endif()

foreach(cuda_version IN ITEMS 12.2 12.3 12.3.2 12.4 12.7)
  foreach(compiler_version IN ITEMS 13.0 14.0)
    execute_process(
      COMMAND "${CMAKE_COMMAND}"
        "-DCHECK_MODULE=${CHECK_MODULE}"
        "-DCUDA_VERSION=${cuda_version}"
        -DCMAKE_CXX_COMPILER_ID=GNU
        "-DCMAKE_CXX_COMPILER_VERSION=${compiler_version}"
        -DCMAKE_CXX_COMPILER=g++
        -P "${CMAKE_CURRENT_LIST_FILE}"
      RESULT_VARIABLE result
      OUTPUT_VARIABLE standard_output
      ERROR_VARIABLE standard_error)
    set(output "${standard_output}\n${standard_error}")

    if(cuda_version VERSION_LESS "12.4")
      if(result EQUAL 0)
        message(FATAL_ERROR "CUDA ${cuda_version} unexpectedly passed:\n${output}")
      endif()
      string(FIND "${output}" "SkalaXC requires CUDA Toolkit 12.4 or newer" position)
      if(position EQUAL -1)
        message(FATAL_ERROR "Missing minimum CUDA version diagnostic:\n${output}")
      endif()
    elseif(compiler_version VERSION_GREATER_EQUAL "14")
      if(result EQUAL 0)
        message(FATAL_ERROR "CUDA ${cuda_version} with GCC 14 unexpectedly passed:\n${output}")
      endif()
      string(FIND "${output}" ">=10,<14" position)
      if(position EQUAL -1)
        message(FATAL_ERROR "Missing GCC upper-bound diagnostic:\n${output}")
      endif()
    elseif(NOT result EQUAL 0)
      message(FATAL_ERROR "CUDA ${cuda_version} with GCC 13 was rejected:\n${output}")
    endif()
  endforeach()
endforeach()
