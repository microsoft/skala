# SPDX-License-Identifier: MIT

# Match the toolkit upper bounds shared by PyTorch 2.14 and 2.15:
# https://github.com/pytorch/pytorch/blob/v2.14.0/torch/utils/cpp_extension.py
# https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/cpp_extension.py
# PyTorch derives these bounds from the CUDA toolkit's crt/host_config.h and
# https://gist.github.com/ax3l/9489132. Upper bounds are exclusive. CUDA 13
# uses the conservative CUDA 13.0 Clang bound; newer toolkit headers may accept
# a newer Clang release. The lower bound also requires SkalaXC's C++20 support.
# std::format support is checked separately
# for both C++ and CUDA compilation.
function(_skalaxc_check_cuda_compiler_compatibility cuda_version)
  if(cuda_version VERSION_LESS "12.3")
    message(FATAL_ERROR
      "SkalaXC requires CUDA Toolkit 12.3 or newer, but found ${cuda_version}. "
      "Older toolkits do not support GCC 13, which provides the required "
      "C++20 std::format support with libstdc++. Upgrade CUDA or configure "
      "with -DSKALAXC_ENABLE_CUDA=OFF.")
  endif()

  unset(_skalaxc_min_compiler)
  unset(_skalaxc_max_compiler)

  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_skalaxc_min_compiler "10")
    if(cuda_version VERSION_LESS "12.8")
      set(_skalaxc_max_compiler "14")
    elseif(cuda_version VERSION_GREATER_EQUAL "12.8" AND cuda_version VERSION_LESS "13.0")
      set(_skalaxc_max_compiler "15")
    elseif(cuda_version VERSION_GREATER_EQUAL "13.0" AND cuda_version VERSION_LESS "14.0")
      set(_skalaxc_max_compiler "16")
    endif()
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(_skalaxc_min_compiler "11")
    if(cuda_version VERSION_LESS "12.4")
      set(_skalaxc_max_compiler "16")
    elseif(cuda_version VERSION_GREATER_EQUAL "12.4" AND cuda_version VERSION_LESS "12.5")
      set(_skalaxc_max_compiler "17")
    elseif(cuda_version VERSION_GREATER_EQUAL "12.5" AND cuda_version VERSION_LESS "12.7")
      set(_skalaxc_max_compiler "18")
    elseif(cuda_version VERSION_GREATER_EQUAL "12.7" AND cuda_version VERSION_LESS "13.0")
      set(_skalaxc_max_compiler "19")
    elseif(cuda_version VERSION_GREATER_EQUAL "13.0" AND cuda_version VERSION_LESS "14.0")
      set(_skalaxc_max_compiler "21")
    endif()
  else()
    return()
  endif()

  if(NOT DEFINED _skalaxc_max_compiler)
    message(WARNING
      "No SkalaXC ${CMAKE_CXX_COMPILER_ID} host-compiler bounds are known for "
      "CUDA ${cuda_version}; CUDA compiler identification will perform the "
      "toolkit's native compatibility check.")
    return()
  endif()

    if("${CMAKE_CXX_COMPILER_VERSION}" VERSION_LESS "${_skalaxc_min_compiler}" OR
      NOT "${CMAKE_CXX_COMPILER_VERSION}" VERSION_LESS "${_skalaxc_max_compiler}")
    message(FATAL_ERROR
      "CUDA ${cuda_version} requires ${CMAKE_CXX_COMPILER_ID} host compiler "
      ">=${_skalaxc_min_compiler},<${_skalaxc_max_compiler}, but "
      "${CMAKE_CXX_COMPILER} is version ${CMAKE_CXX_COMPILER_VERSION}.")
  endif()

  message(STATUS
    "CUDA ${cuda_version} host compiler ${CMAKE_CXX_COMPILER_ID} "
    "${CMAKE_CXX_COMPILER_VERSION} satisfies "
    ">=${_skalaxc_min_compiler},<${_skalaxc_max_compiler}")
endfunction()
