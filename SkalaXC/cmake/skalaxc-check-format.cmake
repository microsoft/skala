include_guard(GLOBAL)

include(CheckSourceCompiles)

function(_skalaxc_check_format language)
  check_source_compiles(${language} [[
    #include <format>
    #include <version>

    #if !defined(__cpp_lib_format) || __cpp_lib_format < 201907L
    #error "C++20 std::format support is required"
    #endif

    int main() {
      std::format_string<int> pattern = "value {}";
      return std::format(pattern, 42) == "value 42" ? 0 : 1;
    }
  ]] SKALAXC_${language}_HAS_STD_FORMAT)

  if(NOT SKALAXC_${language}_HAS_STD_FORMAT)
    message(FATAL_ERROR
      "SkalaXC requires C++20 std::format (__cpp_lib_format >= 201907L), "
      "but the ${language} compiler ${CMAKE_${language}_COMPILER} and its "
      "standard library failed the compile/link check. Use libstdc++ 13+ "
      "(normally GCC 13+) or libc++ 19+ with a compatible compiler. "
      "CUDA builds also require a toolkit-compatible host compiler and "
      "std::format support when compiling through the CUDA compiler.")
  endif()
endfunction()
