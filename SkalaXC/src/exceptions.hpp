#pragma once

#include <skalaxc/skalaxc.hpp>

#include <source_location>
#include <sstream>
#include <string>

namespace SkalaXC::detail {

[[noreturn]] inline void throw_exception(
    std::string message,
    const std::source_location& location = std::source_location::current()) {
  std::ostringstream stream;
  stream << "SkalaXC Exception (" << message << ")\n"
         << "  File     " << location.file_name() << '\n'
         << "  Function " << location.function_name() << '\n'
         << "  Line     " << location.line() << '\n';
  throw Exception(stream.str());
}

}  // namespace SkalaXC::detail

#define SKALAXC_EXCEPTION(message) ::SkalaXC::detail::throw_exception((message))
