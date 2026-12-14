#pragma once

#include <skalaxc/skalaxc.hpp>

#include <cstddef>
#include <format>
#include <source_location>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <utility>

namespace SkalaXC {

[[noreturn]] inline void throw_error(
    std::string_view message,
    const std::source_location& location = std::source_location::current()) {
  std::ostringstream stream;
  stream << "SkalaXC Exception (" << message << ")\n"
         << "  File     " << location.file_name() << '\n'
         << "  Function " << location.function_name() << '\n'
         << "  Line     " << location.line() << '\n';
  throw Exception(stream.str());
}

namespace detail {

// Capture the caller location during literal conversion, before entering the
// variadic helper, while retaining std::format's compile-time format checking.
template <typename... Args>
struct ErrorFormatString {
  std::format_string<Args...> format;
  std::source_location location;

  template <std::size_t N>
  consteval ErrorFormatString(
      const char (&text)[N],
      std::source_location caller = std::source_location::current())
      : format(text), location(caller) {}
};

}  // namespace detail

template <typename... Args>
  requires(sizeof...(Args) > 0 &&
           (!std::is_same_v<std::remove_cvref_t<Args>, std::source_location> &&
            ...))
[[noreturn]] inline void throw_error(
    detail::ErrorFormatString<std::type_identity_t<Args>...> message,
    Args&&... args) {
  throw_error(std::format(message.format, std::forward<Args>(args)...),
              message.location);
}

}  // namespace SkalaXC
