#pragma once

#include <cuda_runtime_api.h>

#include <format>
#include <string_view>

template <>
struct std::formatter<cudaError_t> : std::formatter<std::string_view> {
  auto format(cudaError_t status, std::format_context& context) const {
    return std::formatter<std::string_view>::format(cudaGetErrorString(status),
                                                    context);
  }
};
