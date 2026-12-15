#pragma once

#include "device/cuda_error.hpp"
#include "exceptions.hpp"
#include "index_types.hpp"

#include <cuda_runtime_api.h>

namespace SkalaXC::detail {

/**
 * @brief Select the integrator's CUDA device for the calling host thread.
 * @param device_id CUDA device ordinal.
 */
inline void activate_cuda_device(types::DeviceId device_id) {
  const auto status = cudaSetDevice(device_id.raw());
  if (status != cudaSuccess)
    throw_error("Failed to select CUDA device: {}", status);
}

}  // namespace SkalaXC::detail
