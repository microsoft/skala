#pragma once

#include <skalaxc/skalaxc_config.hpp>

// Keep LibTorch's CHECK local to its headers and preserve any caller
// definition.
#pragma push_macro("CHECK")
#undef CHECK

#include <c10/core/Device.h>
#include <caffe2/serialize/in_memory_adapter.h>
#include <torch/script.h>
#include <torch/torch.h>

#ifdef SKALAXC_HAS_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#endif

#pragma pop_macro("CHECK")
