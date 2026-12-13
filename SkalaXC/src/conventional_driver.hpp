#pragma once

#include "skala_driver.hpp"

namespace GauXC {
class LoadBalancer;
}

namespace SkalaXC {

/**
 * @brief Build a model-free UKS driver backed by GauXC.
 * @param ex Host or device execution space.
 * @param lb Weighted load balancer to copy.
 * @param name Built-in functional name.
 * @param device_id CUDA device ordinal, or -1 on host.
 * @param device_memory_fraction Runtime's device arena fraction.
 * @param timing Diagnostics settings.
 * @param batch_mode Factory's model batching policy (diagnostics only).
 * @return Driver owning its functional and private weighted tasks.
 */
std::unique_ptr<SkalaDriver> make_conventional_driver(
    ExecutionSpace ex, const GauXC::LoadBalancer& lb, const std::string& name,
    types::DeviceId device_id, double device_memory_fraction,
    TimingSettings timing, DomainBatchMode batch_mode);

}  // namespace SkalaXC
