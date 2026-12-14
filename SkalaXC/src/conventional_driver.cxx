#include "conventional_driver.hpp"

#include "host/collective_error.hpp"
#include "model_grid_layout.hpp"

#include <gauxc/xc_integrator/replicated/replicated_xc_host_integrator.hpp>
#ifdef SKALAXC_HAS_CUDA
#include "device/activate_cuda_device.hpp"
#include <gauxc/xc_integrator/replicated/replicated_xc_device_integrator.hpp>
#endif

namespace SkalaXC {
namespace {

using NativeIntegrator = GauXC::detail::ReplicatedXCIntegratorImpl<double>;

class ConventionalDriver final : public SkalaDriver {
 public:
  ConventionalDriver(ExecutionSpace ex,
                     std::unique_ptr<NativeIntegrator> integrator,
                     types::DeviceId device_id, double fraction,
                     TimingSettings timing, DomainBatchMode batch_mode)
      : SkalaDriver(timing, ex,
                    types::CommunicatorRank{
                        integrator->load_balancer().runtime().comm_rank()},
                    types::CommunicatorSize{
                        integrator->load_balancer().runtime().comm_size()}),
        integrator_(std::move(integrator)),
        device_id_(device_id) {
    const auto& lb = integrator_->load_balancer();
    set_setup_diagnostics(types::CommunicatorSize{lb.runtime().comm_size()},
                          device_id_, fraction, batch_mode, lb.get_tasks(), {});
  }

  double eval_exc_vxc_uks(ConstColMajorMatrixMap ps, ConstColMajorMatrixMap pz,
                          ColMajorMatrixMap vs, ColMajorMatrixMap vz) override {
    const auto& lb = integrator_->load_balancer();
    const auto n = lb.basis().nbf();
    mpi::collective_try(lb.runtime(), [&] {
      select_device();
      if (!valid_ao_matrix(ps, n) || !valid_ao_matrix(pz, n) ||
          !valid_ao_matrix(vs, n) || !valid_ao_matrix(vz, n))
        throw Exception(
            "UKS density and potential matrices must be dense nbf x nbf views");
    });
    const auto before = log_evaluation_start("exc_vxc", ps, pz);
    detail::HostTimingScope timer(diagnostics_, TimingMetric::TotalEXCVXC);
    double exc;
    integrator_->eval_exc_vxc(n, n, ps.data(), n, pz.data(), n, vs.data(), n,
                              vz.data(), n, &exc, {});
    timer.finish();
    diagnostics_.increment_exc_vxc_calls();
    log_exc_vxc_result("exc_vxc", exc, vs, vz);
    log_host_timing_delta("exc_vxc", before);
    return exc;
  }

  void eval_exc_grad_uks(ConstColMajorMatrixMap ps, ConstColMajorMatrixMap pz,
                         RowMajorMatrixMap gradient) override {
    const auto& lb = integrator_->load_balancer();
    const auto n = lb.basis().nbf();
    mpi::collective_try(lb.runtime(), [&] {
      select_device();
      if (!valid_ao_matrix(ps, n) || !valid_ao_matrix(pz, n) ||
          gradient.rows() != static_cast<Eigen::Index>(lb.molecule().size()) ||
          gradient.cols() != 3)
        throw Exception(
            "UKS gradient requires nbf x nbf densities and natoms x 3 output");
    });
    const auto before = log_evaluation_start("exc_grad", ps, pz);
    detail::HostTimingScope timer(diagnostics_, TimingMetric::TotalEXCGradient);
    GauXC::IntegratorSettingsEXC_GRAD settings;
    settings.include_weight_derivatives = true;
    integrator_->eval_exc_grad(n, n, ps.data(), n, pz.data(), n,
                               gradient.data(), settings);
    timer.finish();
    diagnostics_.increment_exc_gradient_calls();
    log_gradient_result("exc_grad", gradient);
    log_host_timing_delta("exc_grad", before);
  }

 private:
  void select_device() const {
#ifdef SKALAXC_HAS_CUDA
    if (device_id_.raw() >= 0) detail::activate_cuda_device(device_id_);
#endif
  }

  std::unique_ptr<NativeIntegrator> integrator_;
  types::DeviceId device_id_;
};

}  // namespace

std::unique_ptr<SkalaDriver> make_conventional_driver(
    ExecutionSpace ex, const GauXC::LoadBalancer& lb, const std::string& name,
    types::DeviceId device_id, double device_memory_fraction,
    TimingSettings timing, DomainBatchMode batch_mode) {
  if (!ExchCXX::functional_map.key_exists(name))
    throw Exception("Unknown conventional functional: " + name);
  const bool host = ex == ExecutionSpace::Host;
#ifdef SKALAXC_HAS_CUDA
  if (!host) detail::activate_cuda_device(device_id);
#else
  if (!host) throw Exception("SkalaXC was built without CUDA support");
#endif
  auto functional = std::make_shared<GauXC::functional_type>(
      ExchCXX::Backend::builtin, ExchCXX::functional_map.value(name),
      ExchCXX::Spin::Polarized);
  if (functional->is_epc())
    throw Exception(
        "Electron-proton functionals cannot be used with electronic UKS "
        "densities: " +
        name);
  // GauXC sorts its own tasks during evaluation. Never share those mutable
  // tasks with a model integrator built from the same weighted balancer.
  auto balancer = std::make_shared<GauXC::LoadBalancer>(lb);
  auto local = GauXC::LocalWorkDriverFactory::make_local_work_driver(
      host ? GauXC::ExecutionSpace::Host : GauXC::ExecutionSpace::Device,
      "Default");
  // The reduction driver borrows its runtime, so use the integrator's copy
  // rather than the caller's possibly short-lived load balancer.
  auto reduction = GauXC::ReductionDriverFactory::get_shared_instance(
      balancer->runtime(), "Default");
  auto make = GauXC::detail::ReplicatedXCHostIntegratorFactory<
      double>::make_integrator_impl;
#ifdef SKALAXC_HAS_CUDA
  if (!host)
    make = GauXC::detail::ReplicatedXCDeviceIntegratorFactory<
        double>::make_integrator_impl;
#endif
  return std::make_unique<ConventionalDriver>(
      ex, make("Default", functional, balancer, std::move(local), reduction),
      host ? types::DeviceId{-1} : device_id,
      host ? 0.0 : device_memory_fraction, timing, batch_mode);
}

}  // namespace SkalaXC
