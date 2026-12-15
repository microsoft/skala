#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <skalaxc/skalaxc.hpp>

#include "device/cuda/kernels/spin_channels.cuh"
#include "test_utils.hpp"
#include "torch_headers.hpp"

#include <Eigen/Core>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#ifdef SKALAXC_HAS_MPI
#include <mpi.h>
#endif

namespace {

using Matrix = Eigen::MatrixXd;
using Result = std::tuple<double, Matrix, Matrix>;

void require_gradient_potential_buffer(GauXC::XCDeviceTask& task,
                                       SkalaXC::cuda::SpinChannel channel,
                                       SkalaXC::cuda::Direction direction,
                                       double* expected) {
  auto* writable = SkalaXC::cuda::gradient_potential(task, channel, direction);
  const auto& const_task = task;
  const auto* readable =
      SkalaXC::cuda::gradient_potential(const_task, channel, direction);
  STATIC_REQUIRE(std::is_same_v<decltype(writable), double*>);
  STATIC_REQUIRE(std::is_same_v<decltype(SkalaXC::cuda::gradient_potential(
                                    const_task, channel, direction)),
                                const double*>);
  REQUIRE(writable == expected);
  REQUIRE(readable == expected);
  for (std::size_t point = 0; point < task.npts; ++point)
    REQUIRE(readable[point] == expected[point]);
  writable[1] = -expected[1];
  REQUIRE(readable[1] == expected[1]);
  REQUIRE(expected[1] < 0.0);
}

std::string cuda_skala_model() {
  return std::string(SKALAXC_MODEL_PATH) + "/skala-1.1-cuda.fun";
}

SkalaXC::XCIntegrator<Matrix> make_integrator(
    const SkalaXC::RuntimeEnvironment& runtime,
    SkalaXC::ExecutionSpace execution_space, const SkalaXC::Molecule& molecule,
    const SkalaXC::BasisSet<double>& basis,
    const SkalaXC::functional_type& functional,
    SkalaXC::AtomicGridSizeDefault grid_size,
    SkalaXC::DomainBatchMode batch_mode =
        SkalaXC::DomainBatchMode::Conservative,
    SkalaXC::TimingSettings timing = {}) {
  auto grid = SkalaXC::test::make_molgrid(molecule, grid_size);
  auto lb = SkalaXC::LoadBalancerFactory(execution_space)
                .get_instance(runtime, molecule, grid, basis);
  SkalaXC::MolecularWeightsFactory(execution_space, "Default")
      .get_instance()
      .modify_weights(lb);
  return SkalaXC::XCIntegratorFactory<Matrix>(execution_space, timing,
                                              batch_mode)
      .get_instance(functional, lb);
}

Result evaluate(const SkalaXC::RuntimeEnvironment& runtime,
                SkalaXC::ExecutionSpace execution_space,
                const SkalaXC::Molecule& molecule,
                const SkalaXC::BasisSet<double>& basis,
                const std::string& model, const Matrix& scalar_density,
                const Matrix& spin_density, bool repeat,
                SkalaXC::DomainBatchMode batch_mode =
                    SkalaXC::DomainBatchMode::Conservative,
                SkalaXC::TimingSettings timing_settings = {},
                SkalaXC::DiagnosticsSnapshot* diagnostics = nullptr) {
  auto integrator =
      make_integrator(runtime, execution_space, molecule, basis,
                      SkalaXC::TorchScriptModel{model},
                      SkalaXC::AtomicGridSizeDefault::UltraFineGrid, batch_mode,
                      timing_settings);
  Result result = integrator.eval_exc_vxc(scalar_density, spin_density);
  if (repeat) result = integrator.eval_exc_vxc(scalar_density, spin_density);
  if (diagnostics) *diagnostics = integrator.diagnostics();
  return result;
}

std::vector<double> evaluate_gradient(
    const SkalaXC::RuntimeEnvironment& runtime,
    SkalaXC::ExecutionSpace execution_space, const SkalaXC::Molecule& molecule,
    const SkalaXC::BasisSet<double>& basis, const std::string& model,
    const Matrix& scalar_density, const Matrix& spin_density, bool repeat,
    SkalaXC::DomainBatchMode batch_mode =
        SkalaXC::DomainBatchMode::Conservative) {
  auto integrator =
      make_integrator(runtime, execution_space, molecule, basis,
                      SkalaXC::TorchScriptModel{model},
                      SkalaXC::AtomicGridSizeDefault::FineGrid, batch_mode);
  auto result = integrator.eval_exc_grad(scalar_density, spin_density);
  if (repeat) result = integrator.eval_exc_grad(scalar_density, spin_density);
  return result;
}

}  // namespace

TEST_CASE("Conventional CUDA UKS energy potentials and gradients match host",
          "[skala][cuda][conventional]") {
  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system();
  const SkalaXC::RuntimeEnvironment host{SKALAXC_MPI_CODE(MPI_COMM_WORLD)};
  const SkalaXC::RuntimeEnvironment device{
      SKALAXC_MPI_CODE(MPI_COMM_WORLD, ) SkalaXC::DeviceRuntimeSettings{}};
  Matrix ps(2, 2);
  ps << 0.5, 0.2, 0.2, 0.7;
  const Matrix pz = 0.2 * ps;
  for (const auto* name : {"LDA", "TPSS"}) {
    CAPTURE(name);
    auto build = [&](const SkalaXC::RuntimeEnvironment& rt,
                     SkalaXC::ExecutionSpace ex) {
      return make_integrator(rt, ex, system.molecule, system.basis,
                             SkalaXC::ConventionalFunctional{name},
                             SkalaXC::AtomicGridSizeDefault::FineGrid);
    };
    auto cpu = build(host, SkalaXC::ExecutionSpace::Host);
    auto gpu = build(device, SkalaXC::ExecutionSpace::Device);
    const auto [e_ref, vs_ref, vz_ref] = cpu.eval_exc_vxc(ps, pz);
    const auto [e, vs, vz] = gpu.eval_exc_vxc(ps, pz);
    CHECK(std::abs(e - e_ref) < 1e-9);
    CHECK((vs - vs_ref).cwiseAbs().maxCoeff() < 1e-8);
    CHECK((vz - vz_ref).cwiseAbs().maxCoeff() < 1e-8);
    const auto grad_ref = cpu.eval_exc_grad(ps, pz);
    const auto grad = gpu.eval_exc_grad(ps, pz);
    REQUIRE(grad.size() == grad_ref.size());
    for (std::size_t i = 0; i < grad.size(); ++i)
      CHECK(std::abs(grad[i] - grad_ref[i]) < 1e-6);
  }
}

TEST_CASE("Skala CUDA gradient-potential accessors select semantic buffers",
          "[skala][cuda][device-potential-accessors]") {
  using SkalaXC::cuda::Direction;
  using SkalaXC::cuda::SpinChannel;
  std::array<std::array<double, 3>, 6> buffers{};
  for (std::size_t component = 0; component < buffers.size(); ++component)
    for (std::size_t point = 0; point < buffers[component].size(); ++point)
      buffers[component][point] = 100.0 * (component + 1) + point;

  GauXC::XCDeviceTask task;
  task.npts = 3;
  task.gamma_pp = buffers[0].data();
  task.gamma_pm = buffers[1].data();
  task.gamma_mm = buffers[2].data();
  task.vgamma_pp = buffers[3].data();
  task.vgamma_pm = buffers[4].data();
  task.vgamma_mm = buffers[5].data();

  for (const auto channel : {SpinChannel::Alpha, SpinChannel::Beta})
    for (const auto direction : {Direction::X, Direction::Y, Direction::Z}) {
      const auto component = static_cast<std::size_t>(channel) * 3 +
                             static_cast<std::size_t>(direction);
      require_gradient_potential_buffer(task, channel, direction,
                                        buffers[component].data());
    }
  REQUIRE(SkalaXC::cuda::gradient_potential(task, static_cast<SpinChannel>(2),
                                            Direction::X) == nullptr);
  REQUIRE(SkalaXC::cuda::gradient_potential(
              task, SpinChannel::Alpha, static_cast<Direction>(3)) == nullptr);
}

TEST_CASE("Skala CUDA directional accessors select basis and density buffers",
          "[skala][cuda][device-potential-accessors]") {
  using SkalaXC::cuda::Direction;
  using SkalaXC::cuda::PauliChannel;
  std::array<std::array<double, 3>, 9> buffers{};
  GauXC::XCDeviceTask task;
  task.dbfx = buffers[0].data();
  task.dbfy = buffers[1].data();
  task.dbfz = buffers[2].data();
  task.dden_sx = buffers[3].data();
  task.dden_sy = buffers[4].data();
  task.dden_sz = buffers[5].data();
  task.dden_zx = buffers[6].data();
  task.dden_zy = buffers[7].data();
  task.dden_zz = buffers[8].data();
  const auto& const_task = task;

  for (const auto direction : {Direction::X, Direction::Y, Direction::Z}) {
    REQUIRE(SkalaXC::cuda::basis_derivative(task, direction) ==
            buffers[static_cast<std::size_t>(direction)].data());
    for (const auto channel : {PauliChannel::Scalar, PauliChannel::SpinZ}) {
      const auto component = 3 + static_cast<std::size_t>(channel) * 3 +
                             static_cast<std::size_t>(direction);
      auto* writable =
          SkalaXC::cuda::density_gradient(task, channel, direction);
      const auto* readable =
          SkalaXC::cuda::density_gradient(const_task, channel, direction);
      STATIC_REQUIRE(std::is_same_v<decltype(writable), double*>);
      STATIC_REQUIRE(std::is_same_v<decltype(SkalaXC::cuda::density_gradient(
                                        const_task, channel, direction)),
                                    const double*>);
      REQUIRE(writable == buffers[component].data());
      REQUIRE(readable == buffers[component].data());
      writable[1] = static_cast<double>(component);
      REQUIRE(buffers[component][1] == static_cast<double>(component));
    }
  }
  REQUIRE(SkalaXC::cuda::basis_derivative(task, static_cast<Direction>(3)) ==
          nullptr);
  REQUIRE(SkalaXC::cuda::density_gradient(task, static_cast<PauliChannel>(2),
                                          Direction::X) == nullptr);
  REQUIRE(SkalaXC::cuda::density_gradient(task, PauliChannel::Scalar,
                                          static_cast<Direction>(3)) ==
          nullptr);
}

TEST_CASE("Skala CUDA reproduces host EXC and VXC",
          "[skala][cuda][device-reference-integration]") {
  const std::string fixture = std::string(SKALAXC_TEST_REF_DATA_PATH) +
                              "/skala_he_def2qzvp_lda_uks.hdf5";
  const auto system = SkalaXC::test::load_molecular_system(fixture);
  const auto density =
      SkalaXC::test::load_uks_density(fixture, "/DENSITY_SCALAR", "/DENSITY_Z");
  const double spin_fraction = GENERATE(0.0, 0.2);
  const Matrix spin_density = density.spin + spin_fraction * density.scalar;
  INFO("spin fraction=" << spin_fraction);

  SkalaXC::RuntimeEnvironment host_runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD)};
  SkalaXC::DeviceRuntimeSettings device_settings;
  device_settings.device_id = 0;
  SkalaXC::RuntimeEnvironment device_runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD, )
                                                 device_settings};

  for (const std::string model : {"LDA", "PBE", "TPSS"}) {
    const Result host =
        evaluate(host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
                 system.basis, model, density.scalar, spin_density, false);
    const Result device = evaluate(
        device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
        system.basis, model, density.scalar, spin_density, true);

    const double exc_error = std::abs(std::get<0>(device) - std::get<0>(host)) /
                             std::max(1.0, std::abs(std::get<0>(host)));
    const double scalar_error = SkalaXC::test::matrix_error_per_basis(
        std::get<1>(device), std::get<1>(host));
    const double spin_error = SkalaXC::test::matrix_error_per_basis(
        std::get<2>(device), std::get<2>(host));

    INFO("model=" << model);
    INFO("device EXC=" << std::get<0>(device)
                       << " host EXC=" << std::get<0>(host));
    INFO("EXC relative error=" << exc_error);
    INFO("scalar VXC norm error / nbf=" << scalar_error);
    INFO("z VXC norm error / nbf=" << spin_error);
    CHECK(exc_error <= 1e-10);
    CHECK(scalar_error <= 1e-7);
    CHECK(spin_error <= 1e-10);
    if (spin_fraction != 0.0) REQUIRE(std::get<2>(host).norm() > 1e-6);
  }
}

TEST_CASE("Skala CUDA reproduces host semilocal nuclear gradients",
          "[skala][cuda][device-gradient]") {
  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system();
  Matrix scalar_density(2, 2);
  scalar_density << 0.5, 0.5, 0.5, 0.5;
  const double spin_fraction = GENERATE(0.0, 0.2);
  const Matrix spin_density = spin_fraction * scalar_density;
  INFO("spin fraction=" << spin_fraction);

  SkalaXC::RuntimeEnvironment host_runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD)};
  SkalaXC::RuntimeEnvironment device_runtime{
      SKALAXC_MPI_CODE(MPI_COMM_WORLD, ) SkalaXC::DeviceRuntimeSettings{}};
  // TPSS gradients and repeated evaluation are covered in the repeated-call
  // test below, and the primary neural model in the isolated test after it.
  for (const std::string model : {"LDA", "PBE"}) {
    INFO("model=" << model);
    const auto host = evaluate_gradient(
        host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
        system.basis, model, scalar_density, spin_density, false);
    const auto device = evaluate_gradient(
        device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
        system.basis, model, scalar_density, spin_density, true);
    REQUIRE(host.size() == 3 * system.molecule.natoms());
    REQUIRE(device.size() == 3 * system.molecule.natoms());
    double max_error = 0.0;
    for (std::size_t index = 0; index < host.size(); ++index) {
      INFO("gradient component=" << index);
      REQUIRE(std::isfinite(host[index]));
      REQUIRE(std::isfinite(device[index]));
      max_error = std::max(max_error, std::abs(device[index] - host[index]));
    }
    INFO("maximum gradient component error=" << max_error);
    CHECK(max_error <= 1e-6);
  }
}

TEST_CASE(
    "Skala CUDA matches host and obeys spin-flip for a triplet-like density",
    "[skala][cuda][device-spin]") {
  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system();
  // Alpha in the bonding and beta in the antibonding orbital: Pz differs from
  // Ps and is not proportional to it. Swapping spins negates Pz.
  const Matrix scalar_density = Matrix::Identity(2, 2);
  Matrix spin_density(2, 2);
  spin_density << 0.0, 1.0, 1.0, 0.0;
  const Matrix flipped_spin_density = -spin_density;

  SkalaXC::RuntimeEnvironment host_runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD)};
  SkalaXC::RuntimeEnvironment device_runtime{
      SKALAXC_MPI_CODE(MPI_COMM_WORLD, ) SkalaXC::DeviceRuntimeSettings{}};

  struct ModelCase {
    std::string host_model;
    std::string device_model;
    double tolerance;
  };
  // Host/device parity for LDA, PBE and TPSS with non-zero Pz is already
  // covered above. This adds a structurally different Pz and the neural model,
  // which evaluates in single precision.
  const std::vector<ModelCase> models = {
      {"PBE", "PBE", 1e-8},
      {std::string(SKALAXC_MODEL_PATH) + "/skala-1.1.fun", cuda_skala_model(),
       1e-5},
  };
  const auto relative_difference = [](const Matrix& a, const Matrix& b) {
    return (a - b).norm() / std::max(1.0, b.norm());
  };

  for (const auto& model : models) {
    INFO("device model=" << model.device_model);
    const Result host = evaluate(
        host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
        system.basis, model.host_model, scalar_density, spin_density, false);
    const Result device = evaluate(
        device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
        system.basis, model.device_model, scalar_density, spin_density, false);
    const Result flipped =
        evaluate(device_runtime, SkalaXC::ExecutionSpace::Device,
                 system.molecule, system.basis, model.device_model,
                 scalar_density, flipped_spin_density, false);

    // Guard against a vacuous test: the spin potential must be non-trivial.
    REQUIRE(std::get<2>(device).norm() > 1e-6);

    CHECK(std::abs(std::get<0>(device) - std::get<0>(host)) <=
          model.tolerance * std::max(1.0, std::abs(std::get<0>(host))));
    CHECK(relative_difference(std::get<1>(device), std::get<1>(host)) <=
          model.tolerance);
    CHECK(relative_difference(std::get<2>(device), std::get<2>(host)) <=
          model.tolerance);

    CHECK(std::abs(std::get<0>(flipped) - std::get<0>(device)) <=
          model.tolerance * std::max(1.0, std::abs(std::get<0>(device))));
    CHECK(relative_difference(std::get<1>(flipped), std::get<1>(device)) <=
          model.tolerance);
    CHECK(relative_difference(std::get<2>(flipped), -std::get<2>(device)) <=
          model.tolerance);

    const auto host_gradient = evaluate_gradient(
        host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
        system.basis, model.host_model, scalar_density, spin_density, false);
    const auto device_gradient = evaluate_gradient(
        device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
        system.basis, model.device_model, scalar_density, spin_density, false);
    const auto flipped_gradient =
        evaluate_gradient(device_runtime, SkalaXC::ExecutionSpace::Device,
                          system.molecule, system.basis, model.device_model,
                          scalar_density, flipped_spin_density, false);
    REQUIRE(device_gradient.size() == host_gradient.size());
    for (std::size_t index = 0; index < host_gradient.size(); ++index) {
      INFO("gradient component=" << index);
      CHECK(std::abs(device_gradient[index] - host_gradient[index]) <=
            model.tolerance);
      CHECK(std::abs(flipped_gradient[index] - device_gradient[index]) <=
            model.tolerance);
    }
  }
}

TEST_CASE("Skala CUDA traditional models survive repeated evaluation",
          "[skala][cuda][device-repeated]") {
  // TorchScript installs a fused backward kernel after its profiling runs; for
  // the traditional archives it can exceed the device's launch resources
  // (microsoft/skala#132). Without the optimizer guard, TPSS fails on its
  // second call and PBE fails when input sizes vary between calls. Here the
  // 4-atom UltraFineGrid system yields differently sized model batches, so
  // PBE depends on that grid; keep it multi-batch if the grid changes.
  SkalaXC::Molecule molecule;
  for (int atom = 0; atom < 4; ++atom)
    molecule.emplace_back(SkalaXC::AtomicNumber(1), 0.0, 0.0, 1.4 * atom);
  const auto basis = SkalaXC::test::make_sto3g_hydrogen_basis(molecule);
  const Matrix scalar_density = 0.5 * Matrix::Identity(4, 4);
  const Matrix spin_density = Matrix::Zero(4, 4);

  SkalaXC::RuntimeEnvironment host_runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD)};
  SkalaXC::RuntimeEnvironment device_runtime{
      SKALAXC_MPI_CODE(MPI_COMM_WORLD, ) SkalaXC::DeviceRuntimeSettings{}};
  auto grid = SkalaXC::test::make_molgrid(
      molecule, SkalaXC::AtomicGridSizeDefault::UltraFineGrid);
  const auto make_integrator = [&](const SkalaXC::RuntimeEnvironment& runtime,
                                   SkalaXC::ExecutionSpace space,
                                   const std::string& model) {
    auto load_balancer = SkalaXC::LoadBalancerFactory(space).get_instance(
        runtime, molecule, grid, basis);
    SkalaXC::MolecularWeightsFactory(space, "Default", {})
        .get_instance()
        .modify_weights(load_balancer);
    return SkalaXC::XCIntegratorFactory<Matrix>(space).get_instance(
        SkalaXC::TorchScriptModel{model}, load_balancer);
  };

  for (const std::string model : {"LDA", "PBE", "TPSS"}) {
    INFO("model=" << model);
    auto host =
        make_integrator(host_runtime, SkalaXC::ExecutionSpace::Host, model);
    auto device =
        make_integrator(device_runtime, SkalaXC::ExecutionSpace::Device, model);
    const auto [host_exc, host_scalar, host_spin] =
        host.eval_exc_vxc(scalar_density, spin_density);
    const auto host_gradient = host.eval_exc_grad(scalar_density, spin_density);

    for (int call = 0; call < 5; ++call) {
      INFO("call=" << call);
      const auto [exc, scalar, spin] =
          device.eval_exc_vxc(scalar_density, spin_density);
      const auto gradient = device.eval_exc_grad(scalar_density, spin_density);
      CHECK(std::abs(exc - host_exc) <=
            1e-8 * std::max(1.0, std::abs(host_exc)));
      CHECK(SkalaXC::test::matrix_error_per_basis(scalar, host_scalar) <= 1e-7);
      REQUIRE(gradient.size() == host_gradient.size());
      for (std::size_t index = 0; index < gradient.size(); ++index)
        CHECK(std::abs(gradient[index] - host_gradient[index]) <= 1e-6);
    }
  }
}

TEST_CASE("Skala CUDA evaluates neural nuclear gradients",
          "[skala][cuda][device-neural-gradient]") {
  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system();
  Matrix scalar_density(2, 2);
  scalar_density << 0.5, 0.5, 0.5, 0.5;
  const Matrix spin_density = Matrix::Zero(2, 2);
  SkalaXC::RuntimeEnvironment runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD, )
                                          SkalaXC::DeviceRuntimeSettings{}};

  const auto gradient = evaluate_gradient(
      runtime, SkalaXC::ExecutionSpace::Device, system.molecule, system.basis,
      cuda_skala_model(), scalar_density, spin_density, false);
  REQUIRE(gradient.size() == 3 * system.molecule.size());
  double squared_norm = 0.0;
  std::array<double, 3> translation{};
  for (std::size_t index = 0; index < gradient.size(); ++index) {
    REQUIRE(std::isfinite(gradient[index]));
    squared_norm += gradient[index] * gradient[index];
    translation[index % translation.size()] += gradient[index];
  }
  CHECK(squared_norm > 1e-6);
  for (const double component : translation)
    CHECK(std::abs(component) <= 1e-10);
}

TEST_CASE("Skala CUDA exact-size batching modes agree",
          "[skala][cuda][device-batching]") {
  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system();
  Matrix scalar_density(2, 2);
  scalar_density << 0.5, 0.5, 0.5, 0.5;
  const Matrix spin_density = Matrix::Zero(2, 2);
  const std::string model = "PBE";
  SkalaXC::RuntimeEnvironment runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD, )
                                          SkalaXC::DeviceRuntimeSettings{}};

  const auto conservative =
      evaluate(runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
               system.basis, model, scalar_density, spin_density, false,
               SkalaXC::DomainBatchMode::Conservative);
  SkalaXC::DiagnosticsSnapshot aggressive_diagnostics;
  SkalaXC::TimingSettings debug_settings;
  debug_settings.debug_logging = true;
  const auto aggressive =
      evaluate(runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
               system.basis, model, scalar_density, spin_density, false,
               SkalaXC::DomainBatchMode::Aggressive, debug_settings,
               &aggressive_diagnostics);
  CHECK(std::abs(std::get<0>(aggressive) - std::get<0>(conservative)) <= 1e-10);
  CHECK(SkalaXC::test::matrix_error_per_basis(
            std::get<1>(aggressive), std::get<1>(conservative)) <= 1e-7);
  CHECK(SkalaXC::test::matrix_error_per_basis(
            std::get<2>(aggressive), std::get<2>(conservative)) <= 1e-10);
  CHECK(aggressive_diagnostics.device_id == 0);
  CHECK(aggressive_diagnostics.device_memory_fraction == Catch::Approx(0.75));
  CHECK(aggressive_diagnostics.domain_batch_mode ==
        SkalaXC::DomainBatchMode::Aggressive);
  CHECK(aggressive_diagnostics.local_atoms == system.molecule.size());
  CHECK(aggressive_diagnostics.configured_model_batches == 1);
  CHECK(aggressive_diagnostics.max_domains_per_model_batch ==
        system.molecule.size());
  CHECK(
      aggressive_diagnostics.timing(SkalaXC::TimingMetric::ModelLoad).status ==
      SkalaXC::TimingStatus::Complete);

  const auto conservative_gradient = evaluate_gradient(
      runtime, SkalaXC::ExecutionSpace::Device, system.molecule, system.basis,
      model, scalar_density, spin_density, false,
      SkalaXC::DomainBatchMode::Conservative);
  const auto aggressive_gradient = evaluate_gradient(
      runtime, SkalaXC::ExecutionSpace::Device, system.molecule, system.basis,
      model, scalar_density, spin_density, false,
      SkalaXC::DomainBatchMode::Aggressive);
  REQUIRE(aggressive_gradient.size() == conservative_gradient.size());
  for (std::size_t index = 0; index < aggressive_gradient.size(); ++index)
    CHECK(std::abs(aggressive_gradient[index] - conservative_gradient[index]) <=
          1e-6);
}

TEST_CASE("Skala CUDA restores a non-default caller Torch stream",
          "[skala][cuda][stream]") {
  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system();
  Matrix scalar_density(2, 2);
  scalar_density << 0.5, 0.5, 0.5, 0.5;
  const Matrix spin_density = Matrix::Zero(2, 2);

  SkalaXC::DeviceRuntimeSettings device_settings;
  device_settings.device_id = 0;
  SkalaXC::RuntimeEnvironment runtime{SKALAXC_MPI_CODE(MPI_COMM_WORLD, )
                                          device_settings};
  auto grid = SkalaXC::test::make_molgrid(
      system.molecule, SkalaXC::AtomicGridSizeDefault::FineGrid);
  SkalaXC::LoadBalancerFactory load_balancer_factory(
      SkalaXC::ExecutionSpace::Device, "Default");
  auto load_balancer = load_balancer_factory.get_instance(
      runtime, system.molecule, grid, system.basis);
  SkalaXC::MolecularWeightsFactory weights_factory(
      SkalaXC::ExecutionSpace::Device, "Default",
      SkalaXC::MolecularWeightsSettings{});
  weights_factory.get_instance().modify_weights(load_balancer);

  const auto original_stream =
      c10::cuda::getCurrentCUDAStream(device_settings.device_id);
  const auto caller_stream =
      c10::cuda::getStreamFromPool(false, device_settings.device_id);
  REQUIRE(caller_stream !=
          c10::cuda::getDefaultCUDAStream(device_settings.device_id));

  {
    const c10::cuda::CUDAStreamGuard caller_guard(caller_stream);
    REQUIRE(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
            caller_stream);

    SkalaXC::XCIntegratorFactory<Matrix> integrator_factory(
        SkalaXC::ExecutionSpace::Device, SkalaXC::TimingSettings{},
        SkalaXC::DomainBatchMode::Aggressive);
    auto integrator = integrator_factory.get_instance(
        SkalaXC::TorchScriptModel{"PBE"}, load_balancer);
    CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
          caller_stream);

    const auto first = integrator.eval_exc_vxc(scalar_density, spin_density);
    CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
          caller_stream);
    const auto second = integrator.eval_exc_vxc(scalar_density, spin_density);
    CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
          caller_stream);
    CHECK(std::abs(std::get<0>(second) - std::get<0>(first)) <= 1e-10);
    CHECK(SkalaXC::test::matrix_error_per_basis(std::get<1>(second),
                                                std::get<1>(first)) <= 1e-7);
    CHECK(SkalaXC::test::matrix_error_per_basis(std::get<2>(second),
                                                std::get<2>(first)) <= 1e-10);

    const auto first_gradient =
        integrator.eval_exc_grad(scalar_density, spin_density);
    CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
          caller_stream);
    const auto second_gradient =
        integrator.eval_exc_grad(scalar_density, spin_density);
    CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
          caller_stream);
    REQUIRE(second_gradient.size() == first_gradient.size());
    for (std::size_t index = 0; index < first_gradient.size(); ++index)
      CHECK(std::abs(second_gradient[index] - first_gradient[index]) <= 1e-6);

    Matrix invalid_density = scalar_density;
    invalid_density(0, 0) = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS(integrator.eval_exc_vxc(invalid_density, spin_density),
                    SkalaXC::Exception);
    CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
          caller_stream);
    CHECK_THROWS_AS(integrator.eval_exc_grad(invalid_density, spin_density),
                    SkalaXC::Exception);
    CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
          caller_stream);
  }

  CHECK(c10::cuda::getCurrentCUDAStream(device_settings.device_id) ==
        original_stream);
}

TEST_CASE("Skala CUDA supports an MPI rank with no atomic domains",
          "[skala][cuda][mpi][device-idle-rank][mpi-only]") {
#ifdef SKALAXC_HAS_MPI
  int world_rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  if (world_size < 3) {
    SKIP("Requires at least three MPI ranks");
  }

  MPI_Comm subcomm = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD, world_rank < 3 ? 0 : MPI_UNDEFINED, world_rank,
                 &subcomm);
  if (subcomm == MPI_COMM_NULL) {
    SKIP("Only the first three ranks participate");
  }

  MPI_Comm local_comm = MPI_COMM_NULL;
  REQUIRE(MPI_Comm_split_type(subcomm, MPI_COMM_TYPE_SHARED, world_rank,
                              MPI_INFO_NULL, &local_comm) == MPI_SUCCESS);
  int local_rank = 0;
  int local_size = 1;
  MPI_Comm_rank(local_comm, &local_rank);
  MPI_Comm_size(local_comm, &local_size);
  int device_count = 0;
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  REQUIRE(device_count > 0);
  const int ranks_per_device = (local_size + device_count - 1) / device_count;
  SkalaXC::DeviceRuntimeSettings device_settings;
  device_settings.device_id = local_rank % device_count;
  device_settings.memory_fraction = 0.8 / ranks_per_device;
  MPI_Comm_free(&local_comm);

  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system();
  Matrix scalar_density(2, 2);
  scalar_density << 0.5, 0.5, 0.5, 0.5;
  const Matrix spin_density = Matrix::Zero(2, 2);

  SkalaXC::RuntimeEnvironment host_runtime{subcomm};
  SkalaXC::RuntimeEnvironment device_runtime{subcomm, device_settings};
  const auto host =
      evaluate(host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
               system.basis, "PBE", scalar_density, spin_density, false);
  const auto device =
      evaluate(device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
               system.basis, "PBE", scalar_density, spin_density, false);
  const auto host_gradient = evaluate_gradient(
      host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
      system.basis, "PBE", scalar_density, spin_density, false);
  const auto device_gradient = evaluate_gradient(
      device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
      system.basis, "PBE", scalar_density, spin_density, false);

  CHECK(std::abs(std::get<0>(device) - std::get<0>(host)) <= 1e-10);
  CHECK(SkalaXC::test::matrix_error_per_basis(std::get<1>(device),
                                              std::get<1>(host)) <= 1e-7);
  CHECK(SkalaXC::test::matrix_error_per_basis(std::get<2>(device),
                                              std::get<2>(host)) <= 1e-10);
  REQUIRE(device_gradient.size() == host_gradient.size());
  for (std::size_t index = 0; index < host_gradient.size(); ++index)
    CHECK(std::abs(device_gradient[index] - host_gradient[index]) <= 1e-6);
  MPI_Comm_free(&subcomm);
#else
  SKIP("MPI disabled");
#endif
}

TEST_CASE("Skala CUDA uses the runtime MPI subcommunicator",
          "[skala][cuda][mpi][subcomm][device-subcomm][mpi-only]") {
#ifdef SKALAXC_HAS_MPI
  int world_rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  if (world_size < 4) {
    SKIP("Requires at least four MPI ranks");
  }

  const int color = world_rank % 2;
  MPI_Comm subcomm = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &subcomm);

  MPI_Comm local_comm = MPI_COMM_NULL;
  REQUIRE(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank,
                              MPI_INFO_NULL, &local_comm) == MPI_SUCCESS);
  int local_rank = 0;
  int local_size = 1;
  MPI_Comm_rank(local_comm, &local_rank);
  MPI_Comm_size(local_comm, &local_size);
  int device_count = 0;
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  REQUIRE(device_count > 0);
  const int ranks_per_device = (local_size + device_count - 1) / device_count;
  SkalaXC::DeviceRuntimeSettings device_settings;
  device_settings.device_id = local_rank % device_count;
  device_settings.memory_fraction = 0.8 / ranks_per_device;
  MPI_Comm_free(&local_comm);

  const double displacement = 0.04 * color;
  const auto system = SkalaXC::test::make_rotated_h2_sto3g_system(displacement);
  Matrix scalar_density(2, 2);
  scalar_density << 0.5 + 0.02 * color, 0.5, 0.5, 0.5 - 0.02 * color;
  const Matrix spin_density = Matrix::Zero(2, 2);

  SkalaXC::RuntimeEnvironment host_runtime{subcomm};
  SkalaXC::RuntimeEnvironment device_runtime{subcomm, device_settings};
  const auto host =
      evaluate(host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
               system.basis, "PBE", scalar_density, spin_density, false);
  const auto device =
      evaluate(device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
               system.basis, "PBE", scalar_density, spin_density, true);
  const auto host_gradient = evaluate_gradient(
      host_runtime, SkalaXC::ExecutionSpace::Host, system.molecule,
      system.basis, "PBE", scalar_density, spin_density, false);
  const auto device_gradient = evaluate_gradient(
      device_runtime, SkalaXC::ExecutionSpace::Device, system.molecule,
      system.basis, "PBE", scalar_density, spin_density, true);

  const double exc_error = std::abs(std::get<0>(device) - std::get<0>(host)) /
                           std::max(1.0, std::abs(std::get<0>(host)));
  const double scalar_error = SkalaXC::test::matrix_error_per_basis(
      std::get<1>(device), std::get<1>(host));
  const double spin_error = SkalaXC::test::matrix_error_per_basis(
      std::get<2>(device), std::get<2>(host));
  REQUIRE(host_gradient.size() == 3 * system.molecule.natoms());
  REQUIRE(device_gradient.size() == 3 * system.molecule.natoms());
  double gradient_error = 0.0;
  for (std::size_t index = 0; index < host_gradient.size(); ++index) {
    INFO("gradient component=" << index);
    REQUIRE(std::isfinite(host_gradient[index]));
    REQUIRE(std::isfinite(device_gradient[index]));
    gradient_error = std::max(gradient_error, std::abs(device_gradient[index] -
                                                       host_gradient[index]));
  }

  INFO("subcommunicator color=" << color);
  INFO("CUDA device=" << device_settings.device_id);
  CHECK(exc_error <= 1e-10);
  CHECK(scalar_error <= 1e-7);
  CHECK(spin_error <= 1e-10);
  CHECK(gradient_error <= 1e-6);
  MPI_Comm_free(&subcomm);
#else
  SKIP("MPI disabled");
#endif
}
