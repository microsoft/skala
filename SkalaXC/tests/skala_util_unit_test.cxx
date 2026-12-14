#include <catch2/catch_test_macros.hpp>

#include "task_data.hpp"
#include <gauxc/shell.hpp>
#include <gauxc/util/environment.hpp>
#include <skalaxc/skalaxc.hpp>

using namespace SkalaXC;

TEST_CASE("Shell angular momentum limit covers every backend",
          "[skala][settings]") {
  // Shell construction rejects angular momenta above this constant, so it must
  // not be below what a compiled backend supports.
  for (const auto space :
       {GauXC::ExecutionSpace::Host, GauXC::ExecutionSpace::Device}) {
    REQUIRE(max_angular_momentum >=
            GauXC::gauxc_max_am(space, GauXC::SupportedAlg::XC));
  }
}

TEST_CASE("Atoms and shells reject values that can never be valid",
          "[skala][settings]") {
  const Shell<double>::prim_array exponents{1.0};
  const Shell<double>::prim_array coefficients{1.0};
  const Shell<double>::cart_array center{0.0, 0.0, 0.0};
  const auto shell = [&](std::int32_t nprim, std::int32_t l) {
    return Shell<double>(PrimSize(nprim), AngularMomentum(l), SphericalType(1),
                         exponents, coefficients, center);
  };
  const auto atom = [](std::int64_t z) {
    return Atom(AtomicNumber(z), 0.0, 0.0, 0.0);
  };

  REQUIRE_NOTHROW(atom(1));
  REQUIRE_NOTHROW(atom(max_atomic_number));
  REQUIRE_THROWS_AS(atom(0), Exception);
  REQUIRE_THROWS_AS(atom(-1), Exception);
  REQUIRE_THROWS_AS(atom(max_atomic_number + 1), Exception);

  REQUIRE_NOTHROW(shell(1, 0));
  REQUIRE_NOTHROW(shell(max_primitives, max_angular_momentum));
  REQUIRE_THROWS_AS(shell(0, 0), Exception);
  REQUIRE_THROWS_AS(shell(max_primitives + 1, 0), Exception);
  REQUIRE_THROWS_AS(shell(1, -1), Exception);
  REQUIRE_THROWS_AS(shell(1, max_angular_momentum + 1), Exception);
}

TEST_CASE("Changing shell tolerance immediately updates the GauXC cutoff",
          "[skala][settings]") {
  const SkalaXC::Shell<double>::prim_array alpha{0.8, 1.4}, coeff{0.6, -0.3};
  for (const bool normalize : {false, true}) {
    SkalaXC::Shell<double> shell(
        SkalaXC::PrimSize(2), SkalaXC::AngularMomentum(1),
        SkalaXC::SphericalType(1), alpha, coeff, {}, normalize);
    GauXC::Shell<double> reference(
        GauXC::PrimSize(2), GauXC::AngularMomentum(1), GauXC::SphericalType(1),
        alpha, coeff, {}, normalize);
    CHECK(shell.cutoff_radius() == reference.cutoff_radius());
    for (double tolerance : {1e-4, 1e-12, 0., -1., 1e-10}) {
      const auto copy = shell;
      const auto old_radius = copy.cutoff_radius();
      shell.set_tolerance(tolerance);
      reference.set_shell_tolerance(tolerance);
      CHECK(shell.cutoff_radius() == reference.cutoff_radius());
      CHECK(copy.cutoff_radius() == old_radius);
    }
    REQUIRE_THROWS_AS(shell.set_tolerance(1e6), SkalaXC::Exception);
    CHECK(shell.tolerance() == 1e-10);
    CHECK(shell.cutoff_radius() == reference.cutoff_radius());
  }
}

TEST_CASE("Shell realization searches only at its selected tolerance",
          "[skala][settings]") {
  const auto weak_shell = [](double tolerance) {
    return Shell<double>(PrimSize{1}, AngularMomentum{0}, SphericalType{1},
                         {1.}, {1e-12}, {}, false, tolerance);
  };
  const auto exact = std::sqrt(std::log(1e3));
  auto shell = weak_shell(1e-15);
  CHECK(shell.cutoff_radius() >= exact);
  CHECK(shell.cutoff_radius() <= exact + 0.01);
  CHECK(std::isinf(weak_shell(0.).cutoff_radius()));
  auto deferred = weak_shell(Shell<double>::default_tolerance);
  deferred.set_tolerance(1e-15);
  CHECK(deferred.cutoff_radius() == shell.cutoff_radius());

  const Shell<double> narrow(PrimSize{1}, AngularMomentum{1}, SphericalType{1},
                             {1e12}, {1.}, {}, false);
  CHECK_THROWS_AS(narrow.cutoff_radius(), Exception);
}

TEST_CASE("functional_type carries a model selector", "[skala][settings]") {
  static_assert(!std::is_default_constructible_v<functional_type>);
  REQUIRE_THROWS_AS(functional_type(TorchScriptModel{""}), Exception);
  REQUIRE_THROWS_AS(functional_type(ConventionalFunctional{""}), Exception);

  functional_type pbe(TorchScriptModel{"PBE"});
  REQUIRE(pbe.name() == "PBE");

  functional_type custom(TorchScriptModel{"/tmp/custom_model.fun"});
  REQUIRE(custom.name() == "/tmp/custom_model.fun");
}

TEST_CASE("Task model data starts empty", "[skala][features]") {
  TaskFeatureData features;
  TaskPotentialData potentials;

  REQUIRE(features.density.size() == 0);
  REQUIRE(features.density_gradient.points() == 0);
  REQUIRE(features.kinetic.size() == 0);

  REQUIRE(potentials.density.size() == 0);
  REQUIRE(potentials.density_gradient.points() == 0);
  REQUIRE(potentials.kinetic.size() == 0);
  REQUIRE(potentials.dE_dw.size() == 0);
}
