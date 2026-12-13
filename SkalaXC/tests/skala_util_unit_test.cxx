#include <catch2/catch_test_macros.hpp>

#include "task_data.hpp"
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
