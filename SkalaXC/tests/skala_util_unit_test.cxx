#include <catch2/catch_test_macros.hpp>

#include "skala_util.hpp"
#include "task_data.hpp"
#include <gauxc/util/environment.hpp>
#include <skalaxc/skalaxc.hpp>

TEST_CASE("Shell angular momentum limit covers every backend",
          "[skala][settings]") {
  // Shell construction rejects angular momenta above this constant, so it must
  // not be below what a compiled backend supports.
  for (const auto space :
       {GauXC::ExecutionSpace::Host, GauXC::ExecutionSpace::Device}) {
    REQUIRE(SkalaXC::max_angular_momentum >=
            GauXC::gauxc_max_am(space, GauXC::SupportedAlg::XC));
  }
}

TEST_CASE("Atoms and shells reject values that can never be valid",
          "[skala][settings]") {
  const SkalaXC::Shell<double>::prim_array exponents{1.0};
  const SkalaXC::Shell<double>::prim_array coefficients{1.0};
  const SkalaXC::Shell<double>::cart_array center{0.0, 0.0, 0.0};
  const auto shell = [&](std::int32_t nprim, std::int32_t l) {
    return SkalaXC::Shell<double>(SkalaXC::PrimSize(nprim),
                                  SkalaXC::AngularMomentum(l),
                                  SkalaXC::SphericalType(1), exponents,
                                  coefficients, center);
  };
  const auto atom = [](std::int64_t z) {
    return SkalaXC::Atom(SkalaXC::AtomicNumber(z), 0.0, 0.0, 0.0);
  };

  REQUIRE_NOTHROW(atom(1));
  REQUIRE_NOTHROW(atom(SkalaXC::max_atomic_number));
  REQUIRE_THROWS_AS(atom(0), SkalaXC::Exception);
  REQUIRE_THROWS_AS(atom(-1), SkalaXC::Exception);
  REQUIRE_THROWS_AS(atom(SkalaXC::max_atomic_number + 1), SkalaXC::Exception);

  REQUIRE_NOTHROW(shell(1, 0));
  REQUIRE_NOTHROW(shell(SkalaXC::max_primitives, SkalaXC::max_angular_momentum));
  REQUIRE_THROWS_AS(shell(0, 0), SkalaXC::Exception);
  REQUIRE_THROWS_AS(shell(SkalaXC::max_primitives + 1, 0), SkalaXC::Exception);
  REQUIRE_THROWS_AS(shell(1, -1), SkalaXC::Exception);
  REQUIRE_THROWS_AS(shell(1, SkalaXC::max_angular_momentum + 1),
                    SkalaXC::Exception);
}

TEST_CASE("functional_type carries a model selector", "[skala][settings]") {
  SkalaXC::functional_type empty;
  REQUIRE(empty.empty());
  REQUIRE(empty.model().empty());

  SkalaXC::functional_type pbe("PBE");
  REQUIRE_FALSE(pbe.empty());
  REQUIRE(pbe.model() == "PBE");

  SkalaXC::functional_type custom("/tmp/custom_model.fun");
  REQUIRE(custom.model() == "/tmp/custom_model.fun");
}

TEST_CASE("Task model data starts empty", "[skala][features]") {
  SkalaXC::TaskFeatureData features;
  SkalaXC::TaskPotentialData potentials;

  REQUIRE(features.density.size() == 0);
  REQUIRE(features.density_gradient.points() == 0);
  REQUIRE(features.kinetic.size() == 0);

  REQUIRE(potentials.density.size() == 0);
  REQUIRE(potentials.density_gradient.points() == 0);
  REQUIRE(potentials.kinetic.size() == 0);
  REQUIRE(potentials.dE_dw.size() == 0);
}

TEST_CASE("Feature membership rejects unknown model inputs",
          "[skala][features]") {
  CHECK(SkalaXC::valueExists("density"));
  CHECK(SkalaXC::valueExists("atomic_grid_size_bound_shape"));
  CHECK_FALSE(SkalaXC::valueExists(""));
  CHECK_FALSE(SkalaXC::valueExists("Density"));
  CHECK_FALSE(SkalaXC::valueExists("unknown"));
}
