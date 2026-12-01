/* Multi-rank C API test: invalid matrix arguments on one rank must fail the
 * collective evaluation on every rank and leave the integrator usable.
 *
 * Run with at least two ranks. Rank 1 passes the NULL pointers, so a wrapper
 * that returns early on a single rank would leave the other ranks waiting in
 * the collective and make this test time out.
 */

#include <skalaxc/skalaxc.h>

#include <math.h>
#include <stdio.h>

#ifndef SKALAXC_HAS_MPI
#error "skalaxc_c_mpi_collective_test requires an MPI-enabled SkalaXC"
#endif

#define CHECK(condition, label)                                          \
  do {                                                                   \
    if (!(condition)) {                                                  \
      printf("[FAIL] rank %d: %s\n", rank, label);                       \
      failed = 1;                                                        \
    }                                                                    \
  } while (0)

int main(int argc, char** argv) {
  static const int64_t atomic_numbers[2] = {1, 1};
  static const double atom_xyz[6] = {-0.7, 0.0, 0.0, 0.7, 0.0, 0.0};
  static const int32_t shell_l[2] = {0, 0};
  static const int32_t shell_pure[2] = {0, 0};
  static const int32_t shell_nprim[2] = {3, 3};
  static const double exponents[6] = {3.42525091, 0.62391373, 0.16885540,
                                      3.42525091, 0.62391373, 0.16885540};
  static const double coefficients[6] = {0.15432897, 0.53532814, 0.44463454,
                                         0.15432897, 0.53532814, 0.44463454};
  skalaxc_runtime_environment_t runtime = NULL;
  skalaxc_molecule_t molecule = NULL;
  skalaxc_basisset_t basis = NULL;
  skalaxc_molgrid_t grid = NULL;
  skalaxc_load_balancer_t load_balancer = NULL;
  skalaxc_molecular_weights_t weights = NULL;
  skalaxc_functional_t functional = NULL;
  skalaxc_xc_integrator_t integrator = NULL;
  const double scalar_density[4] = {0.5, 0.5, 0.5, 0.5};
  const double spin_density[4] = {0.0, 0.0, 0.0, 0.0};
  double scalar_potential[4], spin_potential[4], gradient[6];
  double energy = 0.0, energy_min, energy_max;
  int rank = 0, size = 0, failed = 0, any_failed = 0, setup_ok = 0, argument;

  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size < 2) {
    printf("[FAIL] needs at least two ranks\n");
    MPI_Finalize();
    return 1;
  }

  setup_ok =
      skalaxc_runtime_environment_create(MPI_COMM_WORLD, &runtime) ==
          SKALAXC_SUCCESS &&
      skalaxc_molecule_from_arrays(2, atomic_numbers, atom_xyz, &molecule) ==
          SKALAXC_SUCCESS &&
      skalaxc_basisset_from_arrays(2, shell_l, shell_pure, atom_xyz,
                                   shell_nprim, exponents, coefficients,
                                   &basis) == SKALAXC_SUCCESS &&
      skalaxc_molgrid_create_default(molecule, NULL, &grid) ==
          SKALAXC_SUCCESS &&
      skalaxc_load_balancer_create(SkalaXC_ExecutionSpace_Host, runtime,
                                   molecule, grid, basis, &load_balancer) ==
          SKALAXC_SUCCESS &&
      skalaxc_molecular_weights_create(SkalaXC_ExecutionSpace_Host,
                                       SkalaXC_XCWeightAlg_SSF, &weights) ==
          SKALAXC_SUCCESS &&
      skalaxc_molecular_weights_modify_weights(weights, load_balancer) ==
          SKALAXC_SUCCESS &&
      skalaxc_functional_create("LDA", &functional) == SKALAXC_SUCCESS &&
      skalaxc_xc_integrator_create(SkalaXC_ExecutionSpace_Host, functional,
                                   load_balancer,
                                   &integrator) == SKALAXC_SUCCESS;
  CHECK(setup_ok, "pipeline construction");

  if (setup_ok) {
    /* Each matrix argument in turn is NULL on rank 1 only. */
    for (argument = 0; argument < 4; ++argument) {
      const int null_here = rank == 1;
      const skalaxc_status_t status = skalaxc_xc_integrator_eval_exc_vxc_uks(
          integrator, null_here && argument == 0 ? NULL : scalar_density,
          null_here && argument == 1 ? NULL : spin_density,
          null_here && argument == 2 ? NULL : scalar_potential,
          null_here && argument == 3 ? NULL : spin_potential, &energy);
      CHECK(status == SKALAXC_ERROR, "EXC/VXC NULL matrix fails on every rank");
    }
    for (argument = 0; argument < 3; ++argument) {
      const int null_here = rank == 1;
      const skalaxc_status_t status = skalaxc_xc_integrator_eval_exc_grad_uks(
          integrator, null_here && argument == 0 ? NULL : scalar_density,
          null_here && argument == 1 ? NULL : spin_density,
          null_here && argument == 2 ? NULL : gradient);
      CHECK(status == SKALAXC_ERROR,
            "gradient NULL buffer fails on every rank");
    }

    /* The integrator must still be usable and consistent across ranks. */
    CHECK(skalaxc_xc_integrator_eval_exc_vxc_uks(
              integrator, scalar_density, spin_density, scalar_potential,
              spin_potential, &energy) == SKALAXC_SUCCESS &&
              isfinite(energy),
          "valid EXC/VXC after rejected calls");
    CHECK(skalaxc_xc_integrator_eval_exc_grad_uks(
              integrator, scalar_density, spin_density, gradient) ==
              SKALAXC_SUCCESS,
          "valid gradient after rejected calls");
    MPI_Allreduce(&energy, &energy_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&energy, &energy_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    CHECK(energy_min == energy_max, "ranks agree on the energy");
  }

  skalaxc_xc_integrator_destroy(integrator);
  skalaxc_functional_destroy(functional);
  skalaxc_molecular_weights_destroy(weights);
  skalaxc_load_balancer_destroy(load_balancer);
  skalaxc_molgrid_destroy(grid);
  skalaxc_basisset_destroy(basis);
  skalaxc_molecule_destroy(molecule);
  skalaxc_runtime_environment_destroy(runtime);

  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0 && !any_failed)
    printf("[PASS] C collective NULL-argument contract on %d ranks\n", size);
  MPI_Finalize();
  return any_failed ? 1 : 0;
}
