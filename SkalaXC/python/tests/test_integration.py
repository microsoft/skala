from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

import skalaxc

REFERENCE_DATA = Path(__file__).parents[2] / "tests" / "ref_data"
requires_hdf5 = pytest.mark.skipif(
    not skalaxc.HDF5_ENABLED, reason="SkalaXC was built without HDF5 support"
)
SKALA_1_1_REV1_SHA256 = (
    "7f3e8622e1eb520ccd88a55464c3e359ac4d7e5ccbd1fb77a26afa1e1c20a5cd"
)
SKALA_1_1_REV1_CUDA_SHA256 = (
    "f848eae769dca91741a518ae7275d10caac398ab21db649f91bc1f136872f223"
)


def test_conventional_functional_uses_explicit_grid_and_shell_tolerance() -> None:
    with pytest.raises(skalaxc.SkalaXCError, match="empty"):
        skalaxc.Functional(skalaxc.ConventionalFunctional(""))
    molecule = skalaxc.Molecule()
    molecule.append(skalaxc.Atom(1, 0.0, 0.0, 0.0))
    shell = skalaxc.Shell(0, True, [1.0], [1.0], [0.0, 0.0, 0.0], tolerance=0.0)
    basis = skalaxc.BasisSet()
    assert np.isposinf(shell.cutoff_radius)
    basis.append(shell)
    grid = skalaxc.MolGridFactory.create_default(
        molecule, radial_size=24, angular_size=50, batch_size=8
    )
    if skalaxc.MPI_ENABLED:
        from mpi4py import MPI

        runtime = skalaxc.RuntimeEnvironment(MPI.COMM_SELF)
    else:
        runtime = skalaxc.RuntimeEnvironment()
    host = skalaxc.ExecutionSpace.HOST
    lb_factory = skalaxc.LoadBalancerFactory(host)
    lb = lb_factory.get_instance(runtime, molecule, grid, basis)
    shell.set_tolerance(0.02)
    assert np.isfinite(shell.cutoff_radius)
    basis[0] = shell
    screened_lb = lb_factory.get_instance(runtime, molecule, grid, basis)
    weights = skalaxc.MolecularWeightsFactory(host).get_instance()
    weights.modify_weights(lb)
    weights.modify_weights(screened_lb)
    factory = skalaxc.XCIntegratorFactory(host)
    functional = skalaxc.Functional(skalaxc.ConventionalFunctional("BLYP"))
    xc = factory.get_instance(functional, lb)
    assert factory.get_instance(functional, screened_lb).diagnostics().points < 24 * 50
    energy, _, _ = xc.eval_exc_vxc(np.array([[1.0]]), np.array([[0.2]]))
    assert energy < 0
    assert xc.diagnostics().points == 24 * 50
    assert xc.diagnostics().model_batches == 0
    with pytest.raises(skalaxc.SkalaXCError, match="angular size"):
        skalaxc.MolGridFactory.create_default(molecule, radial_size=24, angular_size=51)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        skalaxc.MolGridFactory.create_default(
            molecule, radial_size=24, angular_size=50, batch_size=0
        )
    with pytest.raises(skalaxc.SkalaXCError, match="finite"):
        shell.set_tolerance(float("nan"))


def test_cuda_version_compatibility_uses_major_family() -> None:
    assert skalaxc._cuda_versions_compatible("13.3.73", "13.0")
    assert skalaxc._cuda_versions_compatible("12.9", "12.1")
    assert not skalaxc._cuda_versions_compatible("13.0", "12.9")


def test_model_directory_matches_package_layout() -> None:
    if skalaxc.PYTHON_LAYOUT == "WHEEL":
        expected = Path(skalaxc.__file__).parent / "models"
    else:
        assert skalaxc.PYTHON_LAYOUT == "CONDA"
        expected = Path(sys.prefix) / "share" / "skalaxc" / "skala_models"

    assert skalaxc.MODEL_DIR == expected
    for model in ("ldax.fun", "pbe.fun", "tpss.fun", "skala-1.1.fun"):
        assert (skalaxc.MODEL_DIR / model).is_file()

    skala_model = skalaxc.MODEL_DIR / "skala-1.1.fun"
    assert hashlib.sha256(skala_model.read_bytes()).hexdigest() == SKALA_1_1_REV1_SHA256
    if skalaxc.CUDA_ENABLED:
        cuda_model = skalaxc.MODEL_DIR / "skala-1.1-cuda.fun"
        assert cuda_model.is_file()
        assert (
            hashlib.sha256(cuda_model.read_bytes()).hexdigest()
            == SKALA_1_1_REV1_CUDA_SHA256
        )


def build_integrator(
    fixture: Path,
    model: str = "LDA",
    runtime: skalaxc.RuntimeEnvironment | None = None,
) -> skalaxc.XCIntegrator:
    molecule = skalaxc.Molecule.from_hdf5(str(fixture))
    basis = skalaxc.BasisSet.from_hdf5(str(fixture))
    grid = skalaxc.MolGridFactory.create_default(molecule)
    if runtime is None:
        if skalaxc.MPI_ENABLED:
            from mpi4py import MPI

            runtime = skalaxc.RuntimeEnvironment(MPI.COMM_SELF)
        else:
            runtime = skalaxc.RuntimeEnvironment()
    load_balancer = skalaxc.LoadBalancerFactory(
        skalaxc.ExecutionSpace.HOST
    ).get_instance(runtime, molecule, grid, basis)
    weights = skalaxc.MolecularWeightsFactory(
        skalaxc.ExecutionSpace.HOST
    ).get_instance()
    weights.modify_weights(load_balancer)
    return skalaxc.XCIntegratorFactory(skalaxc.ExecutionSpace.HOST).get_instance(
        skalaxc.Functional(skalaxc.TorchScriptModel(model)), load_balancer
    )


@pytest.mark.parametrize(
    ("filename", "model"),
    [
        ("skala_he_def2qzvp_lda_uks.hdf5", "LDA"),
        ("skala_he_def2qzvp_pbe_uks.hdf5", "PBE"),
        ("skala_he_def2qzvp_tpss_uks.hdf5", "TPSS"),
    ],
)
@requires_hdf5
def test_exc_vxc_matches_native_reference(filename: str, model: str) -> None:
    fixture = REFERENCE_DATA / filename
    integrator = build_integrator(fixture, model)
    with h5py.File(fixture) as reference:
        scalar_density = np.asfortranarray(reference["/DENSITY_SCALAR"])
        spin_density = np.asfortranarray(reference["/DENSITY_Z"])
        scalar_reference = np.asarray(reference["/VXC_SCALAR"])
        spin_reference = np.asarray(reference["/VXC_Z"])
        energy_reference = float(np.asarray(reference["/EXC"]).reshape(-1)[0])

    energy, scalar_potential, spin_potential = integrator.eval_exc_vxc(
        scalar_density, spin_density
    )

    assert energy == pytest.approx(energy_reference, rel=1e-5)
    assert np.linalg.norm(scalar_potential - scalar_reference) / integrator.nbf < 1e-7
    assert np.linalg.norm(spin_potential - spin_reference) / integrator.nbf < 1e-10
    assert scalar_potential.shape == (integrator.nbf, integrator.nbf)
    assert spin_potential.shape == (integrator.nbf, integrator.nbf)
    assert scalar_potential.dtype == np.float64
    assert spin_potential.dtype == np.float64
    assert scalar_potential.flags.f_contiguous
    assert spin_potential.flags.f_contiguous
    assert integrator.diagnostics().exc_vxc_calls == 1


@requires_hdf5
def test_packaged_skala_1_1_model_evaluates() -> None:
    fixture = REFERENCE_DATA / "skala_he_def2qzvp_tpss_uks.hdf5"
    model = skalaxc.MODEL_DIR / "skala-1.1.fun"
    integrator = build_integrator(fixture, str(model))
    with h5py.File(fixture) as reference:
        scalar_density = np.asfortranarray(reference["/DENSITY_SCALAR"])
        spin_density = np.asfortranarray(reference["/DENSITY_Z"])

    energy, scalar_potential, spin_potential = integrator.eval_exc_vxc(
        scalar_density, spin_density
    )

    assert np.isfinite(energy)
    assert np.isfinite(scalar_potential).all()
    assert np.isfinite(spin_potential).all()
    assert scalar_potential.shape == (integrator.nbf, integrator.nbf)
    assert spin_potential.shape == (integrator.nbf, integrator.nbf)


@requires_hdf5
def test_density_validation_rejects_wrong_shape() -> None:
    fixture = REFERENCE_DATA / "skala_he_def2qzvp_lda_uks.hdf5"
    integrator = build_integrator(fixture)
    wrong_shape = np.zeros((integrator.nbf, integrator.nbf - 1), order="F")
    density = np.zeros((integrator.nbf, integrator.nbf), order="F")

    # The integrator rejects the shape (collectively under MPI), not the binding.
    with pytest.raises(skalaxc.SkalaXCError, match="nbf"):
        integrator.eval_exc_vxc(wrong_shape, density)
    with pytest.raises(skalaxc.SkalaXCError, match="nbf"):
        integrator.eval_exc_vxc(density, wrong_shape)
    with pytest.raises(skalaxc.SkalaXCError, match="nbf|gradient"):
        integrator.eval_exc_grad(wrong_shape, density)
    with pytest.raises(skalaxc.SkalaXCError, match="nbf|gradient"):
        integrator.eval_exc_grad(density, wrong_shape)


@requires_hdf5
def test_open_shell_density_has_an_odd_spin_potential() -> None:
    fixture = REFERENCE_DATA / "skala_he_def2qzvp_lda_uks.hdf5"
    integrator = build_integrator(fixture)
    with h5py.File(fixture) as reference:
        scalar_density = np.asfortranarray(reference["/DENSITY_SCALAR"])
    # The reference fixtures are closed shell; polarize the density by hand.
    spin_density = np.asfortranarray(0.2 * scalar_density)

    energy, _, spin_potential = integrator.eval_exc_vxc(scalar_density, spin_density)
    flipped_energy, _, flipped_spin_potential = integrator.eval_exc_vxc(
        scalar_density, -spin_density
    )

    assert np.abs(spin_potential).max() > 1e-4
    assert flipped_energy == pytest.approx(energy, rel=1e-10)
    np.testing.assert_allclose(flipped_spin_potential, -spin_potential, atol=1e-10)


@requires_hdf5
def test_reset_diagnostics_clears_evaluation_counters() -> None:
    fixture = REFERENCE_DATA / "skala_he_def2qzvp_lda_uks.hdf5"
    integrator = build_integrator(fixture)
    with h5py.File(fixture) as reference:
        density = np.asfortranarray(reference["/DENSITY_SCALAR"])
    integrator.eval_exc_vxc(density, np.zeros_like(density, order="F"))
    before = integrator.diagnostics()
    assert before.exc_vxc_calls == 1
    assert before.domains > 0
    assert before.model_batches > 0

    integrator.reset_diagnostics()

    # Evaluation counters are cleared; setup topology such as points persists.
    after = integrator.diagnostics()
    assert after.exc_vxc_calls == 0
    assert after.domains == 0
    assert after.model_batches == 0
    assert after.points == before.points


@requires_hdf5
def test_diagnostics_expose_every_field_of_the_native_snapshot() -> None:
    fixture = REFERENCE_DATA / "skala_he_def2qzvp_lda_uks.hdf5"
    integrator = build_integrator(fixture)
    diagnostics = integrator.diagnostics()
    for name in (
        "configured_model_batches",
        "task_points_min",
        "task_points_max",
        "task_basis_min",
        "task_basis_max",
        "model_batch_points_min",
        "model_batch_points_max",
        "max_domains_per_model_batch",
    ):
        assert isinstance(getattr(diagnostics, name), int)


def test_molecule_and_basis_use_python_sequence_indexing() -> None:
    molecule = skalaxc.Molecule()
    for atomic_number in (1, 2, 3):
        molecule.append(skalaxc.Atom(atomic_number, 0.1 * atomic_number, 0.0, 0.0))
    numbers = [molecule[index].atomic_number for index in range(len(molecule))]
    assert numbers == [1, 2, 3]
    for offset in range(1, len(molecule) + 1):
        assert molecule[-offset].atomic_number == numbers[-offset]
    molecule[-1] = skalaxc.Atom(4, 0.0, 0.0, 0.0)
    molecule[-3] = skalaxc.Atom(5, 0.0, 0.0, 0.0)
    assert [molecule[index].atomic_number for index in range(3)] == [5, 2, 4]
    for bad in (3, -4):
        with pytest.raises(IndexError):
            molecule[bad]
        with pytest.raises(IndexError):
            molecule[bad] = skalaxc.Atom(1, 0.0, 0.0, 0.0)

    basis = skalaxc.BasisSet()
    for angular_momentum in (0, 1, 2):
        basis.append(
            skalaxc.Shell(angular_momentum, True, [1.0], [1.0], [0.0, 0.0, 0.0])
        )
    moments = [basis[index].angular_momentum for index in range(len(basis))]
    assert moments == [0, 1, 2]
    for offset in range(1, len(basis) + 1):
        assert basis[-offset].angular_momentum == moments[-offset]
    first = basis[0]
    basis[-1] = first
    assert basis[len(basis) - 1].angular_momentum == first.angular_momentum
    for bad in (len(basis), -len(basis) - 1):
        with pytest.raises(IndexError):
            basis[bad]
        with pytest.raises(IndexError):
            basis[bad] = first


@requires_hdf5
def test_empty_model_path_variable_falls_back_to_the_package_models() -> None:
    fixture = REFERENCE_DATA / "skala_he_def2qzvp_lda_uks.hdf5"
    # Loading the model is what reads the variable, so build an integrator. The
    # helper creates the runtime environment the way this build requires.
    code = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import skalaxc\n"
        "from test_integration import build_integrator\n"
        f"build_integrator(__import__('pathlib').Path({str(fixture)!r}))\n"
        "assert os.environ['SKALAXC_MODEL_PATH'] == str(skalaxc.MODEL_DIR)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **{
                key: value
                for key, value in os.environ.items()
                # A child started under mpiexec must not join the parent's job.
                if not key.startswith(("OMPI_", "PMIX_", "PMI_"))
            },
            "SKALAXC_MODEL_PATH": "",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@requires_hdf5
def test_density_inputs_are_coerced_to_float64_fortran_order() -> None:
    fixture = REFERENCE_DATA / "skala_he_def2qzvp_lda_uks.hdf5"
    integrator = build_integrator(fixture)
    with h5py.File(fixture) as reference:
        scalar_values = np.array(
            reference["/DENSITY_SCALAR"], dtype=np.float32, order="C"
        )
        spin_values = np.array(reference["/DENSITY_Z"], dtype=np.float32, order="C")

    scalar_strided_storage = np.empty(
        (2 * integrator.nbf, 2 * integrator.nbf), dtype=np.float32
    )
    spin_strided_storage = np.empty_like(scalar_strided_storage)
    scalar_strided = scalar_strided_storage[::2, ::2]
    spin_strided = spin_strided_storage[::2, ::2]
    scalar_strided[...] = scalar_values
    spin_strided[...] = spin_values

    scalar_read_only = scalar_values.copy()
    spin_read_only = spin_values.copy()
    scalar_read_only.flags.writeable = False
    spin_read_only.flags.writeable = False

    assert scalar_values.flags.c_contiguous
    assert not scalar_values.flags.f_contiguous
    assert not scalar_strided.flags.c_contiguous
    assert not scalar_strided.flags.f_contiguous
    assert not scalar_read_only.flags.writeable

    inputs = [
        (scalar_values, spin_values),
        (scalar_strided, spin_strided),
        (scalar_read_only, spin_read_only),
    ]
    for scalar_density, spin_density in inputs:
        expected = integrator.eval_exc_vxc(
            np.asfortranarray(scalar_density, dtype=np.float64),
            np.asfortranarray(spin_density, dtype=np.float64),
        )
        actual = integrator.eval_exc_vxc(scalar_density, spin_density)

        assert actual[0] == expected[0]
        np.testing.assert_allclose(actual[1], expected[1], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(actual[2], expected[2], rtol=0.0, atol=1e-14)
        assert actual[1].dtype == np.float64
        assert actual[2].dtype == np.float64
        assert actual[1].flags.f_contiguous
        assert actual[2].flags.f_contiguous


@requires_hdf5
def test_gradient_is_atom_major_and_tracks_diagnostics() -> None:
    # Copy of GauXC's tests/ref_data/h2o2_def2-tzvp.hdf5 (commit 554bef7).
    fixture = REFERENCE_DATA / "h2o2_def2-tzvp.hdf5"
    integrator = build_integrator(fixture, "TPSS")
    with h5py.File(fixture) as reference:
        scalar_density = np.asfortranarray(reference["/DENSITY"])
    spin_density = np.zeros_like(scalar_density, order="F")

    gradient = integrator.eval_exc_grad(scalar_density, spin_density)

    assert gradient.shape == (integrator.natoms, 3)
    assert gradient.dtype == np.float64
    assert gradient.flags.c_contiguous
    assert np.isfinite(gradient).all()
    assert np.linalg.norm(gradient) > 1e-3
    assert np.abs(gradient.sum(axis=0)).max() < 1e-10
    diagnostics = integrator.diagnostics()
    assert diagnostics.exc_gradient_calls == 1
    assert (
        diagnostics.timing(skalaxc.TimingMetric.TOTAL_EXC_GRADIENT).status
        == skalaxc.TimingStatus.COMPLETE
    )
