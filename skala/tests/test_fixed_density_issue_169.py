# SPDX-License-Identifier: MIT

"""Fixed-density UKS bitwise reproducibility test for issue #169.

On the matching platform, choose ``issue-169-linux`` or ``issue-169-arm``:

    pixi install --locked -e issue-169-linux
    pixi run -e issue-169-linux pytest -s skala/tests/test_fixed_density_issue_169.py

The standard functional loader downloads and caches the verified CPU rev1 checkpoint.
Substitute ``issue-169-arm`` on macOS arm64. The original source was commit
``4f3f072b820183d4c77b47bcea6df9736655d12a``; this uses the current checkout.
Both environments pin Python, NumPy, CPU PyTorch and PySCF to the same versions;
the platform-specific binaries and numerical libraries can still differ.
Four consecutive UKS evaluations must produce bitwise-identical potentials.
This checks repeatability within one process, not agreement between platforms.

The model-only test replays the inputs captured at the first helium UKS call to
``TracedFunctional.get_exc`` in the locked Linux environment. Both platforms read
the same fixture. Each writes ``model_outputs.npz`` in the pytest temporary
directory: ``energy`` and each ``dE_d<feature>`` have evaluation as their first
axis (index 0 is the first call). Integer layout inputs have no gradient.

The fresh FP32 and FP64 traces write ``model_outputs_fp32.npz`` and
``model_outputs_fp64.npz`` with the same layout. Regenerate either CPU trace with
``pixi run --locked -e dev python skala/tests/data/generate_issue_169_trace.py
--precision fp32`` (or ``fp64``). The generator strictly loads rev1 weights
and verifies the serialized trace against the eager energy and gradients.
If regenerating a fixture, update its pinned SHA-256 below.

The eager FP32 test also writes ``model_outputs_eager.npz`` and ``eager_layers.h5``.
The eager FP64 test writes ``model_outputs_eager_fp64.npz`` and ``eager_layers_fp64.h5``
after promoting the same loaded weights to FP64, without tracing.
For each evaluation, ``run_01/forward/<layer>`` stores the full layer output and
``run_01/backward/<layer>`` its energy gradient; likewise for runs 02 through 04.
Keys follow execution order within each group. Compare the same keys on each
platform; SHA-256 attributes identify bitwise changes before reading large arrays.
These are model-layer boundaries, not individual PyTorch primitive operations.

The precision comparison uses fresh FP32, radial-only FP64, and full FP64 traces
of the same rev1 weights. The radial-only variant casts its output back to FP32;
the full FP64 variant keeps the entire model in double precision. For each trace, four calls
record the isolated radial outputs, frozen-feature energies and derivatives, and
the full helium UKS potential. The Linux workflow also runs these cases on macOS ARM
and publishes the same-commit comparison in the ARM job summary. It measures the
gap without assuming that changing precision improves agreement.
"""

import gzip
import io
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from skala.features import Feature
from skala.functional import ExcFunctionalBase, load_functional
from skala.functional.load import TracedFunctional
from skala.pyscf.grids import SkalaGrids
from skala.pyscf.numint import SkalaNumInt

from pyscf import gto

EVALUATIONS = 4
CONTROL_HASHES = {
    "fp32": "6a843e729e80f7a8204bef8604a2a017837b9e71849526574c9a340c0ff3f0f0",
    "fp64": "c0d7edac179154f900ddf30099b3f1cb6fdb71d326ae2ccd34020645e22fc699",
    "radial_fp64": "43efcb7ac45a0b341b5248539ce31446e5230a3b06b46e4309c1f771542be7d4",
}


@contextmanager
def _single_threaded_float64() -> Iterator[None]:
    previous_dtype = torch.get_default_dtype()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        yield
    finally:
        torch.set_default_dtype(previous_dtype)
        torch.set_num_threads(previous_threads)


def test_fixed_density_uks_reproducibility() -> None:
    """Compare all UKS potential bits across identical evaluations."""
    functional = load_functional("skala-1.1", device=torch.device("cpu"))
    assert isinstance(functional, TracedFunctional)
    _, potentials = _fixed_density_uks_runs(functional)
    reference = potentials[0]
    for run, potential in enumerate(potentials[1:], start=2):
        assert potential.tobytes() == reference.tobytes(), (
            f"UKS potential from run {run} is not bitwise identical to run 1; "
            f"max absolute difference: {np.max(np.abs(potential - reference))!r}"
        )


def _fixed_density_uks_runs(
    functional: TracedFunctional,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    with _single_threaded_float64():
        density = np.array(
            [
                [
                    0.3516134212905759,
                    0.2633856993431251,
                    0.25819583334621626,
                    0.2984172948222599,
                    0.27506289783617005,
                ],
                [
                    0.2633856993431251,
                    0.40740448075734625,
                    0.25300596734930736,
                    0.3542083542890303,
                    0.23743636935858076,
                ],
                [
                    0.25819583334621626,
                    0.25300596734930736,
                    0.29971476132148717,
                    0.22316423786708137,
                    0.20499970687790034,
                ],
                [
                    0.2984172948222599,
                    0.3542083542890303,
                    0.22316423786708137,
                    0.3503159547913487,
                    0.2672780988408067,
                ],
                [
                    0.27506289783617005,
                    0.23743636935858076,
                    0.20499970687790034,
                    0.2672780988408067,
                    0.256898366846989,
                ],
            ],
            dtype=np.float64,
        )
        perm = [0, 1, 4, 2, 3]
        density = density[np.ix_(perm, perm)]
        mol = gto.M(atom="He 0 0 0", basis="def2-svp", unit="Bohr", verbose=0)
        grids = SkalaGrids(mol)
        grids.level = 3
        grids.build()
        assert grids.weights is not None
        assert len(grids.weights) == 7936
        assert abs(np.einsum("ij,ji", density, mol.intor("int1e_ovlp")) - 2) < 1e-14

        ni = SkalaNumInt(functional, device=torch.device("cpu"))
        spin_density = np.array([0.7 * density, 0.3 * density])
        energies = []
        potentials: list[NDArray[np.float64]] = []
        for run in range(EVALUATIONS):
            _, energy_uks, potential_uks = ni.nr_uks(mol, grids, None, spin_density)
            assert np.isfinite(energy_uks) and np.isfinite(potential_uks).all()
            energies.append(energy_uks)
            potentials.append(potential_uks.copy())
            print(
                f"UKS run {run + 1}: energy={energy_uks!r}, "
                f"v_alpha[4,4]={potential_uks[0, 4, 4]!r}, "
                f"v_beta[0,0]={potential_uks[1, 0, 0]!r}"
            )
        return np.asarray(energies), np.stack(potentials)


def test_fixed_features_model_reproducibility(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Replay frozen helium inputs and record the energy and all floating-input gradients."""
    with _single_threaded_float64():
        functional = load_functional("skala-1.1-rev1", device=torch.device("cpu"))
        assert isinstance(functional, TracedFunctional)
        _replay_fixed_features(
            functional, tmp_path_factory.getbasetemp() / "model_outputs.npz"
        )


def test_fixed_features_fp64_trace_reproducibility(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Replay the same inputs through the shared, retraced FP64 CPU model."""
    with _single_threaded_float64():
        functional = _load_control_trace("fp64")
        assert all(
            tensor.dtype == torch.float64
            for tensor in functional.state_dict().values()
            if tensor.is_floating_point()
        )
        _replay_fixed_features(
            functional, tmp_path_factory.getbasetemp() / "model_outputs_fp64.npz"
        )


def _load_control_trace(precision: str) -> TracedFunctional:
    trace = Path(__file__).with_name("data") / f"issue_169_cpu_{precision}.fun.gz"
    return TracedFunctional.load(
        io.BytesIO(gzip.decompress(trace.read_bytes())),
        device=torch.device("cpu"),
        expected_hash=CONTROL_HASHES[precision],
    )


def test_fixed_features_fp32_trace_reproducibility(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Replay the fresh native-precision trace of the same eager implementation."""
    with _single_threaded_float64():
        functional = _load_control_trace("fp32")
        assert all(p.dtype == torch.float32 for p in functional.parameters())
        _replay_fixed_features(
            functional, tmp_path_factory.getbasetemp() / "model_outputs_fp32.npz"
        )


def test_fixed_features_fp32_eager_reproducibility(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Replay the untraced FP32 model and retain layer outputs and gradients."""
    _replay_eager(tmp_path_factory.getbasetemp(), fp64=False)


def test_fixed_features_fp64_eager_reproducibility(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Replay the untraced FP64 model and retain layer outputs and gradients."""
    _replay_eager(tmp_path_factory.getbasetemp(), fp64=True)


def _replay_eager(root: Path, *, fp64: bool) -> None:
    import h5py

    from .data.generate_issue_169_trace import eager_rev1
    from .issue_169_layers import EagerLayerRecorder

    pytest.importorskip(
        "skala_model", reason="eager replay requires the model-definition package"
    )
    suffix = "_fp64" if fp64 else ""
    with (
        _single_threaded_float64(),
        h5py.File(root / f"eager_layers{suffix}.h5", "w") as archive,
    ):
        published = load_functional("skala-1.1-rev1", device=torch.device("cpu"))
        assert isinstance(published, TracedFunctional)
        eager = eager_rev1(published)
        if fp64:
            eager.double()
            assert all(
                t.dtype == torch.float64
                for t in eager.state_dict().values()
                if t.is_floating_point()
            )
        recorder = EagerLayerRecorder(eager, archive)
        _replay_fixed_features(
            eager, root / f"model_outputs_eager{suffix}.npz", recorder.record
        )
        assert not recorder.changed, (
            f"Eager layer differences from run 1: {recorder.changed}"
        )


@pytest.mark.parametrize("precision", ["fp32", "radial_fp64", "fp64"])
def test_radial_precision_comparison(
    precision: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Export matched cold and repeat evaluations for the ARM/x86 comparison."""
    import h5py

    with _single_threaded_float64():
        functional = _load_control_trace(precision)
        model_dtype = torch.float64 if precision == "fp64" else torch.float32
        assert all(p.dtype == model_dtype for p in functional.parameters())
        radial = functional._traced_model.radial_basis
        with h5py.File(
            Path(__file__).with_name("data") / "issue_169_layer_probes.h5"
        ) as probes:
            probe = probes["radial_basis"]
            x = torch.from_numpy(probe["input"][...]).to(model_dtype).requires_grad_()
            g = torch.from_numpy(probe["incoming_gradient"][...]).to(model_dtype)
            ref = torch.from_numpy(probe["reference_output"][...]).float()
            (temps,) = radial.buffers()
            dtype = torch.float32 if precision == "fp32" else torch.float64
            torch.testing.assert_close(
                temps, torch.from_numpy(probe["temps"][...]).to(dtype), rtol=0, atol=0
            )

        radial_outputs: list[torch.Tensor] = []
        radial_gradients: list[torch.Tensor] = []
        for _ in range(EVALUATIONS):
            y = radial(x)
            assert y.dtype == model_dtype
            (dx,) = torch.autograd.grad(y, x, g)
            radial_outputs.append(y.detach())
            radial_gradients.append(dx)
        if precision == "radial_fp64":
            torch.testing.assert_close(
                y, ref, rtol=torch.finfo(y.dtype).eps, atol=torch.finfo(y.dtype).tiny
            )

        # Fresh loads keep each path's first evaluation independent of the other probes.
        outputs = _collect_fixed_features(_load_control_trace(precision))
    energies, potentials = _fixed_density_uks_runs(_load_control_trace(precision))
    assert potentials.shape == (EVALUATIONS, 2, 5, 5)
    assert energies.shape == (EVALUATIONS,)
    assert all(np.isfinite(v).all() for v in outputs.values())
    radial_y, radial_dx = torch.stack(radial_outputs), torch.stack(radial_gradients)
    assert torch.isfinite(radial_y).all() and torch.isfinite(radial_dx).all()
    np.savez_compressed(
        tmp_path_factory.getbasetemp() / f"ab_{precision}.npz",
        allow_pickle=False,
        uks_energy=energies,
        uks_potential=potentials,
        radial_output=radial_y.numpy(),
        radial_input_gradient=radial_dx.numpy(),
        **outputs,
    )


def _collect_fixed_features(
    functional: ExcFunctionalBase,
    record: Callable[[int], AbstractContextManager[None]] | None = None,
) -> dict[str, NDArray[np.float64]]:
    fixture = Path(__file__).with_name("data") / "issue_169_helium_features.npz"
    with np.load(fixture, allow_pickle=False) as archive:
        features = {
            Feature(key): torch.from_numpy(archive[key]) for key in archive.files
        }
    assert set(features) == set(functional.features)
    inputs = {
        key: value.requires_grad_()
        for key, value in features.items()
        if value.is_floating_point()
    }
    runs: dict[str, list[torch.Tensor]] = {"energy": []}
    for run in range(1, EVALUATIONS + 1):
        with record(run) if record is not None else nullcontext():
            energy = functional.get_exc(features)
            gradients = torch.autograd.grad(energy, tuple(inputs.values()))
        runs["energy"].append(energy.detach().clone())
        for key, gradient in zip(inputs, gradients, strict=True):
            runs.setdefault(f"dE_d{key}", []).append(gradient.detach().clone())

    return {key: torch.stack(values).numpy() for key, values in runs.items()}


def _replay_fixed_features(
    functional: ExcFunctionalBase,
    output_path: Path,
    record: Callable[[int], AbstractContextManager[None]] | None = None,
) -> None:
    outputs = _collect_fixed_features(functional, record)
    np.savez_compressed(output_path, allow_pickle=False, **outputs)
    print(f"Saved {EVALUATIONS} model evaluations to {output_path}")
    assert all(np.isfinite(values).all() for values in outputs.values())
    mismatches = {}
    for run, energy_value in enumerate(outputs["energy"]):
        changed = [
            key
            for key, values in outputs.items()
            if values[run].tobytes() != values[0].tobytes()
        ]
        if changed:
            mismatches[run + 1] = changed
        print(
            f"Model run {run + 1}: energy={energy_value.item()!r}, changed vs run 1: {changed}"
        )
    assert not mismatches, (
        f"Outputs differing bitwise from the first evaluation: {mismatches}"
    )
