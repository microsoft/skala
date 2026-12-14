# SPDX-License-Identifier: MIT

"""Export the fixed-input forward and backward results used by the platform contract."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from model.tests.compare_platform_outputs import (
    BACKWARD_ATOL,
    EVALUATIONS,
    FORWARD_ATOL,
    LIBXC_CODES,
    PLATFORMS,
    PRECISIONS,
    SMALL_GRADIENT_ATOLS,
    compare,
    expected_shapes,
    load_features,
    load_outputs,
    reference_shapes,
)
from model.tests.generate_contract_inputs import write_helium_features
from skala.features import Feature, FeatureMap
from skala.functional import TracedFunctional, resolve_functional_artifact
from skala_model import convert_functional_to_fp64

contract_export = pytest.mark.skipif(
    "SKALA_CONTRACT_DEVICE" not in os.environ,
    reason="set SKALA_CONTRACT_DEVICE=cpu or cuda to run the platform exports",
)


@pytest.fixture(scope="session")
def contract_inputs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """CI always reads the x86 artifact; standalone local tests can generate it."""
    if "SKALA_CONTRACT_INPUTS" in os.environ:
        return Path(os.environ["SKALA_CONTRACT_INPUTS"])
    path = tmp_path_factory.mktemp("inputs") / "helium_features.json"
    write_helium_features(path)
    return path


@contract_export
@pytest.mark.parametrize("precision", PRECISIONS)
def test_published_model_outputs(
    precision: str, tmp_path_factory: pytest.TempPathFactory, contract_inputs: Path
) -> None:
    """Export call one and three subsequent calls on one persistent trace instance."""
    device = torch.device(os.environ["SKALA_CONTRACT_DEVICE"])
    artifact = resolve_functional_artifact("skala-1.1-rev1", device=device)
    assert artifact.expected_hash is not None, (
        "Contract requires the pinned published checkpoint"
    )
    published = artifact.load(device).eval()
    features = {
        Feature(key): torch.from_numpy(value).to(device)
        for key, value in load_features(contract_inputs).items()
    }
    assert set(features) == set(published.features)
    model = (
        published if precision == "native" else convert_functional_to_fp64(published)
    )
    expected_dtype = torch.float32 if precision == "native" else torch.float64
    assert all(p.dtype == expected_dtype for p in model.parameters())
    inputs = {
        k: v.requires_grad_() for k, v in features.items() if v.is_floating_point()
    }
    runs = [_evaluate(model, features, inputs) for _ in range(EVALUATIONS)]
    path = tmp_path_factory.getbasetemp() / f"outputs_{precision}.npz"
    np.savez_compressed(
        path,
        allow_pickle=False,
        **{k: torch.stack([run[k] for run in runs]).numpy() for k in runs[0]},
    )
    load_outputs(path, expected_shapes(contract_inputs))


def _evaluate(
    model: TracedFunctional | torch.jit.ScriptModule,
    features: FeatureMap,
    inputs: FeatureMap,
) -> dict[str, torch.Tensor]:
    energy = model.get_exc(features)
    gradients = torch.autograd.grad(energy, tuple(inputs.values()))
    with torch.no_grad():
        density = model.get_exc_density(features)
        torch.testing.assert_close(
            torch.dot(density, features[Feature.GRID_WEIGHTS]),
            energy,
            rtol=0,
            atol=FORWARD_ATOL,
        )
    tensors = {
        "energy": energy,
        "energy_density": density,
        **{f"dE_d{k}": g for k, g in zip(inputs, gradients, strict=True)},
    }
    return {k: t.detach().cpu() for k, t in tensors.items()}


@contract_export
@pytest.mark.parametrize("name", LIBXC_CODES)
def test_traditional_reference(
    name: str, contract_inputs: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Evaluate spin-polarized LibXC on the runner device, using Cartesian feature derivatives."""
    cuda = torch.device(os.environ["SKALA_CONTRACT_DEVICE"]).type == "cuda"
    code = LIBXC_CODES[name]
    if cuda:
        import cupy as xp
        from gpu4pyscf.dft import libxc, numint

        ni = numint.NumInt()
        # GPU4PySCF otherwise falls back to CPU if any constituent is unavailable.
        components = ni._init_xcfuns(code, 1, ni.omega)
        assert components and all(xc.on_gpu for xc, _ in components), (
            f"{code} requires CUDA LibXC"
        )
    else:
        import numpy as xp
        from pyscf.dft import libxc, numint

        ni = numint.NumInt()
    print(f"{code}: LibXC {libxc.__version__}, backend={numint.__name__}")
    features = load_features(contract_inputs)
    parts = [features["density"][:, None, :]]
    if name in ("pbe", "tpss"):
        parts.append(features["grad"])
    if name == "tpss":
        parts.append(features["kin"][:, None, :])
    rho = xp.asarray(np.concatenate(parts, axis=1))
    weights = xp.asarray(features["grid_weights"])
    runs = []
    for _ in range(EVALUATIONS):
        exc, vxc = ni.eval_xc_eff(code, rho, deriv=1, spin=1)[:2]
        # LibXC returns energy per electron and derivatives of energy per volume.
        density = rho[:, 0].sum(axis=0) * exc
        dv = vxc * weights
        values = {
            "energy": xp.dot(density, weights),
            "energy_density": density,
            "dE_ddensity": dv[:, 0],
            "dE_dgrid_weights": density,
        }
        if name in ("pbe", "tpss"):
            values["dE_dgrad"] = dv[:, 1:4]
        if name == "tpss":
            values["dE_dkin"] = dv[:, 4]
        runs.append({k: v.get() if cuda else v for k, v in values.items()})
    path = tmp_path_factory.getbasetemp() / f"outputs_{name}.npz"
    np.savez_compressed(
        path, allow_pickle=False, **{k: np.stack([r[k] for r in runs]) for k in runs[0]}
    )
    load_outputs(path, reference_shapes(expected_shapes(contract_inputs), name))


@pytest.mark.parametrize(
    "key, limit",
    [
        ("energy_density", FORWARD_ATOL),
        ("dE_ddensity", BACKWARD_ATOL),
        *SMALL_GRADIENT_ATOLS.items(),
    ],
)
def test_contract_checks_nonbaseline_pair_and_inclusive_bound(
    tmp_path: Path, contract_inputs: Path, key: str, limit: float
) -> None:
    reference = tmp_path / "model-contract-inputs"
    reference.mkdir()
    shutil.copyfile(contract_inputs, reference / "helium_features.json")
    shapes = expected_shapes(contract_inputs)
    arrays = {name: np.zeros((EVALUATIONS, *shape)) for name, shape in shapes.items()}
    for platform, deviation in zip(
        PLATFORMS, (0.0, limit / 2, -limit / 2), strict=True
    ):
        directory = tmp_path / f"model-contract-{platform}"
        directory.mkdir()
        arrays["energy"].fill(0)
        arrays[key].fill(0)
        for name in LIBXC_CODES:
            np.savez(
                directory / f"outputs_{name}.npz",
                allow_pickle=False,
                **{k: arrays[k] for k in reference_shapes(shapes, name)},
            )
        np.savez(directory / "outputs_native.npz", allow_pickle=False, **arrays)
        arrays["energy"].fill(1)  # Precisions are independent contracts.
        arrays[key][-1].flat[0] = deviation
        np.savez(directory / "outputs_fp64.npz", allow_pickle=False, **arrays)
    assert compare(tmp_path)
    arrays[key][-1].flat[0] = -limit
    np.savez(
        tmp_path / "model-contract-gpu/outputs_fp64.npz", allow_pickle=False, **arrays
    )
    assert not compare(tmp_path)  # Only ARM vs GPU is outside the bound.

    # All platforms drift identically, so only the call-1-versus-later gate can catch it.
    arrays[key][-1].flat[0] = 2 * limit
    for platform in PLATFORMS:
        np.savez(
            tmp_path / f"model-contract-{platform}/outputs_fp64.npz",
            allow_pickle=False,
            **arrays,
        )
    assert not compare(tmp_path)
