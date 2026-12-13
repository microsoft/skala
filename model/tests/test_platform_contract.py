# SPDX-License-Identifier: MIT

"""Export the fixed-input forward and backward results used by the platform contract."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from model.tests.compare_platform_outputs import (
    BACKWARD_ATOL,
    FEATURES,
    FORWARD_ATOL,
    PLATFORMS,
    compare,
    expected_shapes,
    load_outputs,
)
from skala.features import Feature
from skala.functional import resolve_functional_artifact


def test_published_model_outputs(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Evaluate one published device trace and export the complete unrounded arrays."""
    device = torch.device(os.environ.get("SKALA_CONTRACT_DEVICE", "cpu"))
    artifact = resolve_functional_artifact("skala-1.1-rev1", device=device)
    assert artifact.expected_hash is not None, (
        "Contract requires the pinned published checkpoint"
    )
    model = artifact.load(device).eval()
    with np.load(FEATURES, allow_pickle=False) as fixture:
        features = {
            Feature(key): torch.from_numpy(value).to(device)
            for key, value in fixture.items()
        }
    assert set(features) == set(model.features)
    inputs = {
        k: v.requires_grad_() for k, v in features.items() if v.is_floating_point()
    }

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
    path = tmp_path_factory.getbasetemp() / "outputs.npz"
    np.savez_compressed(
        path,
        allow_pickle=False,
        **{k: t.detach().cpu().numpy() for k, t in tensors.items()},
    )
    load_outputs(path)


@pytest.mark.parametrize(
    "key, limit", [("energy_density", FORWARD_ATOL), ("dE_ddensity", BACKWARD_ATOL)]
)
def test_contract_checks_nonbaseline_pair_and_inclusive_bound(
    tmp_path: Path, key: str, limit: float
) -> None:
    arrays = {name: np.zeros(shape) for name, shape in expected_shapes().items()}
    for platform, deviation in zip(
        PLATFORMS, (0.0, limit / 2, -limit / 2), strict=True
    ):
        directory = tmp_path / f"model-contract-{platform}"
        directory.mkdir()
        arrays[key].flat[0] = deviation
        np.savez(directory / "outputs.npz", allow_pickle=False, **arrays)
    assert compare(tmp_path)
    arrays[key].flat[0] = -limit
    np.savez(tmp_path / "model-contract-gpu/outputs.npz", allow_pickle=False, **arrays)
    assert not compare(tmp_path)  # Only ARM vs GPU is outside the bound.
