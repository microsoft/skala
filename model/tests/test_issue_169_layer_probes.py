# SPDX-License-Identifier: MIT

"""Isolated FP32 forward and input-gradient probes for issue #169.

Both runners use the same frozen inputs, incoming gradients and layer state.
The radial-basis probe starts at the squared distances passed to the layer,
not the grid coordinates, so it excludes the upstream geometry calculation.
The fixture also contains the canonical FP64 output and input gradient obtained
by promoting those FP32 operands. Refresh it from the repository root with:

    (cd skala && pixi run --locked --manifest-path ../pixi.toml -e issue-169-linux \
        python -m tests.data.generate_issue_169_layer_probes)

The fixture is tracked with Git LFS. The per-layer NPZ artifacts contain the full
FP32 output and input gradient for each of four calls (leading axis). Reported
ULPs are distances from the FP64 reference rounded to the nearest FP32 value;
absolute and relative L2 errors use the unrounded FP64 reference.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from skala_model.layers import ScaledSigmoid
from skala_model.model import ExpRadialScaleModel
from torch import nn

FIXTURE = (
    Path(__file__).resolve().parents[2] / "skala/tests/data/issue_169_layer_probes.h5"
)


def _fp32_rank(value: NDArray[np.float32]) -> NDArray[np.int64]:
    """Monotonic FP32 bit ranks with negative and positive zero at the same rank."""
    bits = value.view(np.int32).astype(np.int64)
    return np.where(bits < 0, -(bits + 2**31), bits)


@pytest.mark.parametrize(
    "name",
    ["linear", "scaled_sigmoid", "radial_basis"],
    ids=["second-linear", "scaled-sigmoid", "radial-basis"],
)
def test_isolated_layer(name: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Hold both the activation and the incoming gradient fixed across platforms."""
    with h5py.File(FIXTURE) as archive:
        group = archive[name]
        x = torch.from_numpy(group["input"][...]).requires_grad_()
        g = torch.from_numpy(group["incoming_gradient"][...])
        assert x.dtype == g.dtype == torch.float32
        assert x.stride() == tuple(group["input"].attrs["stride"])
        assert g.stride() == tuple(group["incoming_gradient"].attrs["stride"])
        layer: nn.Module
        if name == "linear":
            weight = torch.from_numpy(group["weight"][...])
            with torch.random.fork_rng(devices=[]):
                layer = nn.Linear(weight.shape[1], weight.shape[0], dtype=weight.dtype)
            layer.load_state_dict(
                {"weight": weight, "bias": torch.from_numpy(group["bias"][...])}
            )
        elif name == "radial_basis":
            temps = torch.from_numpy(group["temps"][...])
            layer = ExpRadialScaleModel(embedding_size=temps.numel()).to(temps)
            layer.load_state_dict({"temps": temps})
        else:
            layer = ScaledSigmoid(scale=float(group.attrs["scale"]))
        reference = {
            key: group[f"reference_{key}"][...] for key in ("output", "input_gradient")
        }

    layer.eval()
    runs: dict[str, list[NDArray[np.float32]]] = {"output": [], "input_gradient": []}
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for _ in range(4):
            y = layer(x)
            (dx,) = torch.autograd.grad(y, x, grad_outputs=g)
            runs["output"].append(y.detach().numpy().copy())
            runs["input_gradient"].append(dx.detach().numpy().copy())
    finally:
        torch.set_num_threads(previous_threads)

    outputs = {key: np.stack(values) for key, values in runs.items()}
    path = tmp_path_factory.getbasetemp() / f"isolated_{name}.npz"
    np.savez_compressed(path, allow_pickle=False, **outputs)
    for key, values in outputs.items():
        ref = reference[key]
        assert ref.dtype == np.float64 and np.isfinite(ref).all()
        assert values.dtype == np.float32 and values.shape[1:] == ref.shape
        assert np.isfinite(values).all()
        ref_norm = np.linalg.norm(ref.ravel())
        assert ref_norm > 0
        ref_rank = _fp32_rank(ref.astype(np.float32))
        for run, value in enumerate(values, 1):
            error = value - ref
            rel_l2 = np.linalg.norm(error.ravel()) / ref_norm
            ulps = np.abs(_fp32_rank(value) - ref_rank)
            absolute = np.abs(error)
            worst = absolute.argmax()
            print(
                f"{name} {key} run {run}: max_abs={absolute.flat[worst]:.9g} "
                f"relative_L2={rel_l2:.9g} max_ULP={ulps.max()} "
                f"ULP_at_max_abs={ulps.flat[worst]}"
            )
            assert value.tobytes() == values[0].tobytes(), (
                f"{name} {key} changed on run {run}"
            )
