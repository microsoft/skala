# SPDX-License-Identifier: MIT

"""Retrace the FP32-trained Skala 1.1 model for double-precision evaluation."""

import io
from collections.abc import Sequence

import torch
from skala.features import Feature, FeatureMap
from skala.functional import TracedFunctional

from skala_model.model import SkalaFunctional


def _restore_rev1(published: TracedFunctional) -> SkalaFunctional:
    # Construct legacy/reconstructable buffers at native precision before promotion.
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            model = SkalaFunctional(lmax=3, num_non_local_layers=3, num_mid_layers=4)
    finally:
        torch.set_default_dtype(previous_dtype)
    model.load_state_dict(dict(published._traced_model.state_dict()), strict=True)
    return model.eval()


def _trace_energy_methods(
    model: SkalaFunctional,
    example: FeatureMap,
    check_examples: Sequence[FeatureMap] = (),
) -> torch.jit.ScriptModule:
    def methods(features: FeatureMap) -> dict[str, tuple[FeatureMap]]:
        return {"get_exc": (features,), "get_exc_density": (features,)}

    with torch.no_grad():
        traced = torch.jit.trace_module(
            model,
            methods(example),
            strict=True,
            check_inputs=[methods(features) for features in check_examples] or None,
        )
    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    buffer.seek(0)
    return torch.jit.load(buffer, map_location=example[Feature.DENSITY].device)


def convert_functional_to_fp64(published: TracedFunctional) -> torch.jit.ScriptModule:
    """Convert a loaded Skala 1.1 rev1 functional to FP64 on its current device.

    The weights were trained in FP32; upcasting changes arithmetic only.
    Calling ``double()`` on the published trace alone leaves FP32 casts in its graph.

    Args:
        published: The loaded Skala 1.1 rev1 functional. It is not modified.

    Returns:
        A fresh FP64 TorchScript module exposing ``get_exc`` and ``get_exc_density``.
        Supply FP64 floating features and integer layout tensors when evaluating it.

    Raises:
        RuntimeError: If the checkpoint state is incompatible or tracing fails.
    """
    device = next(published.parameters()).device
    model = _restore_rev1(published).to(device=device, dtype=torch.float64)
    # Two unequal atomic grids exercise packing and padding without molecular inputs.
    grid = torch.arange(1, 6, device=device, dtype=torch.float64)
    density = torch.stack((0.2 * grid, 0.1 * grid))
    example = {
        Feature.DENSITY: density,
        Feature.GRAD: density[:, None, :].repeat(1, 3, 1) * 0.1,
        Feature.KIN: density.square(),
        Feature.GRID_COORDS: torch.stack((grid, -grid, grid / 2), dim=1),
        Feature.GRID_WEIGHTS: grid / 10,
        Feature.ATOMIC_GRID_WEIGHTS: grid / 5,
        Feature.ATOMIC_GRID_SIZES: torch.tensor([2, 3], device=device),
        Feature.ATOMIC_GRID_SIZE_BOUND_SHAPE: torch.empty(
            (3, 0), device=device, dtype=torch.int64
        ),
        Feature.COARSE_0_ATOMIC_COORDS: torch.zeros(
            (2, 3), device=device, dtype=torch.float64
        ),
    }
    return _trace_energy_methods(model, example)
