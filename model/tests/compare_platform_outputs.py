# SPDX-License-Identifier: MIT

"""Check the published model's pairwise numerical contract on fixed helium inputs."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FEATURES = Path(__file__).with_name("data") / "helium_features.json"
FORWARD_ATOL = 1e-5
BACKWARD_ATOL = 1e-4
PLATFORMS = ("x86", "arm", "gpu")


def load_features() -> dict[str, NDArray[np.float64] | NDArray[np.int64]]:
    """Reconstruct the frozen input tensors, including the empty atomic layout tensor."""
    with FEATURES.open(encoding="utf-8") as fixture:
        return {
            name: np.asarray(tensor["values"], dtype=tensor["dtype"]).reshape(
                tensor["shape"]
            )
            for name, tensor in json.load(fixture).items()
        }


def expected_shapes() -> dict[str, tuple[int, ...]]:
    """Return the scalar, grid, and floating-input gradient shapes for the fixture."""
    features = load_features()
    return {
        "energy": (),
        "energy_density": features["grid_weights"].shape,
        **{
            f"dE_d{name}": value.shape
            for name, value in features.items()
            if np.issubdtype(value.dtype, np.floating)
        },
    }


def load_outputs(path: Path) -> dict[str, NDArray[np.float64]]:
    """Read one artifact, rejecting missing, invalid or non-finite results."""
    shapes = expected_shapes()
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(shapes):
            raise ValueError(
                f"{path}: unexpected or missing outputs: {set(archive.files) ^ set(shapes)}"
            )
        outputs = dict(archive)
    for name, array in outputs.items():
        if (
            array.dtype != np.float64
            or array.shape != shapes[name]
            or not np.isfinite(array).all()
        ):
            raise ValueError(
                f"{path}: {name} must be finite float64 with shape {shapes[name]}, "
                f"got {array.dtype} {array.shape}"
            )
    return outputs


def compare(root: Path) -> bool:
    """Report maximum absolute differences for every pair; return whether all pass."""
    results = {
        platform: load_outputs(root / f"model-contract-{platform}" / "outputs.npz")
        for platform in PLATFORMS
    }
    pairs = list(combinations(PLATFORMS, 2))
    print("### Published Skala 1.1 rev1: maximum absolute differences\n")
    print("| Output | Limit | " + " | ".join(f"{a} vs {b}" for a, b in pairs) + " |")
    print("|---|---:|---:|---:|---:|")
    passed = True
    for name in results["x86"]:
        limit = BACKWARD_ATOL if name.startswith("dE_d") else FORWARD_ATOL
        cells = []
        for a, b in pairs:
            maximum = np.max(np.abs(results[a][name] - results[b][name]))
            if maximum > limit:
                passed = False
                cells.append(f"**FAIL {maximum:.9g}**")
            else:
                cells.append(f"{maximum:.9g}")
        print(f"| `{name}` | {limit:g} | " + " | ".join(cells) + " |")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifacts", type=Path, help="Parent of the three model-contract-* directories"
    )
    raise SystemExit(0 if compare(parser.parse_args().artifacts) else 1)
