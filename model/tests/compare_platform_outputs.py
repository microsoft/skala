# SPDX-License-Identifier: MIT

"""Check the published model's pairwise numerical contract on fixed helium inputs."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FORWARD_ATOL = 1e-5
BACKWARD_ATOL = 1e-4
# For these channels the general backward bound exceeds the entire helium signal.
SMALL_GRADIENT_ATOLS = {
    "dE_dgrid_coords": 1e-7,
    "dE_dgrad": 5e-7,
    "dE_dcoarse_0_atomic_coords": 5e-7,
    "dE_datomic_grid_weights": 2e-6,
}
PLATFORMS = ("x86", "arm", "gpu")
PRECISIONS = ("native", "fp64")
LIBXC_CODES = {
    "lda_pw92": "LDA_X,LDA_C_PW",
    "pbe": "GGA_X_PBE,GGA_C_PBE",
    "tpss": "MGGA_X_TPSS,MGGA_C_TPSS",
}
EVALUATIONS = 4
Outputs = dict[str, NDArray[np.float64]]


def load_features(path: Path) -> dict[str, NDArray[np.float64] | NDArray[np.int64]]:
    """Reconstruct the frozen input tensors, including the empty atomic layout tensor."""
    with path.open(encoding="utf-8") as fixture:
        return {
            name: np.asarray(tensor["values"], dtype=tensor["dtype"]).reshape(
                tensor["shape"]
            )
            for name, tensor in json.load(fixture).items()
        }


def expected_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    """Return the scalar, grid, and floating-input gradient shapes for the fixture."""
    features = load_features(path)
    return {
        "energy": (),
        "energy_density": features["grid_weights"].shape,
        **{
            f"dE_d{name}": value.shape
            for name, value in features.items()
            if np.issubdtype(value.dtype, np.floating)
        },
    }


def load_outputs(path: Path, shapes: dict[str, tuple[int, ...]]) -> Outputs:
    """Read one artifact, rejecting missing, invalid or non-finite results."""
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(shapes):
            raise ValueError(
                f"{path}: unexpected or missing outputs: {set(archive.files) ^ set(shapes)}"
            )
        outputs = dict(archive)
    for name, array in outputs.items():
        if (
            array.dtype != np.float64
            or array.shape != (EVALUATIONS, *shapes[name])
            or not np.isfinite(array).all()
        ):
            raise ValueError(
                f"{path}: {name} must be finite float64 with shape {(EVALUATIONS, *shapes[name])}, "
                f"got {array.dtype} {array.shape}"
            )
    return outputs


def reference_shapes(
    shapes: dict[str, tuple[int, ...]], name: str
) -> dict[str, tuple[int, ...]]:
    keys = ["energy", "energy_density", "dE_ddensity", "dE_dgrid_weights"]
    if name in ("pbe", "tpss"):
        keys.append("dE_dgrad")
    if name == "tpss":
        keys.append("dE_dkin")
    return {key: shapes[key] for key in keys}


def _report(
    title: str,
    columns: dict[str, tuple[Outputs, int | slice, Outputs, int | slice]],
    *,
    gate: bool = True,
) -> bool:
    print(f"\n### {title}: maximum absolute differences\n")
    print("| Output | Limit | " + " | ".join(columns) + " |")
    print("|---|---:|" + "---:|" * len(columns))
    passed = True
    for name in next(iter(columns.values()))[0]:
        limit = (
            SMALL_GRADIENT_ATOLS.get(name, BACKWARD_ATOL)
            if name.startswith("dE_d")
            else FORWARD_ATOL
        )
        cells = []
        for a, i, b, j in columns.values():
            maximum = np.max(np.abs(a[name][i] - b[name][j]))
            if gate and maximum > limit:
                passed = False
                cells.append(f"**FAIL {maximum:.9g}**")
            else:
                cells.append(f"{maximum:.9g}")
        bound = f"{limit:g}" if gate else "n/a"
        print(f"| `{name}` | {bound} | " + " | ".join(cells) + " |")
    return passed


def compare(root: Path) -> bool:
    """Gate repeatability and platform agreement only within each functional and precision."""
    shapes = expected_shapes(root / "model-contract-inputs" / "helium_features.json")
    results = {
        case: {
            p: load_outputs(
                root / f"model-contract-{p}" / f"outputs_{case}.npz",
                reference_shapes(shapes, case) if case in LIBXC_CODES else shapes,
            )
            for p in PLATFORMS
        }
        for case in (*PRECISIONS, *LIBXC_CODES)
    }
    rest = slice(1, None)
    phases = (("call 1", 0), ("calls 2–4", rest))
    passed = True
    print(
        "Skala weights were trained in FP32. Native uses the published FP32 learned path; FP64 denotes upcast arithmetic only."
    )
    for case, runs in results.items():
        title = f"LibXC {case}" if case in LIBXC_CODES else f"Skala {case}"
        passed &= _report(
            f"{title}: call 1 vs each of calls 2–4",
            {p: (v, 0, v, rest) for p, v in runs.items()},
        )
        for label, selection in phases:
            passed &= _report(
                f"{title}: platform pairs, {label}",
                {
                    f"{a} vs {b}": (runs[a], selection, runs[b], selection)
                    for a, b in combinations(PLATFORMS, 2)
                },
            )
    for label, selection in phases:
        _report(
            f"Skala native vs upcast FP64 arithmetic, {label} (informational)",
            {
                p: (results["native"][p], selection, results["fp64"][p], selection)
                for p in PLATFORMS
            },
            gate=False,
        )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifacts", type=Path, help="Parent of the three model-contract-* directories"
    )
    raise SystemExit(0 if compare(parser.parse_args().artifacts) else 1)
