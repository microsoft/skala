# SPDX-License-Identifier: MIT

"""Compare matching four-call UKS experiments from the x86 and ARM runners."""

import argparse
from pathlib import Path

import numpy as np


def _gaps(x86: Path, arm: Path, precision: str) -> dict[str, tuple[float, float]]:
    filename = f"ab_{precision}.npz"
    gaps = {}
    with (
        np.load(x86 / filename, allow_pickle=False) as left,
        np.load(arm / filename, allow_pickle=False) as right,
    ):
        for key in (
            "radial_output",
            "radial_input_gradient",
            "energy",
            "dE_ddensity",
            "dE_dgrad",
            "dE_dkin",
            "uks_energy",
            "uks_potential",
        ):
            x, y = left[key], right[key]
            if x.shape != y.shape or x.dtype != y.dtype or x.shape[0] != 4:
                raise ValueError(
                    f"{filename}: mismatched or incomplete {key} evaluations"
                )
            delta = np.abs(x.astype(np.float64) - y)
            if not np.isfinite(delta).all():
                raise ValueError(f"{filename}: non-finite difference in {key}")
            gaps[key] = (float(delta[0].max()), float(delta[1:].max()))
            if key == "uks_potential":
                for label, entry in (
                    ("alpha[4,4]", delta[:, 0, 4, 4]),
                    ("beta[0,0]", delta[:, 1, 0, 0]),
                ):
                    gaps[label] = (float(entry[0]), float(entry[1:].max()))
    return gaps


def main() -> None:
    """Print a Markdown table of cross-platform differences, not within-run drift."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("x86", type=Path)
    parser.add_argument("arm", type=Path)
    args = parser.parse_args()
    baseline, mixed, full = (
        _gaps(args.x86, args.arm, precision)
        for precision in ("fp32", "radial_fp64", "fp64")
    )
    print("### Maximum absolute Linux x86 vs macOS ARM differences\n")
    print("| Observable | Calls | FP32 | Radial-only FP64 | Full FP64 |")
    print("|---|---:|---:|---:|---:|")
    for key in baseline:
        for index, calls in enumerate(("1", "2–4")):
            print(
                f"| `{key}` | {calls} | {baseline[key][index]:.6g} "
                f"| {mixed[key][index]:.6g} | {full[key][index]:.6g} |"
            )


if __name__ == "__main__":
    main()
