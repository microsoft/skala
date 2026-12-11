# SPDX-License-Identifier: MIT

"""Fixed-density UKS bitwise reproducibility test for issue #169.

On the matching platform, choose ``issue-169-linux`` or ``issue-169-arm``:

    pixi install --locked -e issue-169-linux
    pixi run -e issue-169-linux pytest -s skala/tests/test_fixed_density_issue_169.py

The standard functional loader downloads and caches the verified CPU rev1 checkpoint.
Substitute ``issue-169-arm`` on macOS arm64. The original source was commit
``4f3f072b820183d4c77b47bcea6df9736655d12a``; this uses the current checkout.
The locked conda builds of PyTorch and PySCF may differ from the reporter's
builds, despite matching package versions.
Ten consecutive UKS evaluations must produce bitwise-identical potentials.
This checks repeatability within one process, not agreement between platforms.
"""

import numpy as np
import torch
from numpy.typing import NDArray
from skala.functional import load_functional
from skala.functional.load import TracedFunctional
from skala.pyscf.grids import SkalaGrids
from skala.pyscf.numint import SkalaNumInt

from pyscf import gto


def test_fixed_density_uks_reproducibility() -> None:
    """Compare all UKS potential bits across ten identical evaluations."""
    previous_dtype = torch.get_default_dtype()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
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

        functional = load_functional("skala-1.1", device=torch.device("cpu"))
        assert isinstance(functional, TracedFunctional)
        ni = SkalaNumInt(functional, device=torch.device("cpu"))
        spin_density = np.array([0.7 * density, 0.3 * density])
        potentials: list[NDArray[np.float64]] = []
        for run in range(10):
            _, energy_uks, potential_uks = ni.nr_uks(mol, grids, None, spin_density)
            assert np.isfinite(energy_uks) and np.isfinite(potential_uks).all()
            potentials.append(potential_uks.copy())
            print(
                f"UKS run {run + 1}: energy={energy_uks!r}, "
                f"v_alpha[4,4]={potential_uks[0, 4, 4]!r}, "
                f"v_beta[0,0]={potential_uks[1, 0, 0]!r}"
            )
        reference = potentials[0]
        for run, potential in enumerate(potentials[1:], start=2):
            assert potential.shape == reference.shape
            assert potential.dtype == reference.dtype
            assert potential.tobytes() == reference.tobytes(), (
                f"UKS potential from run {run} is not bitwise identical to run 1; "
                f"max absolute difference: {np.max(np.abs(potential - reference))!r}"
            )
    finally:
        torch.set_default_dtype(previous_dtype)
        torch.set_num_threads(previous_threads)
