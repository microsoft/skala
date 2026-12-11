# SPDX-License-Identifier: MIT

"""Opt-in fixed-density diagnostic for issue #169.

On the matching platform, choose ``issue-169-linux`` or ``issue-169-arm``:

    pixi install --locked -e issue-169-linux
    pixi run -e issue-169-linux hf download microsoft/skala-1.1 skala-1.1-rev1.fun \
        --revision 99b5ed87e5f69d9216e1f9e30148b922eaea1241 --local-dir /tmp/skala-169
    SKALA_ISSUE_169_CHECKPOINT=/tmp/skala-169/skala-1.1-rev1.fun \
        pixi run -e issue-169-linux pytest -s skala/tests/test_fixed_density_issue_169.py

Substitute ``issue-169-arm`` on macOS arm64. The original source was commit
``4f3f072b820183d4c77b47bcea6df9736655d12a``; this uses the current checkout.
The locked conda builds of PyTorch and PySCF may differ from the reporter's
builds, despite matching package versions.
The macOS reference is intentionally used on both platforms: the reported
Linux UKS potentials fail the original tolerance. This is a diagnostic, not
evidence that the difference is a defect or that the PyTorch builds match.
"""

import os

import numpy as np
import pytest
import torch
from skala.functional.load import TracedFunctional
from skala.pyscf.grids import SkalaGrids
from skala.pyscf.numint import SkalaNumInt

from pyscf import gto

CHECKPOINT = os.environ.get("SKALA_ISSUE_169_CHECKPOINT")
CHECKPOINT_SHA256 = "7f3e8622e1eb520ccd88a55464c3e359ac4d7e5ccbd1fb77a26afa1e1c20a5cd"


@pytest.mark.skipif(
    not CHECKPOINT, reason="set SKALA_ISSUE_169_CHECKPOINT to run diagnostic"
)
def test_fixed_density_rks_uks() -> None:
    """Compare fixed-density energies and UKS potentials to the reported macOS values."""
    assert CHECKPOINT is not None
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

        functional = TracedFunctional.load(
            CHECKPOINT, device=torch.device("cpu"), expected_hash=CHECKPOINT_SHA256
        )
        ni = SkalaNumInt(functional, device=torch.device("cpu"))
        _, energy_rks, potential_rks = ni.nr_rks(mol, grids, None, density)
        _, energy_uks, potential_uks = ni.nr_uks(
            mol, grids, None, np.array([0.7 * density, 0.3 * density])
        )
        with np.printoptions(precision=17):
            print("RKS", repr(energy_rks), potential_rks)
            print("UKS", repr(energy_uks), potential_uks)
        assert np.isfinite(energy_rks) and np.isfinite(potential_rks).all()
        np.testing.assert_allclose(energy_uks, -0.15455660678784058, atol=5e-11, rtol=0)
        np.testing.assert_allclose(
            [potential_uks[0, 4, 4], potential_uks[1, 0, 0]],
            [-0.10072674710644837, -0.046599950603300556],
            atol=5e-10,
            rtol=1e-8,
        )
    finally:
        torch.set_default_dtype(previous_dtype)
        torch.set_num_threads(previous_threads)
