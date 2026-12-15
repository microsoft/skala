# SPDX-License-Identifier: MIT

"""Generate the shared Skala 1.1 helium inputs without evaluating the model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from skala.pyscf.evaluation import FeatureSpec
from skala.pyscf.grids import SkalaGrids
from skala.pyscf.model_chunking import evaluate_model_features
from skala_model import SkalaFunctional

from pyscf import gto


def write_helium_features(path: Path) -> None:
    """Write all nine named tensors, including their dtype and shape, as JSON."""
    mol = gto.M(atom="He 0 0 0", basis="def2-svp", unit="Bohr", verbose=0)
    grids = SkalaGrids(mol)
    grids.level = 3
    grids.build()

    # Fixed density from issue #169, permuted into PySCF AO order.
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
        ]
    )
    order = [0, 1, 4, 2, 3]
    density = density[np.ix_(order, order)]
    assert grids.weights is not None and len(grids.weights) == 7936
    assert abs(np.einsum("ij,ji", density, mol.intor("int1e_ovlp")) - 2) < 1e-14
    spin_density = torch.from_numpy(np.stack((0.7 * density, 0.3 * density)))
    features = evaluate_model_features(
        mol, spin_density, grids, FeatureSpec(SkalaFunctional.features)
    )
    tensors = {}
    for key in SkalaFunctional.features:
        array = features[key].detach().numpy()
        tensors[key] = {
            "dtype": str(array.dtype),
            "shape": array.shape,
            "values": array.tolist() if array.size else [],
        }
    with path.open("w", encoding="utf-8") as file:
        json.dump(tensors, file, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination JSON file")
    torch.set_num_threads(1)
    write_helium_features(parser.parse_args().output)
