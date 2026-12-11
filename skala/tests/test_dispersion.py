import numpy as np
import pytest
from dftd3.pyscf import DFTD3Dispersion as StandaloneDFTD3Dispersion
from skala.dispersion import DFTD3Dispersion

from pyscf import gto


def test_dispersion_matches_standalone_backend() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    dispersion = DFTD3Dispersion(mol, "b3lyp")
    energy, gradient, _ = StandaloneDFTD3Dispersion(mol, "b3lyp").kernel()

    assert isinstance(dispersion.get_energy(), float)
    assert dispersion.get_energy() == pytest.approx(energy, abs=1e-14, rel=0)
    np.testing.assert_allclose(dispersion.get_gradient(), gradient, atol=1e-14, rtol=0)


def test_dispersion_reset_uses_new_geometry() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    dispersion = DFTD3Dispersion(mol, "b3lyp")
    original_energy = dispersion.get_energy()
    moved_mol = mol.set_geom_("H 0 0 0; H 0 0 1.4", inplace=False)

    assert dispersion.reset(moved_mol) is dispersion

    energy, gradient, _ = StandaloneDFTD3Dispersion(moved_mol, "b3lyp").kernel()
    assert dispersion.get_energy() != original_energy
    assert dispersion.get_energy() == pytest.approx(energy, abs=1e-14, rel=0)
    np.testing.assert_allclose(dispersion.get_gradient(), gradient, atol=1e-14, rtol=0)
