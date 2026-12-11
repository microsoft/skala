"""Standalone DFT-D3 backend with the Skala dispersion interface."""

from __future__ import annotations

from typing import Self

import numpy as np
from dftd3.pyscf import DFTD3Dispersion as _DFTD3Dispersion

from pyscf import gto
from skala.typing import F64


class DFTD3Dispersion:
    """Provide Skala's energy, gradient, and geometry-reset interface."""

    def __init__(self, mol: gto.Mole, xc: str) -> None:
        """Initialize the standalone dispersion backend.

        Args:
            mol: Molecule used for dispersion evaluation.
            xc: Functional name used to select damping parameters.
        """
        self._backend = _DFTD3Dispersion(mol, xc)

    def get_energy(self) -> float:
        """Return the dispersion energy as a Python scalar."""
        return np.asarray(self._backend.kernel()[0]).item()

    def get_gradient(self) -> np.ndarray[tuple[int, int], F64]:
        """Return the atom-major dispersion nuclear gradient."""
        return np.asarray(self._backend.kernel()[1], dtype=np.float64)

    def reset(self, mol: gto.Mole) -> Self:
        """Reset the backend for a new molecular geometry.

        Args:
            mol: Molecule used for subsequent dispersion evaluations.

        Returns:
            This dispersion object.
        """
        self._backend.reset(mol)
        return self
