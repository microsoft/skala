import pytest

import skalaxc


def test_supported_weight_algorithms() -> None:
    assert skalaxc.XCWeightAlgorithm.BECKE.value == 1
    assert skalaxc.XCWeightAlgorithm.SSF.value == 2
    assert not hasattr(skalaxc.XCWeightAlgorithm, "LKO")


def test_molecule_items_are_independent_values() -> None:
    molecule = skalaxc.Molecule()
    molecule.append(skalaxc.Atom(1, 1.0, 2.0, 3.0))
    atom = molecule[0]
    atom.x = 4.0
    assert molecule[0].x == 1.0

    molecule[0] = atom
    atom.x = 5.0
    assert molecule[0].x == 4.0
    for _ in range(128):
        molecule.append(skalaxc.Atom(2, 0.0, 0.0, 0.0))
    assert (atom.atomic_number, atom.x, atom.y, atom.z) == (1, 5.0, 2.0, 3.0)
    del molecule
    assert atom.x == 5.0


def test_basis_items_are_independent_values() -> None:
    basis = skalaxc.BasisSet()
    basis.append(skalaxc.Shell(0, True, [1.0], [0.5], [0.0, 1.0, 2.0]))
    shell = basis[0]
    basis[0] = skalaxc.Shell(1, True, [2.0], [0.75], [3.0, 4.0, 5.0])
    assert shell.angular_momentum == 0
    assert basis[0].angular_momentum == 1
    for _ in range(128):
        basis.append(shell)
    del basis
    assert shell.nprim == 1
    assert shell.exponents == [1.0]
    assert shell.coefficients == [0.5]
    assert shell.center == [0.0, 1.0, 2.0]


def test_container_index_bounds() -> None:
    molecule = skalaxc.Molecule()
    basis = skalaxc.BasisSet()
    atom = skalaxc.Atom(1, 0.0, 0.0, 0.0)
    shell = skalaxc.Shell(0, True, [1.0], [1.0], [0.0, 0.0, 0.0])
    with pytest.raises(IndexError):
        _ = molecule[0]
    with pytest.raises(IndexError):
        molecule[0] = atom
    with pytest.raises(IndexError):
        _ = basis[0]
    with pytest.raises(IndexError):
        basis[0] = shell
    molecule.append(atom)
    basis.append(shell)
    with pytest.raises(IndexError):
        _ = molecule[1]
    with pytest.raises(IndexError):
        molecule[1] = atom
    with pytest.raises(IndexError):
        _ = basis[1]
    with pytest.raises(IndexError):
        basis[1] = shell


@pytest.mark.parametrize("angular_momentum", [-5, 7, 46340, 1073741824])
def test_shell_rejects_unsupported_angular_momentum(angular_momentum: int) -> None:
    # An out-of-range value would give a negative or overflowing basis size.
    with pytest.raises(skalaxc.SkalaXCError, match="angular momentum"):
        skalaxc.Shell(angular_momentum, True, [1.0], [1.0], [0.0, 0.0, 0.0])


@pytest.mark.parametrize("atomic_number", [0, -1, 119])
def test_atom_rejects_unsupported_atomic_number(atomic_number: int) -> None:
    with pytest.raises(skalaxc.SkalaXCError, match="[Aa]tomic number"):
        skalaxc.Atom(atomic_number, 0.0, 0.0, 0.0)


def test_shell_accepts_every_supported_angular_momentum() -> None:
    for angular_momentum in range(7):
        shell = skalaxc.Shell(angular_momentum, True, [1.0], [1.0], [0.0, 0.0, 0.0])
        assert shell.angular_momentum == angular_momentum
