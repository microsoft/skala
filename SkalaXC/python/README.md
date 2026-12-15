# SkalaXC Python bindings

This package binds the public SkalaXC C++ API directly with nanobind. It does
not route through the C or Fortran wrappers. Density and potential matrices are
CPU NumPy arrays with shape `(nbf, nbf)` and are converted to column-major
`float64` storage. Gradients are returned as atom-major `(natoms, 3)` arrays.
The selected native SkalaXC build may execute internally on the host or CUDA.

## Binary and source packages

The build is package-manager neutral. The selected Python interpreter supplies
Torch, while `SkalaXC_DIR` identifies an exact installed native SkalaXC CMake
package. The binding CMake project never searches for or links Torch itself.
Binary artifacts carry `_skalaxc`, their matching `libskalaxc`, model files,
and native build metadata. They require NumPy and Torch 2.14 or 2.15 from the
target environment. Native packages use Torch 2.14 for CUDA 12 and Torch 2.15
for CPU and CUDA 13. Wheel metadata requires the native build's Torch minor
line; runtime Torch must also match its C++ ABI.

A source build first installs SkalaXC into an isolated prefix using the
`Torch_DIR` and C++ ABI reported by `tools/torch_config.py`, then builds this
directory with `SkalaXC_DIR` set to that prefix's CMake package directory.
This contract is the same for pip, uv, conda, pixi, or another frontend.
Binary recipes also set `SKALAXC_INSTALL_RPATH` while building the native stage:
wheel layouts use `$ORIGIN/../torch/lib`, while conda/pixi layouts use
`$ORIGIN` because `libskalaxc` is installed in the environment's `lib`
directory next to Torch. (The Python extension sets its own RPATH: `$ORIGIN`
for wheels, `$ORIGIN/../../..` for conda.) Multiple relative entries may be
supplied as a CMake list. Packaged binaries must not
retain staging-prefix paths.

## Evaluation

`Molecule.from_hdf5()` and `BasisSet.from_hdf5()` are present when the native
library was built with `SKALAXC_ENABLE_HDF5=ON` (the default), reported as
`skalaxc.HDF5_ENABLED`. HDF5-disabled builds construct molecules and basis sets
through `Atom`, `Shell`, and `append()` instead.

Indexing a `Molecule` or `BasisSet` returns an independent value, which remains
valid after appending elements or deleting the container. Replace an element
explicitly with item assignment; modifying a retrieved atom does not modify
the molecule:

```python
atom = molecule[0]
atom.x = new_x
molecule[0] = atom
basis[0] = replacement_shell
```

```python
import h5py
import numpy as np
import skalaxc

molecule = skalaxc.Molecule.from_hdf5("system.hdf5")
basis = skalaxc.BasisSet.from_hdf5("system.hdf5")
grid = skalaxc.MolGridFactory.create_default(molecule)
runtime = skalaxc.RuntimeEnvironment()
load_balancer = skalaxc.LoadBalancerFactory(
	skalaxc.ExecutionSpace.HOST
).get_instance(runtime, molecule, grid, basis)
weights = skalaxc.MolecularWeightsFactory(
	skalaxc.ExecutionSpace.HOST
).get_instance()
weights.modify_weights(load_balancer)
integrator = skalaxc.XCIntegratorFactory(
	skalaxc.ExecutionSpace.HOST
).get_instance(skalaxc.Functional(skalaxc.TorchScriptModel("PBE")), load_balancer)

with h5py.File("system.hdf5") as handle:
	scalar = np.asfortranarray(handle["/DENSITY_SCALAR"])
	spin = np.asfortranarray(handle["/DENSITY_Z"])

energy, scalar_potential, spin_potential = integrator.eval_exc_vxc(
	scalar, spin
)
gradient = integrator.eval_exc_grad(scalar, spin)
```

The binding releases the Python GIL while `eval_exc_vxc` and `eval_exc_grad`
run. Do not call one `XCIntegrator` instance concurrently from multiple
threads; use one integrator per thread or serialize access to a shared one.

Named models resolve from the packaged `skalaxc.MODEL_DIR` unless
`SKALAXC_MODEL_PATH` is already set. Diagnostics are rank-local and available
through `integrator.diagnostics()` and `integrator.reset_diagnostics()`.

## CUDA and MPI variants

CUDA variants still accept and return CPU NumPy arrays. They expose
`ExecutionSpace.DEVICE` and `DeviceRuntimeSettings` only when the native
SkalaXC package was built with CUDA, and require the runtime Torch CUDA major
compatibility family recorded by that native build. Minor toolkit releases
within one CUDA major family are accepted.

CUDA tests cover LDA/PBE energy, both potential channels, and gradients in both
batching modes. TPSS is tested for energy and potentials; its archived
TensorExpr backward graph has the native backend's documented CUDA gradient
resource limitation. MPI gradient tests use PBE rather than that unsupported
TPSS path.

MPI variants require `mpi4py` and an explicit intracommunicator:

```python
from mpi4py import MPI
import skalaxc

runtime = skalaxc.RuntimeEnvironment(MPI.COMM_SELF)
```

`None`, `MPI.COMM_NULL`, freed communicators, and intercommunicators are
rejected. The communicator is not duplicated or freed by SkalaXC. Python
objects retain it through load balancing and integration, but callers must not
explicitly free it while dependent objects remain alive. All evaluation calls
are collective over that exact communicator.

Run the CUDA+MPI communicator checks from this directory with:

```bash
OMP_NUM_THREADS=4 mpiexec -n 3 python -m pytest -p no:randomly \
	tests/test_cuda.py::test_cuda_uses_mpi_world_with_an_idle_domain_rank -v
OMP_NUM_THREADS=4 mpiexec -n 4 python -m pytest -p no:randomly \
	tests/test_cuda.py::test_cuda_uses_runtime_mpi_subcommunicator -v
```

The first command covers an idle domain rank. The second splits four ranks into
two independent communicators with distinct inputs, detecting accidental
collectives over `MPI.COMM_WORLD`.

Multi-rank pytest launches disable `pytest-randomly`: independent random test
orders can send ranks into different collectives and deadlock. Serial runs
retain randomized coverage.

## Typing

Every package includes `py.typed` and a generated native stub. The stub matches
the selected native build: CPU, CUDA, MPI, and CUDA+MPI packages expose only
their supported `RuntimeEnvironment` constructors. MPI constructors accept
`mpi4py.MPI.Intracomm`; evaluation matrices are typed as two-dimensional NumPy
`float64` arrays. At runtime, nanobind accepts NumPy arrays with other
convertible dtypes or layouts and materializes Fortran-contiguous `float64`
temporaries before evaluation.

Run the common interface fixture and the fixture matching the installed build:

```bash
mypy tests/typing/interface.py tests/typing/cuda_mpi.py
```

The other build fixtures are `cpu.py`, `cuda.py`, and `mpi.py` in the same
directory. Unused-ignore checking ensures each fixture also verifies that
constructors unavailable in that build remain rejected.

## CI coverage

The native Linux host and MPI jobs install this binding against
their tested native installation and run the applicable full suite, including
generated-stub checks. MPI-specific tests run on two ranks. Each job asserts native
feature flags and dependencies before pytest, and reports executed and skipped
tests with `-v -ra`. Single-process runs skip CUDA tests on CPU builds and
multi-rank tests outside their required launch. The host workflow does not
claim CUDA coverage: validate a GPU build with the full package suite and the
three-/four-rank CUDA+MPI commands above on suitable hardware.

The root parity tests are optional in a Python-only checkout: a missing
`skalaxc` installation is reported as a module-level skip. Native parity CI
asserts the binding and backend features before pytest. Root test helpers use
the unique `skalaxc_test_utils` module rather than a second `tests` package, so
root and runtime suites can be collected together.