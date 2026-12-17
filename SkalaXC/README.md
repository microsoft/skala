# SkalaXC

SkalaXC is a standalone C++20 exchange-correlation integration library. It
embeds GauXC's lower-level grid, collocation, and assembly machinery behind
an ABI-isolated public API. An integrator either owns a TorchScript model or
forwards a named conventional functional to GauXC.
GauXC, LibTorch, Eigen, and other implementation types do not cross that API.

This is an additional integration path. The existing [GauXC guide](../gauxc/docs/index.rst),
[LibTorch tutorial](../website/cpp.rst), and [FTorch tutorial](../website/ftorch.rst)
remain available unchanged.

## Standalone CPU source distribution

For an attached `SkalaXC-<version>.tar.gz` release asset, check the adjacent
`.tar.gz.sha256` with `sha256sum --check SkalaXC-*.tar.gz.sha256`, extract
the tarball and follow [INSTALL.md](INSTALL.md). GitHub's automatic source
snapshots are not the standalone distribution.

To build the pair locally on Linux, use a clean checkout, Git, GNU tar and
the native toolchain. From the repository root, first configure **online**
in a fresh directory with default dependency and model downloads:

```bash
pixi run -e native-cpu cmake -S SkalaXC -B SkalaXC/build-source -G Ninja \
  -DSKALAXC_BUILD_FORTRAN=OFF
bash SkalaXC/tools/build-source.sh SkalaXC/build-source dist
```

The builder reads the CMake project version, exports the configured private
Git dependencies, applies the GauXC patch and bundles the verified CPU models.
The downstream build uses installed Libxc 7.x, not ExchCXX's download fallback.
Building the optional test suite also requires Catch2 3.

### Interim manual release (GitHub UI only)

1. In **Actions → SkalaXC**, select a successful run on the intended `main`
   commit. The `native-options (no-fortran)` job checks the checksum, builds
   the extracted archive and runs installed consumers. Download its
   **SkalaXC-source** artifact and unpack the outer ZIP only.
2. The initiator opens a GitHub issue recording the version, commit SHA,
   run and artifact links, and SHA-256 from the checksum file. Require
   explicit approval comments on that exact candidate from **two distinct
   independent reviewers, neither of whom is the initiator**. Stop until both
   approve; a changed commit, run, artifact or digest requires fresh approvals.
3. In **Releases → Draft a new release**, select the approved commit as the
   release target and confirm the version. Attach the exact `.tar.gz` and
   `.tar.gz.sha256` from that artifact, not a rebuild or the outer ZIP.
   Link the approval issue and workflow run, check both assets and publish
   manually. If the artifact expired, start again with a new run and approvals.

## Build and test

Use the existing locked native toolchain from the repository root:

```bash
pixi install --locked -e native-cpu-fortran
pixi run -e native-cpu-fortran cmake -S SkalaXC -B SkalaXC/build -G Ninja \
  -DSKALAXC_BUILD_TESTS=ON -DSKALAXC_BUILD_EXAMPLES=ON \
  -DCMAKE_INSTALL_PREFIX="$PWD/SkalaXC/install"
pixi run -e native-cpu-fortran cmake --build SkalaXC/build --parallel 4
OMP_NUM_THREADS=4 pixi run -e native-cpu-fortran \
  ctest --test-dir SkalaXC/build --output-on-failure
pixi run -e native-cpu-fortran cmake --install SkalaXC/build
```

Alternatively provide CMake 3.25.2+, a C++20 compiler with `std::format` support,
LibTorch, BLAS, HDF5, and
nlohmann_json through your own environment. Eigen, GauXC, and test dependencies
are fetched when unavailable. ExchCXX and IntegratorXX are always built from
source to avoid leaking installed shared C++ dependencies: ExchCXX uses GauXC's
pinned revision, and IntegratorXX uses `SKALAXC_INTEGRATORXX_GIT_TAG`.
The pinned GauXC revision is fetched during configuration; set
`SKALAXC_GAUXC_SOURCE_DIR` to use an existing checkout instead.
Configuration uses Git to patch the private build-tree shell header so GauXC
accepts an initial screening tolerance and finds the outer cutoff without
a fixed radial step. Use the pinned revision if an alternative checkout's
shell header is incompatible. The GauXC checkout and installed consumer
headers are not patched.

The CMake minimum includes CUDA C++20 support. CUDA host compilers must be
GCC 10+ or Clang 11+ and satisfy the selected CUDA toolkit's upper version bound.
Building the library also requires libstdc++ 13+ or libc++ 19+ to pass its
`std::format` feature check; installed public headers require only C++20.

`SKALAXC_BUILD_FORTRAN` is `AUTO` by default: the Fortran API is built when a
Fortran compiler is found and skipped otherwise. `ON` makes a missing compiler
an error and `OFF` never builds it. For C/C++ only, use the `native-cpu`
environment (or pass `-DSKALAXC_BUILD_FORTRAN=OFF`).

## API and tutorial

- [Installation and limitations](../website/skalaxc/installation.rst)
- [C++ API](../website/skalaxc/cpp-api.rst)
- [C++ tutorial](../website/skalaxc/cpp.rst)
- [C API](../website/skalaxc/c-api.rst)
- [C tutorial](../website/skalaxc/c.rst)
- [Fortran API](../website/skalaxc/fortran-api.rst)
- [Fortran tutorial](../website/skalaxc/fortran.rst)
- [Python API](../website/skalaxc/python-api.rst)
- [Python tutorial](../website/skalaxc/python.rst)
- [Python binding build and package contract](python/README.md)
- [Test contracts](tests/README.md)

Include `<skalaxc/skalaxc.hpp>` and link only `SkalaXC::skalaxc`.
The installed CMake package supports `find_package(SkalaXC CONFIG REQUIRED
COMPONENTS CXX)`. A consumer does not need GauXC or LibTorch include paths.
The C binding uses `<skalaxc/skalaxc.h>`, opaque handles, status codes, and
caller-owned output buffers. C-only consumers request the `C` CMake component
and link the same public target, without a C++ compiler or private headers.

Python binds the public C++ API directly with nanobind. Both `native-cpu-fortran`
and `native-mpi` include binding build, typing, and parity-test dependencies.
The multi-output conda recipe in `recipe/` packages the native library,
Fortran module, and Python binding; it is rendered by the `skalaxc-package`
environment. Source installs of the Python package require an installed
native library selected through `SkalaXC_DIR`.

In C++, use `TorchScriptModel{"LDA"}`, `TorchScriptModel{"PBE"}`,
`TorchScriptModel{"TPSS"}`, or wrap an explicit `.fun` path.
Use `ConventionalFunctional{"PBE"}` (for example) to integrate directly
through GauXC without a `.fun` file.
Named models resolve from the installed model directory, with
`SKALAXC_MODEL_PATH` as an explicit runtime override. The `LDA`, `PBE` and
`TPSS` aliases never resolve from the current working directory. Models are
hash-verified when downloaded during configuration.

**Trust boundary:** `.fun` files are TorchScript archives, and loading one
executes the code it contains. Only load `.fun` files from sources you trust,
and keep the installed model directory and `SKALAXC_MODEL_PATH` writable only
by trusted users.

## Supported behavior

Host unrestricted (UKS) energy, scalar/z potential matrices, and nuclear
gradients are validated. Density and potential matrices are double precision,
`nbf x nbf`, column-major; gradients contain `3 * natoms` values in atom-major
xyz order. Both allocating and caller-owned output overloads are supported.
Restricted (RKS) evaluation is not implemented.

Inputs are validated at the API boundary and rejected with `SkalaXC::Exception`:
non-empty molecule and basis, finite coordinates, atomic numbers in `[1, 118]`,
a positive batch size, shell exponents in `[1e-8, 1e12]`, bounded nonzero
contraction coefficients, and angular momentum within the backend limit. `Atom`
and `Shell` reject an atomic number outside `[1, 118]`, a primitive count
outside `[1, 32]` and an angular momentum outside `[0, 6]` when they are
constructed; the selected backend's own angular momentum limit applies when the
pipeline is built. Shell centers must lie within 1e-6 bohr of an atom and are
snapped to it. Pipeline
objects throw `SkalaXC::Exception` if used after being moved from.
`XCIntegrator` requires column-major matrix types with unit inner stride and
rejects an outer stride other than `rows()`.

MPI is optional (`SKALAXC_ENABLE_MPI=ON`), uses the caller's communicator, and
requires collective evaluation. An invalid matrix extent or gradient size on
any rank throws `SkalaXC::Exception` on every rank of the communicator. Use the
`native-mpi` environment for host MPI, including Fortran.
CUDA is experimental and off by default (`SKALAXC_ENABLE_CUDA=ON` to enable;
configuration fails if no CUDA compiler is found).
It requires CUDA Toolkit 12.4+, a compatible host compiler with `std::format`
support, GPU-enabled LibTorch, and GPU runtime.
LDA/PBE/TPSS energies, potentials, and gradients are covered, including
repeated evaluation, on an A100 (sm_80). The traditional TorchScript archives
can fail after their first evaluations with "too many resources requested for
launch" when PyTorch installs a fused backward kernel (observed for PBE and TPSS
on sm_80 and for TPSS on sm_120; LDA was not observed to fail; see
microsoft/skala#132). SkalaXC therefore runs these purely local models with
TorchScript graph optimization disabled on the calling thread; the neural model
is unaffected. This made PBE about 3x slower per model evaluation in a
standalone measurement. It has not been verified on sm_120.
Task tiles respect both the selected device's grid Y/Z limits and GauXC's
independent memory limit.

Optional HDF5 input can be disabled with `SKALAXC_ENABLE_HDF5=OFF`; construct
molecules and basis sets programmatically in that case. OpenMP defaults on.
`SKALAXC_BUILD_DOCS=ON` adds the strict `skalaxc_doxygen` target when Doxygen
1.9+ is installed. The separate Sphinx guide is built with the main website.
