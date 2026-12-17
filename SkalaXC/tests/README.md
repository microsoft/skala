# SkalaXC tests

The C layer adds a pure-C numerical consumer, dependency isolation checks, and
malformed HDF5 density-shape regression tests. Installed consumers cover both
C and C++, while the export allowlist admits only those public surfaces.

Fortran coverage adds numerical and installed-module consumers, scalar and
rank-1/rank-2 assignment rejection for all eight handle types, and exact-once
array finalization tests. MPI builds additionally run the Fortran numerical
test on two ranks. Further Fortran tests cover finite-difference consistency,
collective argument rejection and concurrent handle ownership. Pass
`-DSKALAXC_BUILD_FORTRAN=OFF` to test a C/C++-only installation.

Python tests live in `../python/tests` and validate installed binaries,
generated typing stubs, value ownership and backend-specific behavior.
The [SkalaXC parity workflow](../../.github/workflows/skalaxc-parity.yml) compares
fixed-density results against PySCF on CPU for all PR targets. After CPU parity
passes, it also checks GPU4PySCF on CUDA for PRs targeting `main`, pushes to
`main`, and manual runs.
MPI pytest launches must disable `pytest-randomly` (`-p no:randomly`) so ranks
enter collectives in the same order.

The Catch2 units protect array views, atomic-domain ordering, task limits,
model interfaces, diagnostics, and communicator behavior. Host numerical
tests cover LDA/PBE/TPSS energy, both potential channels, nuclear gradients,
finite-difference gradients, batching, and OpenMP invariance.

`skalaxc_public_api` is a black-box C++ consumer linking only the public target
and its own Eigen/HDF5 fixture readers. `tests/installed`, `tests/installed_c_only` (a C-only project) and
`tests/installed_fortran_only` (a Fortran-only project) independently
check the exported CMake package. The mixed-language consumer also compiles
each installed public header independently. Run `ctest --test-dir SkalaXC/build
-R '^skalaxc_abi\.' --output-on-failure` to check dynamic dependencies,
imports, exports, and symbol visibility after local and global loading.
The serial CI job additionally loads host XC libraries in both orders and
reruns the C API numerical checks with the host libraries preloaded.
`cmake -DPREFIX=/path/to/install -P SkalaXC/tests/check_installed_abi.cmake`
checks an installed library without building the test suite.
CUDA tests, when enabled, cover device parity, batching, streams, idle ranks,
and subcommunicators. MPI tests require actual multi-rank execution.
The CUDA repeated-evaluation test guards against the TorchScript fused-kernel
launch failure for the traditional models (microsoft/skala#132). TPSS fails on
its second call; PBE fails only when input sizes vary between calls, which the
4-atom UltraFineGrid system produces through differently sized model batches.

Run the narrowest Catch2 tag first, then CTest:

```bash
OMP_NUM_THREADS=4 SkalaXC/build/tests/skalaxc_unit_test "[task-batching]"
OMP_NUM_THREADS=4 ctest --test-dir SkalaXC/build --output-on-failure
```

Multi-rank MPI tests can hang on a machine with several network interfaces
(for example Docker bridges) when Open MPI's TCP transport picks an unreachable
one. If they time out, use shared memory or restrict TCP to loopback:

```bash
OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm ctest --test-dir SkalaXC/build-mpi --timeout 90
OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp OMPI_MCA_btl_tcp_if_include=lo ctest ...
```

To run the C and C++ tests under AddressSanitizer and UndefinedBehaviorSanitizer,
configure with `-DSKALAXC_ENABLE_SANITIZERS=ON -DSKALAXC_BUILD_FORTRAN=OFF` and run
`ASAN_OPTIONS=detect_leaks=0 ctest` (LibTorch reports leaks that are not SkalaXC's).
The instrumented GauXC build takes a long time, so CI does not run it.

Native CI covers serial and MPI host builds, which fetch the pinned GauXC
revision. The test basis parser sources come from that GauXC tree; the
numerical fixtures live in `ref_data/`. Existing
GauXC, LibTorch, and FTorch workflows remain separate and unchanged.
