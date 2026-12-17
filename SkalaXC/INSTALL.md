# Installing SkalaXC from the source archive

For a Linux CPU build, provision CMake 3.25.2 or newer, Ninja, C and C++20
compilers with OpenMP and `std::format` (e.g. GCC 14), CPU LibTorch (tested
with 2.15), BLAS/LAPACK, Libxc 7.x, Eigen 5.x, nlohmann_json >=3.9 and
HDF5 development files. Make their CMake packages discoverable through
`CMAKE_PREFIX_PATH` and shared libraries through the system loader or
`LD_LIBRARY_PATH`. No Git, network access or repository checkout is needed.

From the extracted directory:

```sh
cmake -S . -B build -G Ninja -DSKALAXC_BUILD_FORTRAN=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build --parallel 2
cmake --install build
cmake -S tests/installed_c_only -B consumer -G Ninja \
  -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build consumer
OMP_NUM_THREADS=2 ctest --test-dir consumer --output-on-failure --no-tests=error
```

The consumer links `SkalaXC::skalaxc` and evaluates LDA using the installed
model. Only load trusted TorchScript `.fun` files: they contain executable code.
The archive includes the CPU models and private sources under `vendor/`,
including GauXC with `cmake/gauxc-shell-tolerance.patch` applied. See
`LICENSE.txt`, `NOTICE.md`, `licenses/` and the individual vendor licenses.
