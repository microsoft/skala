Installation and execution contract
===================================

Build from the repository root with the locked native toolchain:

.. code-block:: bash

   pixi install --locked -e native-cpu-fortran
   pixi run -e native-cpu-fortran cmake -S SkalaXC -B SkalaXC/build -G Ninja \
     -DSKALAXC_BUILD_TESTS=ON -DSKALAXC_BUILD_EXAMPLES=ON \
     -DCMAKE_INSTALL_PREFIX="$PWD/SkalaXC/install"
   pixi run -e native-cpu-fortran cmake --build SkalaXC/build --parallel 4
   OMP_NUM_THREADS=4 pixi run -e native-cpu-fortran \
     ctest --test-dir SkalaXC/build --output-on-failure
   pixi run -e native-cpu-fortran cmake --install SkalaXC/build

``SKALAXC_BUILD_FORTRAN`` is ``AUTO`` by default: the Fortran API is built when
a Fortran compiler is found and skipped otherwise. ``-DSKALAXC_BUILD_FORTRAN=ON``
makes a missing compiler an error and ``OFF`` never builds it. C/C++-only builds
can use ``native-cpu``, which has no Fortran compiler.

Building the library requires C++20 with ``std::format`` support and CMake 3.25.2
or newer, including support for CUDA C++20. CUDA host compilers must be GCC 10+
or Clang 11+ and satisfy the selected CUDA toolkit's upper version bound.
The ``std::format`` feature check requires libstdc++ 13+ or libc++ 19+.
Installed public headers require only C++20, not ``std::format``.
LibTorch and BLAS
must be available to the build, and HDF5 too unless it is disabled below. GauXC is a private source dependency, not
part of the public interface; consumers link only the installed SkalaXC target.
SkalaXC privately builds GauXC, ExchCXX, IntegratorXX, and GauXC's bundled
Gau2Grid sources. Conventional functionals use ExchCXX's built-in backend
without LibXC. Hosts using their own copies should build SkalaXC separately
and use ``find_package(SkalaXC CONFIG REQUIRED)``.
The pinned GauXC revision is fetched automatically; set
``SKALAXC_GAUXC_SOURCE_DIR`` to build against an existing checkout instead.

``SKALAXC_ENABLE_HDF5=OFF`` removes HDF5 input support.
``SKALAXC_ENABLE_OPENMP`` defaults to ``ON``.
For MPI, use ``native-mpi`` and configure ``SKALAXC_ENABLE_MPI=ON``; all
evaluations are collective on the communicator supplied to the runtime.

Models and array layout
-----------------------

Select ``LDA``, ``PBE``, ``TPSS``, or an explicit TorchScript ``.fun`` path.
Configuration downloads and verifies bundled model hashes. Named models use
the installed model directory; ``SKALAXC_MODEL_PATH`` overrides that directory.
Each integrator owns its model for its lifetime.

Unrestricted calculations use scalar and z-spin density matrices. Matrices
are double precision, square ``nbf x nbf``, and column-major. Nuclear
gradients are atom-major xyz values, not forces; negate them for forces.

Limitations
-----------

The validated production backend is host UKS evaluation of energy, potentials,
and gradients. RKS is not implemented. CUDA is experimental and disabled by
default; enabling it requires CUDA Toolkit 12.4+, a compatible host compiler
with ``std::format`` support, GPU-enabled LibTorch, and validation on the target
GPU. The archived PBE and TPSS models
can fail after their first evaluations with "too many resources requested for
launch" because PyTorch installs a fused backward kernel (observed for PBE and
TPSS on sm_80 and for TPSS on sm_120, see microsoft/skala#132; LDA was not
observed to fail). SkalaXC runs LDA, PBE and TPSS with TorchScript graph
optimization disabled; the neural model is unaffected. This made PBE about 3x
slower per model evaluation in a standalone measurement. Repeated LDA, PBE and
TPSS CUDA evaluation is tested on an A100 (sm_80) but not yet on sm_120.
