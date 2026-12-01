Fortran API
============================================================

The ``skalaxc`` module wraps only the public C ABI through ``iso_c_binding``.
Use the installed module and its CMake target:

.. code-block:: cmake

   project(my_solver LANGUAGES Fortran)
   find_package(SkalaXC REQUIRED CONFIG COMPONENTS Fortran)
   add_executable(my_solver main.f90)
   target_link_libraries(my_solver PRIVATE SkalaXC::skalaxc_fortran)

The module is compiler-specific: build the library and consumer with
compatible Fortran compilers. No GauXC or LibTorch include paths are needed.
The locked Fortran environments set ``FC`` to their own compiler so HDF5
modules are not accidentally consumed by an incompatible system compiler.
``SKALAXC_BUILD_FORTRAN=OFF`` omits the module and its CMake component.

Ownership and error handling
------------------------------------------------------------

Each derived handle type owns its native resource. Handles are move-only:
ordinary assignment terminates with an explicit diagnostic rather than
creating aliased owners. This applies to scalars and arrays of every rank.
Transfer ownership explicitly:

.. code-block:: fortran

   call destination%move_from(source)

This destroys any previous destination resource and empties the source.
For arrays, move individual elements. Scoped handles finalize automatically;
``call handle%destroy()`` releases one earlier and may be repeated. Use a
``block`` or procedure scope, as demonstrated in :doc:`fortran`, so resources
are finalized before ``MPI_Finalize``, or call ``%destroy()`` explicitly.
Do not copy enclosing structures containing owned handles.

Fortran cannot forbid every copy: ``allocate(copy, source=handle)`` and array
constructors such as ``[handle]`` duplicate the handle without calling the
assignment check. A copy does not own a second resource. Each native object is
released once, by whichever of the original and its copies is finalized or
destroyed first, and every other copy then reports ``is_valid() == .false.``
and fails its operations with an error status instead of touching freed memory.
Treat such copies as invalid after the original is released.

Status-returning operations must be checked against ``SKALAXC_SUCCESS``.
Report ``skalaxc_last_error()`` on failure; it also describes arguments that the
binding rejects before calling the library, such as arrays of the wrong length.
Array storage is
``real(c_double)``, column-major, with ``nbf * nbf`` values for each scalar
or z-spin density/potential channel; gradients contain ``3 * natoms``
atom-major xyz values. The evaluation methods accept flat contiguous arrays. Because evaluation is
collective, an array of the wrong size makes the call return ``SKALAXC_ERROR``
on every rank of the communicator (an invalid integrator handle is rejected on
the calling rank only, as in the C API).

Public handle operations
------------------------------------------------------------

.. literalinclude:: ../../SkalaXC/src/fortran/skalaxc.F90
   :language: fortran
   :start-at:    type :: skalaxc_runtime_environment_t
   :end-at:    end type skalaxc_xc_integrator_t

Settings and diagnostics mirror the C API. The diagnostics wrapper records the snapshot size itself, so
``skalaxc_diagnostics_snapshot_t`` needs no preparation. In MPI builds, create the runtime
with the caller's Fortran communicator and keep that communicator alive while
any dependent handle exists. Evaluations are collective over that communicator.
