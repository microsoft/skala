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
``SKALAXC_BUILD_FORTRAN=OFF`` (or ``AUTO`` without a Fortran compiler) omits the
module and its CMake component.
The ``Fortran`` component is available only after the consuming project has enabled
Fortran (``project(... LANGUAGES Fortran)`` or ``enable_language(Fortran)``), and when
the package was built with OpenMP it requires CMake's ``OpenMP`` for Fortran.

Ownership and error handling
------------------------------------------------------------

Each derived handle type owns its native resource. Handles are move-only:
ordinary assignment terminates with an explicit diagnostic rather than
creating aliased owners. This applies to scalars and arrays of every rank.
Transfer ownership explicitly:

.. code-block:: fortran

   call destination%move_from(source)

This destroys any previous destination resource and empties the source.
Moving an object onto itself, or onto a copy that shares its ownership, leaves
both unchanged.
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

Handles that belong to different threads may be created, copied and released
concurrently when the library is built with OpenMP (``SKALAXC_ENABLE_OPENMP``,
the default): the ownership registry is then protected by OpenMP critical
sections and the static Fortran library links OpenMP, without adding
``-fopenmp`` to consumer code. Without OpenMP, create and release handles from
one thread at a time. A single handle must still not be used by several threads
at once.

``is_valid()`` is not a pure function, so gfortran's ``-Wall`` warns when
several calls appear in one ``.or.`` or ``.and.`` expression (the standard lets
the compiler skip operands). Assign the results to logical variables first.

Status-returning operations must be checked against ``SKALAXC_SUCCESS``.
Output arguments of the evaluation functions (``VXCs``, ``VXCz``, ``exc`` and
``gradient``) are undefined when they return an error status.

Report ``skalaxc_last_error()`` on failure; it also describes arguments that the
binding rejects before calling the library, such as arrays of the wrong length.
Array storage is
``real(c_double)``, column-major, with ``nbf * nbf`` values for each scalar
or z-spin density/potential channel (``Ps = Pa + Pb`` and ``Pz = Pa - Pb``, in
atomic units; the C API reference describes the AO ordering); gradients contain ``3 * natoms``
atom-major xyz values. The evaluation methods accept flat contiguous arrays. Because evaluation is
collective, an array of the wrong size makes the call return ``SKALAXC_ERROR``
on every rank of the communicator (an invalid integrator handle is rejected on
the calling rank only, as in the C API).

Creating the runtime environment
------------------------------------------------------------

Handles are created by their ``create`` methods, except the runtime
environment, which has a module function so that the communicator can be passed:

.. code-block:: fortran

   type(skalaxc_runtime_environment_t) :: rt
   ! Serial builds:
   status = skalaxc_runtime_environment_create(rt)
   ! MPI builds take the caller's Fortran communicator instead:
   status = skalaxc_runtime_environment_create(rt, MPI_COMM_WORLD)

The optional ``device_settings`` argument
(``skalaxc_device_runtime_settings_t``) selects the CUDA device in CUDA builds.
Enumerated choices are fields of the module constants
``skalaxc_executionspace``, ``skalaxc_xcweightalg``, ``skalaxc_radialquad``,
``skalaxc_atomicgridsize``, ``skalaxc_pruningscheme`` and
``skalaxc_domainbatchmode``, for example ``skalaxc_executionspace%host``.
``skalaxc_grid_settings_default()``, ``skalaxc_timing_settings_default()`` and
``skalaxc_integrator_settings_default()`` return the library defaults to
modify. Status values are ``SKALAXC_SUCCESS``, ``SKALAXC_ERROR`` and
``SKALAXC_INVALID_ARGUMENT``.

Grid sizes, shell screening and functional selection
------------------------------------------------------------

``grid%create_default(mol)`` and ``grid%create_default(mol, settings)`` use
atomic-grid presets. The overload below uses explicit radial and angular
point counts instead (the angular count must be a supported Lebedev size).
Check each returned status before continuing:

.. code-block:: fortran

   status = grid%create_default(mol, skalaxc_pruningscheme%unpruned, 128_c_int64_t, &
                                skalaxc_radialquad%mura_knowles, 35_c_int64_t, 110_c_int64_t)

Pass ``tolerance=1e-12_c_double`` to ``basis%add_shell`` to set the threshold
at construction. ``basis%set_shell_tolerance(1_c_int64_t, 1e-12_c_double)`` updates the
first shell after constructing the basis and before creating the load
balancer. Shell indices are **one-based**. The tolerance must be finite;
a nonpositive value disables screening for just that shell.
Read its updated radius in bohr with
``status = basis%shell_cutoff_radius(1_c_int64_t, radius)``.

Choose the functional explicitly: ``func%create_torchscript('PBE')`` selects
the bundled model (or pass a trusted checkpoint path), whereas
``func%create_conventional('PBE')`` requests the conventional semilocal XC
contribution from GauXC without loading a checkpoint. The legacy
``func%create('PBE')`` remains a TorchScript selector. Both kinds of handles
have the same ownership rules and work with ``xc%create``.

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
