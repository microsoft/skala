C API
=====

Include ``<skalaxc/skalaxc.h>``. The C ABI uses opaque handles and plain data;
no C++, GauXC, or LibTorch types cross it. A C-only consumer can use:

.. code-block:: cmake

   project(my_solver LANGUAGES C)
   find_package(SkalaXC REQUIRED CONFIG COMPONENTS C)
   add_executable(my_solver main.c)
   target_link_libraries(my_solver PRIVATE SkalaXC::skalaxc)

If SkalaXC is installed outside a default prefix, add it to
``CMAKE_PREFIX_PATH`` or set ``SkalaXC_DIR``. The ``*_from_hdf5`` functions and
the :doc:`c` example exist only when SkalaXC is built with HDF5 support.

The pipeline is runtime, molecule/basis, grid, load balancer, molecular
weights, functional, and integrator. Check each status against
``SKALAXC_SUCCESS`` and report ``skalaxc_last_error_message()`` before cleanup.
Initialize handles to ``NULL`` and destroy each owned handle exactly once,
in reverse construction order. The :doc:`c` demonstrates cleanup on every
failure path.

Atomic numbers, shell angular momentum and ``pure`` flags are checked when atoms
and shells are added. Coordinates, exponents, coefficients and shell centers are
checked when a later stage consumes them (for example
``skalaxc_molgrid_create_default`` or ``skalaxc_load_balancer_create``), and the
selected backend's own angular momentum limit applies when the pipeline is
built. Diagnostics snapshots must be prepared with
``skalaxc_diagnostics_snapshot_init``, which records the struct size so the
library and the caller may be built against different header versions.
Status values and every enumeration-valued argument are fixed-width
``int32_t``, so they do not depend on compiler options such as
``-fshort-enums``.

Evaluation accepts caller-owned ``double`` arrays in column-major order,
with ``nbf * nbf`` elements per density or potential channel. Nuclear
gradients need ``3 * natoms`` elements in atom-major xyz order. Inputs are
the scalar and z-spin density channels, not separate alpha/beta matrices.
The supported calculation is UKS; RKS is not implemented.

MPI builds take the caller's native communicator and require collective
evaluation over that communicator. Keep it alive until dependent handles
are destroyed, and destroy those handles before finalizing MPI. A NULL
matrix or gradient pointer on any rank makes every rank return an error, but a
NULL integrator handle or ``exc_out`` is rejected before the collective, so on
only some ranks it leaves the others waiting.

Grid sizes and shell screening
------------------------------------------------------------

Use ``skalaxc_molgrid_create_default`` for an atomic-grid preset. To choose
point counts instead, pass the radial count and a supported Lebedev angular
count. For example, for 35 radial points and 110 angular points:

.. code-block:: c

   status = skalaxc_molgrid_create_default_with_sizes(
       mol, SkalaXC_PruningScheme_Unpruned, 128, SkalaXC_RadialQuad_MuraKnowles,
       35, 110, &grid);

To choose the threshold when adding a shell, use
``skalaxc_basisset_add_shell_with_tolerance`` with the tolerance after the
normalization flag. After adding or reading shells, ``skalaxc_basisset_set_shell_tolerance(basis,
0, 1e-12)`` sets the first shell's screening tolerance. Indices are zero-based
and count shells, not basis functions. Set tolerances before creating the load
balancer. A nonpositive finite tolerance disables screening for that shell;
other shells keep their own thresholds. Read the updated radius in bohr with
``skalaxc_basisset_shell_cutoff_radius(basis, 0, &radius)``. Existing load
balancers retain their snapshot.

Choosing a functional
------------------------------------------------------------

* ``skalaxc_functional_create_torchscript("PBE", &func)`` selects the bundled
  TorchScript PBE model. A trusted checkpoint path may be used instead.
  ``skalaxc_functional_create`` retains the same TorchScript semantics.
* ``skalaxc_functional_create_conventional("PBE", &func)`` selects the
  conventional semilocal XC contribution by name. GauXC evaluates it directly;
  no checkpoint is loaded and no GauXC header is required.

Both selectors return owning handles destroyed with
``skalaxc_functional_destroy``. Selection does not load the model; a missing
or misspelled model name, which is case-sensitive, is reported when creating
the integrator. Named models are looked up in ``SKALAXC_MODEL_PATH`` or, if
unset, in ``share/skalaxc/skala_models`` relative to the installed library,
falling back to the path recorded at build time.

Status and error reporting
------------------------------------------------------------

.. literalinclude:: ../../SkalaXC/include/skalaxc/c/status.h
   :language: c

Evaluation and diagnostics
------------------------------------------------------------

.. literalinclude:: ../../SkalaXC/include/skalaxc/c/integrator.h
   :language: c

.. literalinclude:: ../../SkalaXC/include/skalaxc/c/diagnostics.h
   :language: c

The umbrella header lists the remaining construction and configuration APIs:

.. literalinclude:: ../../SkalaXC/include/skalaxc/skalaxc.h
   :language: c
