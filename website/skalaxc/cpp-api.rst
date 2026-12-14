C++ API
========

Include ``<skalaxc/skalaxc.hpp>`` and link the public target:

.. code-block:: cmake

   find_package(SkalaXC CONFIG REQUIRED COMPONENTS CXX)
   target_link_libraries(my_application PRIVATE SkalaXC::skalaxc)

Only standard C++ types and SkalaXC-owned values appear at the library boundary.
The deliberate MPI exception is a native ``MPI_Comm`` in MPI-enabled builds.
GauXC, LibTorch, ATen, and Eigen types are not exported by the shared library.
The templated matrix adapter accepts a caller-owned compatible matrix type
without requiring Eigen in the public library ABI.
Matrix types must expose ``value_type = double``, ``rows()``, ``cols()``,
and readable ``data()`` access to column-major storage with unit inner stride.
Density inputs may be read-only views, such as ``Eigen::Map<const Matrix>``.
Potential outputs additionally require mutable ``data()`` access and may use a
different matrix type from the density inputs. These requirements are checked
with C++20 constraints. The allocating potential overload requires a writable
``MatrixType`` constructible from row and column counts; read-only matrix views
can use the caller-owned potential outputs or either gradient overload instead.
Dynamic extents and outer strides are still validated collectively at runtime.

Pipeline
--------

* ``RuntimeEnvironment`` owns execution resources and selects the communicator.
* ``Molecule`` and ``BasisSet<double>`` describe the system.
* ``MolGridFactory`` constructs the integration grid.
* ``LoadBalancerFactory`` assigns complete atomic domains.
* ``MolecularWeightsFactory`` partitions the quadrature weights.
* ``functional_type`` selects either a TorchScript model or a conventional functional.
* ``XCIntegratorFactory<Matrix>`` constructs an integrator.
* ``eval_exc_vxc`` returns energy and scalar/z potentials.
* ``eval_exc_grad`` returns nuclear gradients.

Use allocating results or caller-owned output overloads as appropriate.
Caller-owned gradients accept ``std::span<double>`` containing exactly
``3 * natoms`` atom-major xyz values. Mutable vectors and arrays convert
implicitly; spans can also refer to slices. The storage must remain valid for
the duration of the call. Invalid extents are rejected collectively before
output is modified.
Invalid inputs raise ``SkalaXC::Exception``. Do not evaluate the same
integrator concurrently; use independent instances or serialize calls.
``diagnostics()`` reports rank-local counters and optional timing data.
For both model and conventional functionals, ``local_atoms`` counts distinct
parent atoms of this rank's quadrature tasks. Conventional evaluations leave
``configured_model_batches``, ``model_batches``, and ``domains`` at zero.

Use ``TorchScriptModel{"PBE"}`` (or a trusted ``.fun`` path) in place of
a plain model string. ``ConventionalFunctional{"PBE"}`` instead evaluates
GauXC's built-in polarized PBE directly; it does not search for or load a
model. Both selectors are accepted by the same factory:

.. code-block:: cpp

   auto xc = factory.get_instance(SkalaXC::ConventionalFunctional{"BLYP"}, lb);
   auto [exc, vs, vz] = xc.eval_exc_vxc(ps, pz);
   auto gradient = xc.eval_exc_grad(ps, pz);

A ``functional_type`` requires a nonempty name at construction. Use
``std::optional<SkalaXC::functional_type>`` if selection must be deferred.

Conventional names are the case-sensitive built-in names (for example
``LDA``, ``PBE``, ``BLYP``, and ``TPSS``). The result is the semilocal XC
contribution; exact exchange and dispersion corrections are not added for
hybrid or dispersion-corrected names. GauXC's backend-specific restrictions
apply, including those on gradients for Laplacian-dependent functionals.
Electron-proton correlation functionals are not valid for electronic UKS inputs.

To specify the atomic grid directly, replace the final grid preset in
``create_default_molgrid`` with ``RadialSize{75}, AngularSize{302}``.
The angular size is a Lebedev **point count**, not an algebraic order.
The optional last argument of ``Shell`` selects the initial tolerance, for
example ``Shell<double>{nprim, l, pure, alpha, coeff, center, false, 1e-15}``.
The first cutoff calculation uses this value, not the default.
``basis[i].set_tolerance(value)`` immediately recomputes the shell's
``cutoff_radius()`` in bohr; no grid or load balancer is needed to query it.
The default radial threshold is ``1e-10``; a finite nonpositive value
disables shell screening (infinite radius). Build a new load balancer to use
the updated screening; existing load balancers retain their snapshot.
Disabling screening does not disable validation: a shell whose normalization
produces non-finite coefficients is rejected.

The complete public declarations are maintained with the implementation:

.. literalinclude:: ../../SkalaXC/include/skalaxc/skalaxc.hpp
   :language: cpp

See :doc:`cpp` for a compiled end-to-end example.
