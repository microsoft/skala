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
* ``functional_type`` selects the owned model.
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

The complete public declarations are maintained with the implementation:

.. literalinclude:: ../../SkalaXC/include/skalaxc/skalaxc.hpp
   :language: cpp

See :doc:`cpp` for a compiled end-to-end example.
