Skala: Accurate and scalable exchange-correlation with deep learning
====================================================================

Overview
--------

*Skala* is a deep-learning exchange-correlation functional designed to provide chemical accuracy (less than 1 kcal/mol) for a wide range of chemical systems without using expensive non-local features like exact exchange or hand-crafted density convolutions.
The model is trained on a large dataset of highly accurate total atomization energies, thermochemical properties, like ionization potentials and proton affinities, conformer energies, reaction paths, and non-covalent interactions.

.. admonition:: Learn more
   :class: important

   To learn more about the Skala functional, check out the `blog post <https://aka.ms/skaladft/blog>`__ or the `preprint <https://aka.ms/skaladft/preprint>`__.


What Skala provides
-------------------

*Skala* is first of all the functional itself: a trained neural network model.
Around the model, this project provides several ways to use it, from a ready-to-use Python package to building blocks for integrating Skala into your own electronic structure code.

The Skala model
   The trained exchange-correlation functional.
   Released checkpoints are distributed as TorchScript files (``.fun``) on `Hugging Face <https://huggingface.co/microsoft/skala-1.1>`__ and documented in the :doc:`model cards <model-card/index>`.
   A checkpoint takes density features on an integration grid (density, density gradient, kinetic energy density, grid coordinates and weights, and atomic coordinates) and returns the exchange-correlation energy density on that grid.
   Because the checkpoints are TorchScript files, they can be evaluated from Python as well as from compiled languages through LibTorch.
   To understand the architecture behind the checkpoints better we also provide the `model source on GitHub <https://github.com/microsoft/skala/tree/main/model>`__, while this is not the actual trained model, it should help further the understanding of what happens in the traced models.

The ``skala`` Python package
   The published package on `PyPI <https://pypi.org/project/skala/>`__ loads the released checkpoints and adds Skala to `PySCF <https://pyscf.org>`__ as an add-on.
   It provides drop-in Kohn-Sham classes for :doc:`PySCF <pyscf/singlepoint>` on CPU and :doc:`GPU4PySCF <pyscf/gpu4pyscf>` on GPU, as well as an :doc:`ASE calculator <ase>` for energies, forces, and geometry optimizations.
   This is the easiest way to run calculations with Skala.

SkalaXC
   :doc:`SkalaXC <skalaxc/index>` is the recommended way to integrate Skala into an electronic structure code.
   Its GauXC-like API takes molecular, basis, grid, and density-matrix inputs and returns the exchange-correlation energy, potential, and nuclear gradients.

C++ and Fortran examples
   Minimal programs that load a Skala checkpoint and evaluate the exchange-correlation energy and its derivatives directly from :doc:`C++ with LibTorch <cpp>` and from :doc:`Fortran with FTorch <ftorch>`.
   They start from precomputed input features and are the starting point if you want to call the model from your own code.

GauXC
   `GauXC <https://github.com/wavefunction91/GauXC>`__ is a CPU/GPU library for the numerical integration of exchange-correlation functionals used by electronic structure codes.
   We provide a version of GauXC with Skala support and `bindings for C++, C, and Fortran <https://microsoft.github.io/skala/gauxc/>`__.

Benchmarks
   A reproducible :doc:`timing benchmark <benchmarks>` that compares Skala with traditional functionals in PySCF and GPU4PySCF on molecules of increasing size, together with an interactive report.

.. admonition:: Numerical precision across platforms
   :class: important

   Skala 1.1 rev1 uses FP32 arithmetic in its neural network. Different platforms
   can give nearly identical XC energies but larger differences in the derivatives
   of the energy with respect to the model inputs.
   Our `cross-platform test <https://github.com/microsoft/skala/blob/main/model/tests/compare_platform_outputs.py#L13-L45>`__
   sets separate absolute tolerances for energies and derivatives on fixed helium
   inputs. These are reproducibility limits, not measured errors in the XC potential.
   See the `numerical contract <https://github.com/microsoft/skala/blob/main/model/README.md#cross-platform-numerical-contract>`__
   for details and instructions for evaluating the same weights in FP64.


Skala in electronic structure packages
--------------------------------------

Skala is already available in the following electronic structure codes.
Refer to their documentation for installation and input options.

`CP2K <https://www.cp2k.org>`__
   See the `GauXC section of the CP2K manual <https://manual.cp2k.org/trunk/methods/dft/gauxc.html>`__.

`FHI-aims <https://fhi-aims.org>`__
   See the `exchange-correlation section of the FHI-aims manual <https://fhi-aims.org/uploads/manual/Ch3/S3.html#skala_model_path>`__.

`ORCA <https://orca-manual.mpi-muelheim.mpg.de/index.html>`__
   See the `Skala section of the ORCA manual <https://orca-manual.mpi-muelheim.mpg.de/contents/modelchemistries/DensityFunctionalTheory.html#sec-modelchemistries-dft-skala>`__.


.. toctree::
   :maxdepth: 1
   :caption: Python package
   :hidden:

   Installation <installation>
   PySCF single-point calculations <pyscf/singlepoint>
   GPU4PySCF <pyscf/gpu4pyscf>
   SCF settings <pyscf/scf_settings>
   ASE <ase>

.. toctree::
   :maxdepth: 1
   :caption: Compiled languages
   :hidden:

   C++ (LibTorch) <cpp>
   Fortran (FTorch) <ftorch>
   SkalaXC <skalaxc/index>
   GauXC (C++, C, Fortran) <https://microsoft.github.io/skala/gauxc/>

.. toctree::
   :maxdepth: 1
   :caption: Skala in electronic structure packages
   :hidden:

   CP2K <https://manual.cp2k.org/trunk/methods/dft/gauxc.html>
   FHI-aims <https://fhi-aims.org/uploads/manual/Ch3/S3.html>
   ORCA <https://orca-manual.mpi-muelheim.mpg.de/contents/modelchemistries/DensityFunctionalTheory.html>

.. toctree::
   :maxdepth: 1
   :caption: Performance
   :hidden:

   Performance & scaling <benchmarks>

.. toctree::
   :maxdepth: 1
   :caption: References
   :hidden:

   model-card/skala-1.1
   model-card/index
   Skala preprint <https://aka.ms/skaladft/preprint>
   Breaking bonds, breaking ground <https://aka.ms/skaladft/blog>
