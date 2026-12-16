Using Skala with gpu4pyscf
==========================

The Skala functional can also be used in GPU4PySCF with an appropriate PyTorch CUDA version by creating a new Kohn-Sham calculator based on the `SkalaKS` constructor from the ``skala.gpu4pyscf`` module.

.. code-block:: python

   from pyscf import gto

   from skala.gpu4pyscf import SkalaKS

   mol = gto.M(
       atom="""H 0 0 0; H 0 0 1.4""",
       basis="def2-tzvp",
   )
   ks = SkalaKS(mol, xc="skala-1.1")
   ks.kernel()

   print(ks.dump_scf_summary())


Installation
------------

The CUDA helper packages accept GPU4PySCF ``>=1.9.3,<1.10``. The repository
provides three locked GPU environments that combine conda-forge PyTorch and
CUDA libraries with PyPI PySCF and GPU4PySCF 1.9.3:

* ``gpu-cuda12-torch214``
* ``gpu-cuda13-torch214``
* ``gpu-cuda13-torch215``

Install and verify one from the repository root, for example:

.. code-block:: bash

   pixi install --locked -e gpu-cuda12-torch214
   pixi run -e gpu-cuda12-torch214 python tools/verify_gpu.py

Torch 2.15 GPU builds require CUDA 13; CUDA 12 environments use Torch 2.14.
CUDA 12 and CUDA 13 are supported. Check your driver's maximum supported CUDA
version with ``nvidia-smi`` before selecting an environment.

See the :doc:`installation guide </installation>` for the complete compatibility
matrix and container-build details.
