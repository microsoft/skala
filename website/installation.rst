Skala Installation
==================

Install from PyPI
-----------------

.. image:: https://img.shields.io/pypi/v/skala?logo=pypi&logoColor=white
   :alt: PyPI
   :target: https://pypi.org/project/skala/

To install *skala*, you can use pip:

.. code-block:: bash

   pip install skala

This will install the *skala* package and all its dependencies, including

* `torch <https://pytorch.org>`__
  for running the exchange-correlation model
* `pyscf <https://pyscf.org>`__
  for running the self-consistent field (SCF) calculations and evaluating the density features
* `dftd3 <https://dftd3.readthedocs.io>`__ for computing the D3 dispersion
  correction to the total energy. PyPI provides ``dftd3`` wheels for Linux x86_64
  and macOS on Apple Silicon; on Linux aarch64, pip builds it from source, which
  requires a Fortran compiler. The Pixi environments use the conda-forge build on
  all platforms.

Skala supports Linux and macOS on Apple Silicon with Python 3.11 through 3.13, PySCF 2.15,
and PyTorch 2.14 or 2.15.

The default Pytorch installation is the GPU version, which the *skala* package in combination with PySCF doesn't leverage. To install only the much smaller CPU version of Pytorch, run the following before installing the *skala* package:

.. code-block:: bash

   pip install torch --index-url https://download.pytorch.org/whl/cpu

Reproducible source environments
--------------------------------

The above instructions cover the installation from PyPI, if you want an environment
that is guaranteed to work, we provide instructions for setting up a reproducible
source environment using `Pixi <https://pixi.sh>`__ as a package manager. The
repository contains one ``pixi.toml`` and one committed ``pixi.lock`` covering
all supported Python, PySCF, PyTorch, CUDA, documentation, release, and native
build environments. Install Pixi, then clone the repository and install the
default CPU environment:

.. code-block:: bash

   git clone https://github.com/microsoft/skala
   cd skala
   pixi install --locked -e default

The local Skala package is installed editable. Run commands through Pixi so they
always use the selected environment:

.. code-block:: bash

   pixi run -e default python your_script.py

The locked compatibility environments are:

.. list-table::
   :header-rows: 1

   * - Environment
     - Python
     - PySCF
     - PyTorch / CUDA
     - Platforms
   * - ``test-py311-torch215``
     - 3.11
     - 2.15
     - 2.15 CPU
     - Linux x86_64
   * - ``test-py312-torch214``
     - 3.12
     - 2.15
     - 2.14 CPU
     - Linux x86_64 and ARM64, macOS ARM64
   * - ``default``
     - 3.12
     - 2.15
     - 2.15 CPU
     - Linux x86_64 and ARM64, macOS ARM64
   * - ``test-py313-torch215``
     - 3.13
     - 2.15
     - 2.15 CPU
     - Linux x86_64
   * - ``gpu-cuda12-torch214``
     - 3.12
     - 2.15
     - 2.14 / CUDA 12
     - Linux x86_64
   * - ``gpu-cuda13-torch214``
     - 3.12
     - 2.15
     - 2.14 / CUDA 13
     - Linux x86_64
   * - ``gpu-cuda13-torch215``
     - 3.12
     - 2.15
     - 2.15 / CUDA 13
     - Linux x86_64

For example, install and test the primary CUDA environment with:

.. code-block:: bash

  pixi install --locked -e gpu-cuda12-torch214
  pixi run -e gpu-cuda12-torch214 python tools/verify_gpu.py
  OMP_NUM_THREADS=4 pixi run -e gpu-cuda12-torch214 \
    pytest -v -m 'gpu and not profiling and not model_benchmark' skala/tests/

Torch 2.15 GPU builds require CUDA 13; CUDA 12 environments use Torch 2.14.

For development, see the `contributor guide <https://github.com/microsoft/skala/blob/main/CONTRIBUTING.md#development-setup>`__
for pre-commit setup and GPU-aware type checking.

To test your installation, you can run the tests:

.. code-block:: bash

  OMP_NUM_THREADS=4 pixi run -e default pytest -v --doctest-modules \
    --cov=skala --cov-report=xml --cov-report=term-missing --cov-report=html \
    --durations=50 --durations-min=1.0 skala/src/skala/ skala/tests/


Model checkpoints
-----------------

The pre-trained Skala model checkpoints are hosted `on Hugging Face <https://huggingface.co/microsoft/skala-1.0>`__ and downloaded automatically by the Python package in this repository from there for running calculations.
