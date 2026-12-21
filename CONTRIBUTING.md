# Contributing

This project welcomes contributions and suggestions.
Most contributions require you to agree to a Contributor License Agreement (CLA) declaring that you have the right to,
and actually do, grant us the rights to use your contribution.
For details, visit [https://cla.microsoft.com](https://cla.microsoft.com).

When you submit a pull request, a CLA-bot will automatically determine whether you need
to provide a CLA and decorate the PR appropriately (e.g., label, comment).
Simply follow the instructions provided by the bot.
You will only need to do this once across all repositories using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/)
or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Development setup

Install Pixi 0.82.1, then create the locked CPU development environment from the repository root:

```bash
pixi install --locked -e dev
pixi run -e dev pre-commit install
```

Run the standard checks in their Pixi environments:

```bash
OMP_NUM_THREADS=4 pixi run -e dev pytest -v --doctest-modules \
	--cov=skala --cov-report=xml --cov-report=term-missing --cov-report=html \
	--durations=50 --durations-min=1.0 skala/src/skala/ skala/tests/
OMP_NUM_THREADS=4 pixi run -e dev pytest -v model/tests/test_model.py \
	model/tests/test_utils.py gauxc/tests/ benchmark/tests/
pixi run -e lint pre-commit run --all-files
```

On Linux x86_64, `lint` matches CI and checks GPU4PySCF and CuPy types without
GPU hardware. Running the hooks in `dev` or `default` gives CPU-only type coverage.

Pre-commit checks YAML syntax and fixes trailing whitespace and missing final newlines
in YAML files, including GitHub Actions workflows.

Set `OMP_NUM_THREADS=4` when running tests locally to match CI.

To investigate the PySCF scanner convergence flake, manually run the
[Skala tests workflow](.github/workflows/skala-test.yml) with **Trace the PySCF scanner
regression at its original SCF tolerance** enabled. The `default @ ubuntu-latest` job
runs the full suite and traces only `skala-1.0-dfj-d3-energy-rks` at `1e-10` hartree.
Download `scanner-scf-trace` from that run for the per-cycle energies, gradients, and
density changes from both the scanner and the fresh reference. The trace is uploaded
even if the test fails.

Build the documentation (main site plus GauXC guide) into `website/_build/html` with
`pixi run docs`, and check its external links with `pixi run docs-linkcheck`.
Both commands treat Sphinx warnings as errors, locally and in CI.
The [Docs workflow](.github/workflows/docs.yml) saves the HTML artifact for pull requests
and manual runs. Only a matching push to `main` deploys it to
[microsoft.github.io/skala](https://microsoft.github.io/skala).

GitHub's fork workflow approval policy applies to PRs from external contributors.
Once a run is approved, GPU test selection is the same as for other PRs. Review the
workflow and the code it executes before approving use of the self-hosted runners.

## Releasing Skala

1. Update the versions in the [root Pixi manifest](pixi.toml) and the
   [runtime](skala/pyproject.toml), [model](model/pyproject.toml), and
   [benchmark](benchmark/pyproject.toml) Python metadata.
   Keep the model's `skala` range based on compatibility rather than
   the release number, and leave the benchmark's `skala` dependency unversioned.
   Run `pixi lock` and
   `pixi run -e release python -m pytest tests/test_package_metadata.py`.
   Run this check on Linux x86-64; the `release` environment only supports
   `linux-64`. The checksum example below also requires GNU `sha256sum`.
2. Merge the version bump after the [PyPI workflow](.github/workflows/pypi.yml)
   passes. Tag the merged commit with the matching `v` tag (for example,
   `v2026.10`) and push the tag. That push triggers PyPI publication of
   `skala`, `microsoft-skala`, `skala-cuda12x`, and `skala-cuda13x` after
   validating their wheels and source distributions.
3. Verify the PyPI uploads and publish the GitHub release notes for the same tag.
4. Update the [conda-forge feedstock](https://github.com/conda-forge/skala-feedstock)
   to build from the published `skala` source distribution on PyPI, not the
   GitHub tag archive or a branch CI artifact. Set the recipe's `source.sha256`
   to the SHA-256 of that download:

   ```bash
   version=2026.10
   curl -fL "https://pypi.org/packages/source/s/skala/skala-${version}.tar.gz" \
     -o "skala-${version}.tar.gz" && sha256sum "skala-${version}.tar.gz"
   ```

   Update the recipe dependencies as needed and verify the feedstock build.
   Skala users install the published PyPI wheels; the feedstock builds the
   Conda package from the published PyPI source archive.

## Development environments

The `dev` environment includes all CPU development, documentation, profiling, packaging,
and native integration dependencies. Use `dev-gpu` for the equivalent CUDA 12 toolchain.
Both environments provide unconstrained `pip` and `py-spy` installations so those tools
do not impose version requirements on the rest of the environment.

Named compatibility environments cover Python 3.11 through 3.13, PySCF 2.15,
PyTorch 2.14 and 2.15, GPU4PySCF 1.9.3, and CUDA 12 and 13. Keep the GPU4PySCF
pins in Pixi within the ranges accepted by the CUDA helper packages. Keep `pixi.lock`
synchronized with changes to `pixi.toml` or any component `pyproject.toml`.

Torch 2.15 GPU builds require CUDA 13. CUDA 12 environments, including `dev-gpu`,
use Torch 2.14.

## Model development

The torch model in `model/src/skala_model` serves as a representation of what our
model does. The real model is inside the respective `.fun` files on [hugging face](https://huggingface.co/microsoft/skala-1.1), which contains a fully
traced model. So the model folder is not production code, but more an explanation in code, which we
will try to keep in line with our traced models.

PRs that modify the model code consequently do not affect our hugging face model checkpoints.
Due to the extensive testing needed, which far exceeds public GitHub resources,
we will only integrate model changes, if they are very promising in performance, speed or
memory consumption.

Source-model compatibility tests load the published Skala 1.1 weights into the current
implementation, trace it locally, and compare that trace directly with the published trace for
forward accuracy, Vxc feature backpropagation, runtime, and peak memory. Backpropagation covers
density, density-gradient, and kinetic-energy-density inputs. Accuracy also compares the model
derivatives used for nuclear gradients with respect to grid coordinates, grid weights, and coarse
atomic coordinates. Full nuclear forces require additional molecular AO and grid-response terms
outside this synthetic benchmark. The tests use 200,000 deterministic grid points; they require
neither molecular setup nor golden output data. Run the CPU cases with four threads:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 pixi run -e default \
	pytest -v -m model_benchmark -k cpu model/tests/test_traced_model_comparison.py
```

On a CUDA-capable runner, execute both CPU and GPU cases by omitting the CPU filter:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 pixi run -e gpu-cuda12-torch214 \
	pytest -v -m model_benchmark model/tests/test_traced_model_comparison.py
```

The runtime and memory benchmarks also report the FP64/FP32 cost ratio for two traces of the
current model with the same FP32-trained weights. Conversion is outside the measurement;
peak working allocations exclude resident weights and inputs. Only the local FP32 vs published
comparison gates performance. The same measurements are available in the standalone report:

```bash
pixi run -e default python model/tests/test_traced_model_comparison.py --device cpu
pixi run -e gpu-cuda12-torch214 python model/tests/test_traced_model_comparison.py --device cuda
```

Despite that feel free to open issues and PRs proposing model improvements, we are very
grateful for your input and we will take these into account for new model releases.
