# Skala model

This package contains the trainable model definition used to document and test the architecture
behind Skala's published traced model checkpoints.

Before proposing model changes, read the
[model development guidance](../CONTRIBUTING.md#model-development). It explains how this source
relates to the published checkpoints and describes the additional compatibility and performance
testing expected for model contributions.

## Cross-platform numerical contract

Model CI runs the **published Skala 1.1 rev1 trace** on Linux x86-64, macOS ARM64,
and CUDA using the same [frozen inputs](tests/data/helium_features.npz): a spin-polarized
helium density on a 7,936-point grid. This checks the published CPU and CUDA checkpoints,
not the eager source model, SCF convergence, or AO potential assembly.

Each runner uploads `outputs.npz`. A separate job compares all three pairs element by
element with **absolute limits** (no relative tolerance):

| Output | Maximum allowed absolute difference |
|---|---:|
| Integrated XC energy and pointwise XC energy density | `1e-5` |
| Derivative of the energy with respect to each floating input feature | `1e-4` |

The backward outputs cover density, density gradient, kinetic density, grid coordinates,
grid weights, atomic grid weights, and coarse atomic coordinates. Integer layout features
are not differentiated. Missing outputs, wrong shapes/dtypes, and non-finite values fail
the check. The job summary reports the observed maximum for each output and platform
pair. These are initial regression limits for this fixture, not accuracy guarantees.
The three-platform workflow runs on trusted changes only; fork PRs do not run code
on the self-hosted GPU.

For a local CPU export, use a fresh pytest temporary directory:

```bash
pixi run -e default pytest --basetemp=/tmp/model-contract-x86 \
    model/tests/test_platform_contract.py::test_published_model_outputs
```

For CUDA set `SKALA_CONTRACT_DEVICE=cuda` and use the
`gpu-cuda12-torch213` environment. To replay the CI verdict, download all three artifacts
into separate `model-contract-{x86,arm,gpu}` directories under one parent and run
`pixi run -e default python model/tests/compare_platform_outputs.py <parent>`.