# Skala model

This package contains the trainable model definition used to document and test the architecture
behind Skala's published traced model checkpoints.

Before proposing model changes, read the
[model development guidance](../CONTRIBUTING.md#model-development). It explains how this source
relates to the published checkpoints and describes the additional compatibility and performance
testing expected for model contributions.

## Evaluating the FP32-trained weights in double precision

**Skala 1.1 rev1 was trained in FP32.** The FP64 variant upcasts those same
learned weights for **arithmetic only**. It is not a separately trained model,
and upcasting cannot recover precision lost during training. Calling `.double()`
on the published TorchScript module alone does not replace casts embedded in its graph.

Use [`convert_functional_to_fp64`](src/skala_model/retrace.py) to restore the verified state
into the current eager Skala 1.1 architecture, promote it, then trace both energy
methods. Pass only the loaded functional. Its weights determine the device;
the helper supplies a small synthetic grid because the published archives do not
store example inputs.

```python
import torch
from skala.functional import resolve_functional_artifact
from skala_model import convert_functional_to_fp64

device = torch.device("cpu")  # or "cuda" to retrace on a GPU
published = resolve_functional_artifact("skala-1.1-rev1", device=device).load(device)
model = convert_functional_to_fp64(published)
```

Call `model.get_exc(features)` or `model.get_exc_density(features)` with your own
features on the same device: use FP64 for floating tensors and keep integer
layout features integral. The result of retracing is a fresh, unwarmed TorchScript
module; `torch.jit.save` saves it as a plain TorchScript archive, not a
published Skala `.fun` checkpoint.

## Cross-platform numerical contract

The x86 job [generates the inputs](tests/generate_contract_inputs.py) once per
workflow run: a fixed helium density matrix in def2-SVP, split 70:30 between spins,
on a level-3 grid with 7,936 points. It uploads `model-contract-inputs/helium_features.json`
with each tensor's name, dtype, shape and values. Linux x86, macOS ARM, CUDA, and
the comparison job all download that same artifact. No SCF or AO potential
assembly is compared.

Each runner evaluates the published device-specific trace (`native`) and a local
retrace with FP64 arithmetic (`fp64`), using the FP32-trained weights in both.
It also runs **three independent double-precision LibXC controls**: LDA exchange
with PW92 correlation, PBE, and TPSS. The CPU runners use PySCF's LibXC; the GPU
runner uses GPU4PySCF's CUDA LibXC and rejects a CPU fallback. On the fixed grid
we convert LibXC's per-electron energy to energy per volume and weight its
Cartesian feature derivatives to obtain derivatives of the integrated energy.
Only applicable derivatives are exported for each control.

There are four forward and backward evaluations per case on the same instance,
with no evaluation warm-up. Each `outputs_<case>.npz` has call number on the first
axis (index 0 is the first call). For **each case separately**, CI gates:

- Every pair of calls on each runner. The summary separates call 1 versus calls
  2–4 from the per-element spread (maximum minus minimum) among calls 2–4.
- All three platform pairs for call 1, and separately the worst difference over
  matching calls 2–4.

The gates use **absolute limits** (no relative tolerance). For native Skala:

| Output | Maximum allowed absolute difference |
|---|---:|
| Integrated XC energy and pointwise XC energy density | `1e-5` |
| Grid-coordinate derivative | `1e-7` |
| Density-gradient and coarse atomic-coordinate derivatives | `5e-7` |
| Atomic grid-weight derivative | `2e-6` |
| Other energy derivatives (density, kinetic density, final grid weights) | `1e-4` |

The four smaller gradient channels peak around `4e-6` to `6e-5` for Skala on
this helium input. Their limits are below those peaks so that returning an
all-zero or sign-reversed channel on one platform cannot pass against a correct one.

For **upcast FP64 Skala**, the bound is `1e-12` for every output; for **each
double-precision LibXC control**, it is `1e-13`. For calibration, the [three-platform
helium run](https://github.com/microsoft/skala/actions/runs/49284713815) reported
maximum differences below `2e-13` and `8e-15`, respectively. The Skala exporter
also checks that the quadrature-weighted energy density reproduces the integrated
energy using the forward bound for that precision.

Skala's backward outputs cover density, density gradient, kinetic density, grid coordinates,
grid weights, atomic grid weights, and coarse atomic coordinates. Integer layout features
are not differentiated. Missing outputs, wrong shapes/dtypes, and non-finite values fail
the check. The summary also reports Skala native versus upcast FP64 arithmetic
**on each runner**, separately for the first and later calls. This difference
is informational, not a CI gate. There are **no comparisons between Skala and
LibXC** or between different LibXC functionals. These are initial reproducibility
limits for this input, not accuracy guarantees.

To reproduce the input artifact and run the local CPU export:

```bash
mkdir -p /tmp/skala-contract/model-contract-inputs
OMP_NUM_THREADS=1 pixi run -e default python model/tests/generate_contract_inputs.py \
    /tmp/skala-contract/model-contract-inputs/helium_features.json
SKALA_CONTRACT_DEVICE=cpu SKALA_CONTRACT_INPUTS=/tmp/skala-contract/model-contract-inputs/helium_features.json \
    OMP_NUM_THREADS=1 pixi run -e default pytest --basetemp=/tmp/skala-contract/model-contract-x86 \
    model/tests/test_platform_contract.py
```

The export tests are opt-in: without `SKALA_CONTRACT_DEVICE` pytest skips them;
the comparator boundary tests still run. For CUDA set `SKALA_CONTRACT_DEVICE=cuda`
and use the `gpu-cuda12-torch214` environment. Use a fresh pytest temporary directory per
device. Without `SKALA_CONTRACT_INPUTS`, standalone tests generate local inputs;
use the **same JSON** for cross-platform comparisons. To replay a CI verdict,
download the four artifacts into `model-contract-{inputs,x86,arm,gpu}` under one parent and run
`pixi run -e default python model/tests/compare_platform_outputs.py <parent>`.