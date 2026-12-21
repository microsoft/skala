# Skala model

`skala-model` contains the trainable architecture behind Skala's published checkpoints.
See the [model development guide](../CONTRIBUTING.md#model-development) before changing it.

The model uses Skala's feature definitions and functional classes. Its dependency
specifies a compatibility range rather than requiring the matching runtime release.

## Cross-platform numerical contract

The same density should give comparable XC energies **and gradients** on Linux x86,
macOS ARM, and CUDA. CI uses a shared helium input to catch platform-dependent
changes in either quantity. This tests reproducibility, not physical accuracy.

Run the local checks from the repository root:

```bash
SKALA_CONTRACT_DEVICE=cpu OMP_NUM_THREADS=1 pixi run -e default pytest model/tests/test_platform_contract.py
```

For CUDA, use `SKALA_CONTRACT_DEVICE=cuda` and the `gpu-cuda12-torch214` environment.

### Why two precisions and four calls?

Skala 1.1 rev1 was trained in FP32. Different FP32 kernels can give nearly identical
energies but noticeably different gradients. Evaluating the same weights in FP64
helps separate the effect of arithmetic precision from training.

We have also seen a traced model return a different gradient on its first call than
on later calls with identical inputs. Four calls without warm-up let us distinguish
a first-call difference from variation that persists between repeats.

### Using FP64

Pass the loaded Skala 1.1 rev1 functional to [`convert_functional_to_fp64`](src/skala_model/retrace.py):

```python
from skala_model import convert_functional_to_fp64

model_fp64 = convert_functional_to_fp64(published)
```

This retraces the FP32-trained weights on the same device without changing `published`.
Use FP64 floating-point inputs and leave integer layout tensors unchanged. Calling
`.double()` on the published trace alone leaves FP32 casts in its graph.
