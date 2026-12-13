# SPDX-License-Identifier: MIT

"""Freeze the isolated layer probes once in the issue-169-linux environment."""

import copy
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import torch
from skala.features import Feature
from skala.functional import resolve_functional_artifact
from torch import nn

from .generate_issue_169_trace import eager_rev1


def main() -> None:
    """Capture eager inputs and cotangents, then compute a shared FP64 reference."""
    data = Path(__file__).parent
    torch.set_num_threads(1)
    artifact = resolve_functional_artifact("skala-1.1-rev1", device=torch.device("cpu"))
    if artifact.expected_hash is None:
        raise ValueError(
            "Unset SKALA_LOCAL_MODEL_PATH to use the verified published weights"
        )
    model = eager_rev1(artifact.load(torch.device("cpu")))
    with np.load(data / "issue_169_helium_features.npz", allow_pickle=False) as fixture:
        features = {
            Feature(key): torch.from_numpy(fixture[key]) for key in fixture.files
        }
    for tensor in features.values():
        if tensor.is_floating_point():
            tensor.requires_grad_()

    stages = {
        "linear": model.input_model[2],
        "scaled_sigmoid": model.output_model[-1],
        "radial_basis": model.radial_basis,
    }
    captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def capture(
        name: str, module: nn.Module, args: tuple[torch.Tensor, ...], y: torch.Tensor
    ) -> None:
        captured[name] = (args[0], y)

    with ExitStack() as stack:
        for name, stage in stages.items():
            stack.callback(stage.register_forward_hook(partial(capture, name)).remove)
        energy = model.get_exc(features)
    gradients = torch.autograd.grad(
        energy, [t for name in stages for t in captured[name]]
    )

    with h5py.File(data / "issue_169_layer_probes.h5", "w") as archive:
        archive.attrs["source_sha256"] = artifact.expected_hash
        for i, (name, stage) in enumerate(stages.items()):
            x, y = captured[name]
            dx, g = gradients[2 * i : 2 * i + 2]
            assert x.dtype == g.dtype == torch.float32
            isolated_x = x.detach().requires_grad_()
            isolated_y = stage(isolated_x)
            (isolated_dx,) = torch.autograd.grad(isolated_y, isolated_x, g)
            torch.testing.assert_close(isolated_y, y, rtol=0, atol=0)
            torch.testing.assert_close(isolated_dx, dx, rtol=0, atol=0)

            ref_x = x.detach().double().requires_grad_()
            ref_y = copy.deepcopy(stage).double()(ref_x)
            (ref_dx,) = torch.autograd.grad(ref_y, ref_x, g.double())
            group = archive.create_group(name)
            if name == "scaled_sigmoid":
                group.attrs["scale"] = stage.scale
            for key, value in {
                **stage.state_dict(),
                "input": x,
                "incoming_gradient": g,
                "reference_output": ref_y,
                "reference_input_gradient": ref_dx,
            }.items():
                ds = group.create_dataset(
                    key, data=value.detach().numpy(), compression="gzip", shuffle=True
                )
                ds.attrs["stride"] = value.stride()


if __name__ == "__main__":
    main()
