# SPDX-License-Identifier: MIT

"""Record eager layer outputs and dE/d(output) without changing the model graph."""

import hashlib
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial

import h5py
import torch
from torch import nn


def _stages(name: str, module: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    from skala_model.model import NonLocalModel, SkalaFunctional

    if isinstance(
        module, (SkalaFunctional, NonLocalModel, nn.ModuleList, nn.Sequential)
    ):
        for key, child in module.named_children():
            yield from _stages(f"{name}.{key}" if name else key, child)
    else:
        yield name, module


class EagerLayerRecorder:
    def __init__(self, model: nn.Module, archive: h5py.File) -> None:
        self.stages = dict(_stages("", model))
        self.archive = archive
        self.changed: list[str] = []

    @contextmanager
    def record(self, run: int) -> Iterator[None]:
        group = self.archive.create_group(f"run_{run:02d}")
        forward = group.create_group("forward", track_order=True)
        backward = group.create_group("backward", track_order=True)

        def save(phase: h5py.Group, name: str, tensor: torch.Tensor) -> None:
            array = tensor.detach().contiguous().numpy()
            digest = hashlib.sha256(array.data).hexdigest()
            if run > 1:
                first = self.archive[f"run_01/{phase.name.rsplit('/', 1)[-1]}/{name}"]
                if (first.attrs["sha256"], first.shape, first.dtype) == (
                    digest,
                    array.shape,
                    array.dtype,
                ):
                    phase[name] = (
                        first  # Hard link: still a full array for this evaluation.
                    )
                    return
                self.changed.append(f"{phase.name}/{name}")
            dataset = phase.create_dataset(
                name, data=array, compression="lzf", shuffle=True
            )
            dataset.attrs["sha256"] = digest

        def capture(
            name: str, module: nn.Module, args: tuple[object, ...], output: object
        ) -> None:
            values = output if isinstance(output, tuple) else (output,)
            for index, value in enumerate(values):
                assert isinstance(value, torch.Tensor) and value.requires_grad, name
                key = f"{name}.{index}" if isinstance(output, tuple) else name
                save(forward, key, value)
                value.register_hook(partial(save, backward, key))

        with ExitStack() as stack:
            for name, stage in self.stages.items():
                handle = stage.register_forward_hook(partial(capture, name))
                stack.callback(handle.remove)
            yield
        assert forward.keys() and set(forward) == set(backward), (
            f"Missing eager gradients: {set(forward) - set(backward)}"
        )
        if run > 1:
            assert set(forward) == set(self.archive["run_01/forward"])
        print(
            f"Eager run {run}: saved {len(forward)} layer outputs and their gradients"
        )
