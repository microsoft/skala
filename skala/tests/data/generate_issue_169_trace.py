# SPDX-License-Identifier: MIT

"""Generate one shared precision-control trace with the Pixi dev environment."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from skala.features import Feature
from skala.functional import resolve_functional_artifact
from skala.functional.load import PROTOCOL_VERSION, TracedFunctional
from typing_extensions import override

if TYPE_CHECKING:
    from skala_model import SkalaFunctional


class _RadialFP64(torch.nn.Module):
    """Promote only the captured radial calculation, not its input geometry or consumers."""

    def __init__(self, radial: torch.nn.Module) -> None:
        super().__init__()
        self.radial = radial.double()

    @override
    def forward(self, dist2: torch.Tensor) -> torch.Tensor:
        return self.radial(dist2.double()).to(dist2.dtype)


def eager_rev1(published: TracedFunctional) -> SkalaFunctional:
    """Rebuild the eager model in native FP32, even when the caller defaults to FP64."""
    from skala_model import SkalaFunctional

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with torch.random.fork_rng(devices=[]):
            model = SkalaFunctional(lmax=3, num_non_local_layers=3, num_mid_layers=4)
    finally:
        torch.set_default_dtype(previous_dtype)
    model.load_state_dict(dict(published._traced_model.state_dict()), strict=True)
    assert model.dtype == torch.float32
    return model.eval()


def main() -> None:
    """Trace the rev1 weights and verify the serialized forward and backward."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--precision", choices=("fp32", "fp64", "radial_fp64"), required=True
    )
    precision = parser.parse_args().precision
    data = Path(__file__).parent
    cpu = torch.device("cpu")
    torch.set_num_threads(1)
    artifact = resolve_functional_artifact("skala-1.1-rev1", device=cpu)
    if artifact.expected_hash is None:
        raise ValueError(
            "Unset SKALA_LOCAL_MODEL_PATH to use the verified published weights"
        )
    published = artifact.load(cpu)
    model = eager_rev1(published)
    if precision == "fp64":
        model.double()
    elif precision == "radial_fp64":
        model.set_submodule("radial_basis", _RadialFP64(model.radial_basis))

    with np.load(data / "issue_169_helium_features.npz", allow_pickle=False) as archive:
        features = {
            Feature(key): torch.from_numpy(archive[key]) for key in archive.files
        }
    with torch.no_grad():
        traced = torch.jit.trace_module(
            model, {"get_exc": (features,), "get_exc_density": (features,)}, strict=True
        )
    buffer = io.BytesIO()
    torch.jit.save(
        traced,
        buffer,
        _extra_files={
            "metadata": json.dumps({"source_sha256": artifact.expected_hash}).encode(),
            "features": json.dumps(model.features).encode(),
            "expected_d3_settings": json.dumps(published.get_d3_settings()).encode(),
            "protocol_version": json.dumps(PROTOCOL_VERSION).encode(),
        },
    )
    contents = buffer.getvalue()
    digest = hashlib.sha256(contents).hexdigest()
    buffer.seek(0)
    reloaded = TracedFunctional.load(buffer, cpu, expected_hash=digest)
    inputs = tuple(
        t.requires_grad_() for t in features.values() if t.is_floating_point()
    )
    eager_energy = model.get_exc(features)
    traced_energy = reloaded.get_exc(features)
    rtol, atol = (1e-12, 1e-14) if precision == "fp64" else (1e-7, 1e-8)
    torch.testing.assert_close(traced_energy, eager_energy, rtol=rtol, atol=atol)
    for actual, expected in zip(
        torch.autograd.grad(traced_energy, inputs),
        torch.autograd.grad(eager_energy, inputs),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    path = data / f"issue_169_cpu_{precision}.fun.gz"
    path.write_bytes(gzip.compress(contents, compresslevel=6, mtime=0))
    print(f"{path.name}: uncompressed SHA-256 {digest}")


if __name__ == "__main__":
    main()
