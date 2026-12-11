# SPDX-License-Identifier: MIT

"""Regenerate the shared CPU FP64 diagnostic trace with the Pixi dev environment."""

import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from skala.features import Feature
from skala.functional import resolve_functional_artifact
from skala.functional.load import PROTOCOL_VERSION, TracedFunctional


def main() -> None:
    """Trace the promoted rev1 weights and verify the serialized forward and backward."""
    from skala_model import SkalaFunctional

    data = Path(__file__).parent
    cpu = torch.device("cpu")
    torch.set_num_threads(1)
    artifact = resolve_functional_artifact("skala-1.1-rev1", device=cpu)
    if artifact.expected_hash is None:
        raise ValueError(
            "Unset SKALA_LOCAL_MODEL_PATH to use the verified published weights"
        )
    published = artifact.load(cpu)
    model = SkalaFunctional(lmax=3, num_non_local_layers=3, num_mid_layers=4)
    model.load_state_dict(dict(published._traced_model.state_dict()), strict=True)
    model.double().eval()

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
    torch.testing.assert_close(traced_energy, eager_energy, rtol=1e-12, atol=1e-14)
    for actual, expected in zip(
        torch.autograd.grad(traced_energy, inputs),
        torch.autograd.grad(eager_energy, inputs),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)

    path = data / "issue_169_cpu_fp64.fun.gz"
    path.write_bytes(gzip.compress(contents, compresslevel=6, mtime=0))
    print(f"{path.name}: uncompressed SHA-256 {digest}")


if __name__ == "__main__":
    main()
