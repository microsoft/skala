# SPDX-License-Identifier: MIT

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("fusion", [None, "0", "1"])
def test_import_preserves_fp_fusion_policy(fusion: str | None) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    if fusion is None:
        env.pop("TRITON_DEFAULT_FP_FUSION", None)
    else:
        env["TRITON_DEFAULT_FP_FUSION"] = fusion

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; import skala; print(os.environ['TRITON_DEFAULT_FP_FUSION'])",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == ("1" if fusion is None else fusion)
