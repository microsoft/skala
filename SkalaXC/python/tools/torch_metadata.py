"""Generate dependencies from the selected native SkalaXC package."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any


def dynamic_metadata(field: str, settings: dict[str, Any]) -> list[str]:
    if field != "dependencies" or settings:
        raise ValueError("Unexpected dynamic metadata configuration")
    directory = os.environ.get("SkalaXC_DIR")
    if not directory:
        raise ValueError("SkalaXC_DIR must identify the native SkalaXC CMake package")
    config = Path(directory) / "SkalaXCConfig.cmake"
    match = re.search(
        r'(?m)^set\(SkalaXC_TORCH_VERSION "(\d+)\.(\d+)(?:\.[^"]*)?"\)$',
        config.read_text(encoding="utf-8"),
    )
    if match is None:
        raise ValueError(f"{config} does not publish a valid LibTorch version")
    major, minor = (int(part) for part in match.groups())
    return ["numpy>=1.23", f"torch>={major}.{minor},<{major}.{minor + 1}"]
