from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(("compiler", "upper"), [("GNU", "15"), ("Clang", "19")])
@pytest.mark.parametrize(
    ("version", "accepted"), [("9", False), ("10", True), ("upper", False)]
)
def test_cuda_host_compiler_requires_cpp20(
    tmp_path: Path, compiler: str, upper: str, version: str, accepted: bool
) -> None:
    module = Path(__file__).parents[2] / "cmake" / "skalaxc-check-cuda-compiler.cmake"
    script = tmp_path / "check.cmake"
    script.write_text(
        f'include("{module.as_posix()}")\n'
        f'set(CMAKE_CXX_COMPILER_ID "{compiler}")\n'
        f'set(CMAKE_CXX_COMPILER_VERSION "{upper if version == "upper" else version}")\n'
        'set(CMAKE_CXX_COMPILER "test-compiler")\n'
        '_skalaxc_check_cuda_compiler_compatibility("12.8")\n',
        encoding="utf-8",
    )

    result = subprocess.run(
        ["cmake", "-P", str(script)], capture_output=True, text=True
    )

    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    if not accepted:
        assert f">=10,<{upper}" in result.stderr
