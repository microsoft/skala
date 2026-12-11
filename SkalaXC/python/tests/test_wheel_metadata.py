from __future__ import annotations

import email
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("version", "requirement"),
    [
        ("2.14.1", "torch<2.15,>=2.14"),
        ("2.15.0+cu130", "torch<2.16,>=2.15"),
    ],
)
def test_wheel_metadata_matches_native_torch(
    tmp_path: Path, version: str, requirement: str
) -> None:
    pytest.importorskip("scikit_build_core")
    config = tmp_path / "native"
    config.mkdir()
    (config / "SkalaXCConfig.cmake").write_text(
        f'set(SkalaXC_TORCH_VERSION "{version}")\n', encoding="utf-8"
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from scikit_build_core.build import prepare_metadata_for_build_wheel; "
            f"prepare_metadata_for_build_wheel({str(tmp_path)!r})",
        ],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "SkalaXC_DIR": str(config)},
        check=True,
    )
    metadata = email.message_from_string(
        (tmp_path / "skalaxc-0.1.0.dist-info" / "METADATA").read_text(encoding="utf-8")
    )
    assert requirement in metadata.get_all("Requires-Dist", [])
    assert "numpy>=1.23" in metadata.get_all("Requires-Dist", [])


@pytest.mark.parametrize("version", ["", "invalid", "2"])
def test_wheel_metadata_rejects_missing_native_version(
    tmp_path: Path, version: str
) -> None:
    pytest.importorskip("scikit_build_core")
    (tmp_path / "SkalaXCConfig.cmake").write_text(
        f'set(SkalaXC_TORCH_VERSION "{version}")\n', encoding="utf-8"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from scikit_build_core.build import prepare_metadata_for_build_wheel; "
            f"prepare_metadata_for_build_wheel({str(tmp_path)!r})",
        ],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "SkalaXC_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "does not publish a valid LibTorch version" in result.stderr


def test_build_rejects_different_native_package(tmp_path: Path) -> None:
    nanobind = pytest.importorskip("nanobind")
    metadata_config = tmp_path / "metadata"
    selected_config = tmp_path / "selected"
    metadata_config.mkdir()
    selected_config.mkdir()
    (metadata_config / "SkalaXCConfig.cmake").write_text(
        'set(SkalaXC_TORCH_VERSION "2.14.1")\n', encoding="utf-8"
    )
    (selected_config / "SkalaXCConfig.cmake").write_text(
        'set(SkalaXC_TORCH_VERSION "2.15.0")\n', encoding="utf-8"
    )
    (selected_config / "SkalaXCConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "0.1.0")\nset(PACKAGE_VERSION_EXACT TRUE)\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            "cmake",
            "-S",
            str(Path(__file__).parents[1]),
            "-B",
            str(tmp_path / "build"),
            "-DSKBUILD=ON",
            f"-DSkalaXC_DIR={selected_config}",
            f"-Dnanobind_DIR={nanobind.cmake_dir()}",
        ],
        env={**os.environ, "SkalaXC_DIR": str(metadata_config)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "must match SkalaXC_DIR used for wheel metadata" in result.stderr
