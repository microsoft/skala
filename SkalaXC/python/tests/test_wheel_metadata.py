from __future__ import annotations

import email
import os
import shutil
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


def test_install_copies_native_notice_tree(tmp_path: Path) -> None:
    source = tmp_path / "source"
    python_source = Path(__file__).parents[1]
    source.mkdir()
    shutil.copy2(python_source / "CMakeLists.txt", source)
    shutil.copytree(python_source / "src", source / "src")
    native = tmp_path / "native"
    config = native / "lib" / "cmake" / "SkalaXC"
    config.mkdir(parents=True)
    notices = native / "custom-share" / "skalaxc"
    licenses = notices / "SkalaXC" / "licenses"
    licenses.mkdir(parents=True)
    (notices / "LICENSE.txt").write_text("native license", encoding="utf-8")
    (notices / "NOTICE.md").write_text(
        "[dependency](SkalaXC/licenses/dependency.txt)", encoding="utf-8"
    )
    (licenses / "dependency.txt").write_text("dependency license", encoding="utf-8")
    models = notices / "skala_models"
    models.mkdir()
    (models / "model.fun").write_text("model", encoding="utf-8")
    library_name = "libnative.dylib" if sys.platform == "darwin" else "libnative.so"
    generator = tmp_path / "generator"
    generator.mkdir()
    template = python_source.parent / "cmake" / "SkalaXCConfig.cmake.in"
    (generator / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.25.2)\n"
        "project(NoticeConfig VERSION 0.1.0 LANGUAGES NONE)\n"
        "include(CMakePackageConfigHelpers)\n"
        'set(SKALAXC_INSTALL_NOTICE_DIR "custom-share/skalaxc")\n'
        'set(SKALAXC_INSTALL_MODEL_DIR "custom-share/skalaxc/skala_models")\n'
        'set(SKALAXC_TORCH_VERSION "2.14.1")\n'
        "configure_package_config_file("
        f'"{template}" "{config}/SkalaXCConfig.cmake"\n'
        '  INSTALL_DESTINATION "lib/cmake/SkalaXC"\n'
        "  PATH_VARS SKALAXC_INSTALL_NOTICE_DIR SKALAXC_INSTALL_MODEL_DIR)\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "cmake",
            "-S",
            str(generator),
            "-B",
            str(tmp_path / "generator-build"),
            f"-DCMAKE_INSTALL_PREFIX={native}",
        ],
        check=True,
    )
    relocated = tmp_path / "relocated-native"
    native.rename(relocated)
    native = relocated
    config = native / "lib" / "cmake" / "SkalaXC"
    notices = native / "custom-share" / "skalaxc"
    (config / "SkalaXCCoreTargets.cmake").write_text(
        "add_library(SkalaXC::skalaxc SHARED IMPORTED)\n"
        "set_target_properties(SkalaXC::skalaxc PROPERTIES IMPORTED_LOCATION "
        f'"${{CMAKE_CURRENT_LIST_DIR}}/../../../lib/{library_name}")\n',
        encoding="utf-8",
    )
    (config / "SkalaXCConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "0.1.0")\nset(PACKAGE_VERSION_EXACT TRUE)\n',
        encoding="utf-8",
    )
    nanobind = tmp_path / "nanobind"
    nanobind.mkdir()
    (nanobind / "nanobindConfig.cmake").write_text(
        "function(nanobind_add_module target)\n"
        '  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dummy.cxx" "void dummy() {}")\n'
        '  add_library(${target} MODULE "${CMAKE_CURRENT_BINARY_DIR}/dummy.cxx")\n'
        "endfunction()\n"
        "function(nanobind_add_stub target)\n"
        '  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_skalaxc.pyi" "")\n'
        "endfunction()\n",
        encoding="utf-8",
    )
    native_source = tmp_path / "native.c"
    native_source.write_text("void native_dummy(void) {}\n", encoding="utf-8")
    subprocess.run(
        [
            "cc",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            "-fPIC",
            str(native_source),
            "-o",
            str(native / "lib" / library_name),
        ],
        check=True,
    )
    build = tmp_path / "build"
    metadata = "skalaxc-0.1.0.dist-info"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            "-DSKBUILD=ON",
            f"-DSKBUILD_METADATA_DIR={metadata}",
            f"-DSkalaXC_DIR={config}",
            f"-Dnanobind_DIR={nanobind}",
        ],
        env={**os.environ, "SkalaXC_DIR": str(config)},
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build)], check=True)
    wheel = tmp_path / "wheel"
    subprocess.run(
        ["cmake", "--install", str(build), "--prefix", str(wheel)], check=True
    )
    installed = wheel / metadata / "licenses"
    assert (installed / "LICENSE.txt").read_text(encoding="utf-8") == "native license"
    assert (installed / "NOTICE.md").read_text(encoding="utf-8") == (
        "[dependency](SkalaXC/licenses/dependency.txt)"
    )
    assert (installed / "SkalaXC/licenses/dependency.txt").read_text(
        encoding="utf-8"
    ) == ("dependency license")
    assert not (installed / "skala_models").exists()
    (notices / "NOTICE.md").unlink()
    result = subprocess.run(
        ["cmake", "-S", str(source), "-B", str(build)],
        env={**os.environ, "SkalaXC_DIR": str(config)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "missing NOTICE.md" in result.stderr
