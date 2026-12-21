# SPDX-License-Identifier: MIT

"""Tests for consistent release metadata and workspace dependencies."""

import tomllib
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
from tools.build_release import render_compatibility_pyproject

REPOSITORY = Path(__file__).resolve().parents[1]
PACKAGE_DIRECTORIES = ("model", "benchmark", "skala")


def _load_project(package_directory: str) -> dict[str, Any]:
    with (REPOSITORY / package_directory / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    return dict(metadata["project"])


def _dependencies(project: dict[str, Any]) -> dict[str, Requirement]:
    requirements = (Requirement(value) for value in project["dependencies"])
    return {
        canonicalize_name(requirement.name): requirement for requirement in requirements
    }


PROJECTS = {directory: _load_project(directory) for directory in PACKAGE_DIRECTORIES}
DEPENDENCIES = {
    directory: _dependencies(project) for directory, project in PROJECTS.items()
}


@pytest.mark.parametrize(
    ("cuda", "feature"), [("cuda12x", "gpu4pyscf-cuda12"), ("cuda13x", "cuda-13")]
)
def test_cuda_package_accepts_tested_gpu4pyscf(cuda: str, feature: str) -> None:
    """The published dependency range must include the version pinned in GPU CI."""
    with (REPOSITORY / "pixi.toml").open("rb") as stream:
        pixi = tomllib.load(stream)
    name = f"gpu4pyscf-{cuda}"
    pin = pixi["feature"][feature]["pypi-dependencies"][name]
    tested = Version(pin.removeprefix("=="))

    _, rendered = render_compatibility_pyproject(REPOSITORY, f"skala-{cuda}")
    requirement = _dependencies(tomllib.loads(rendered)["project"])[name]
    assert tested in requirement.specifier, f"{requirement} excludes the CI pin {pin}"


def test_package_versions_match() -> None:
    """Keep the workspace and Python package versions in sync for a release."""
    versions = {
        directory: project["version"] for directory, project in PROJECTS.items()
    }
    with (REPOSITORY / "pixi.toml").open("rb") as stream:
        versions["pixi.toml"] = tomllib.load(stream)["workspace"]["version"]

    assert len(set(versions.values())) == 1, f"Package versions differ: {versions}"


def test_model_skala_dependency_accepts_supported_versions() -> None:
    """The model supports the previous runtime as well as the workspace runtime."""
    requirement = DEPENDENCIES["model"]["skala"]
    assert requirement.specifier, "The model must declare a Skala compatibility range"
    for supported in (Version("2026.9"), Version(PROJECTS["skala"]["version"])):
        assert supported in requirement.specifier, (
            f"{requirement} excludes Skala {supported}"
        )


def test_benchmark_skala_dependency_is_unversioned() -> None:
    """The workspace benchmark uses the local runtime without a release pin."""
    assert DEPENDENCIES["benchmark"]["skala"] == Requirement("skala")
