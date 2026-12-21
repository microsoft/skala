from __future__ import annotations

import tomllib
import zipfile
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
import skala
from tools import build_release, check_release_artifacts

REPOSITORY = Path(__file__).resolve().parents[2]


def test_runtime_version_matches_distribution_metadata() -> None:
    assert skala.__version__ == version("skala")


@pytest.mark.parametrize(
    ("package", "module_name", "dependencies", "supports_macos"),
    [
        ("microsoft-skala", "microsoft_skala", [], True),
        (
            "skala-cuda12x",
            "skala_cuda",
            [
                "gpu4pyscf-cuda12x>=1.9.3,<1.10",
                "gpu4pyscf-libxc-cuda12x==0.8.1",
                "torch<2.15",
            ],
            False,
        ),
        ("skala-cuda13x", "skala_cuda", ["gpu4pyscf-cuda13x>=1.9.3,<1.10"], False),
    ],
)
def test_render_compatibility_pyproject(
    package: str,
    module_name: str,
    dependencies: list[str],
    supports_macos: bool,
) -> None:
    module, rendered = build_release.render_compatibility_pyproject(REPOSITORY, package)
    generated: dict[str, Any] = tomllib.loads(rendered)
    project: dict[str, Any] = generated["project"]

    assert module == module_name
    assert project["name"] == package
    assert project["version"] == build_release.project_version(REPOSITORY / "skala")
    assert project["dependencies"] == [
        f"skala=={project['version']}",
        *dependencies,
    ]
    assert ("Operating System :: MacOS" in project["classifiers"]) is supports_macos
    assert build_release.PLACEHOLDER_PATTERN.search(rendered) is None

    module_path = f"src/{module_name}"
    assert generated["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        module_path
    ]


def test_render_template_rejects_unresolved_placeholders(tmp_path: Path) -> None:
    template = tmp_path / "pyproject.toml"
    template.write_text('[project]\nname = "@NAME@"\nversion = "@VERSION@"\n')

    with pytest.raises(ValueError, match="@VERSION@"):
        build_release.render_template(template, {"@NAME@": "example"})


def test_render_template_rejects_invalid_toml(tmp_path: Path) -> None:
    template = tmp_path / "pyproject.toml"
    template.write_text("[project\n")

    with pytest.raises(tomllib.TOMLDecodeError):
        build_release.render_template(template, {})


@pytest.mark.parametrize("filename", ["layers.py", "model.py"])
def test_sdist_rejects_trainable_runtime_sources(tmp_path: Path, filename: str) -> None:
    artifact = tmp_path / "skala-1.0.0.tar.gz"
    path = PurePosixPath("src/skala/functional") / filename

    with pytest.raises(ValueError) as exc_info:
        check_release_artifacts.assert_no_forbidden_paths({path}, artifact)

    assert str(path) in str(exc_info.value)


def test_matching_skala_artifacts_excludes_compatibility_distributions(
    tmp_path: Path,
) -> None:
    runtime_artifacts = {
        "skala-1.0.0-py3-none-any.whl",
        "skala-1.0.0.tar.gz",
    }
    compatibility_artifacts = {
        "skala_cuda12x-1.0.0-py3-none-any.whl",
        "skala_cuda12x-1.0.0.tar.gz",
        "skala_cuda13x-1.0.0-py3-none-any.whl",
        "skala_cuda13x-1.0.0.tar.gz",
    }
    for filename in runtime_artifacts | compatibility_artifacts:
        (tmp_path / filename).touch()

    artifacts = check_release_artifacts.matching_artifacts(tmp_path, "skala")

    assert {artifact.name for artifact in artifacts} == runtime_artifacts


@pytest.mark.parametrize(
    ("name", "version"), [("wrong-package", "1.0"), ("skala", "2.0")]
)
def test_release_rejects_mislabeled_wheel(
    tmp_path: Path, name: str, version: str
) -> None:
    artifact = tmp_path / "skala-1.0-py3-none-any.whl"
    with zipfile.ZipFile(artifact, "w") as wheel:
        wheel.writestr(
            "skala-1.0.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n"
        )
    with pytest.raises(ValueError, match="Expected skala 1.0"):
        check_release_artifacts.check_version(artifact, "skala", "1.0")


def test_release_accepts_normalized_wheel_version(tmp_path: Path) -> None:
    artifact = tmp_path / "skala-2027.1-py3-none-any.whl"
    with zipfile.ZipFile(artifact, "w") as wheel:
        wheel.writestr(
            "skala-2027.1.dist-info/METADATA", "Name: skala\nVersion: 2027.01\n"
        )
    check_release_artifacts.check_version(artifact, "skala", "2027.01")
