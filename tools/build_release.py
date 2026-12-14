from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

PACKAGES = ("skala", "microsoft-skala", "skala-cuda12x", "skala-cuda13x")
PLACEHOLDER_PATTERN = re.compile(r"@[A-Z][A-Z0-9_]*@")
# TODO: drop this pin once gpu4pyscf-libxc-cuda12x fixes the "operation not supported" abort
# in xc_func_init on vGPU devices (0.9.0 fails on the A10-4Q CI runners; 0.8.1 works).
# Keep it in sync with the pin in pixi.toml.
EXTRA_DEPENDENCIES = {
    "skala-cuda12x": ["gpu4pyscf-libxc-cuda12x==0.8.1", "torch<2.15"],
}


def project_version(repository: Path) -> str:
    """Read the release version from the canonical project metadata."""
    with (repository / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    return str(metadata["project"]["version"])


def render_template(template: Path, replacements: dict[str, str]) -> str:
    """Render and validate a compatibility package project template."""
    rendered = template.read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)

    unresolved = sorted(set(PLACEHOLDER_PATTERN.findall(rendered)))
    if unresolved:
        raise ValueError(f"Unresolved template placeholders: {', '.join(unresolved)}")

    tomllib.loads(rendered)
    return rendered


def render_compatibility_pyproject(repository: Path, package: str) -> tuple[str, str]:
    """Render project metadata and return its import package name."""
    version = project_version(repository / "skala")
    if package == "microsoft-skala":
        template = (
            repository / ".github" / "workflows" / "pypi" / "microsoft-skala.toml"
        )
        module_name = "microsoft_skala"
        replacements = {"@VERSION@": version}
    else:
        template = repository / ".github" / "workflows" / "pypi" / "skala-cuda.toml"
        module_name = "skala_cuda"
        extra_dependencies = "".join(
            f'\n    "{requirement}",'
            for requirement in EXTRA_DEPENDENCIES.get(package, [])
        )
        replacements = {
            "@VERSION@": version,
            "@CUDA@": package.removeprefix("skala-cuda"),
            "@EXTRA_DEPENDENCIES@": extra_dependencies,
        }

    return module_name, render_template(template, replacements)


def prepare_source(repository: Path, staging: Path, package: str) -> None:
    """Create an isolated source tree for one distribution package."""
    runtime = repository / "skala"
    shutil.copy2(runtime / "README.md", staging / "README.md")
    shutil.copy2(runtime / "LICENSE.txt", staging / "LICENSE.txt")
    source_root = staging / "src"
    source_root.mkdir()

    if package == "skala":
        shutil.copy2(runtime / "pyproject.toml", staging / "pyproject.toml")
        shutil.copytree(runtime / "src" / "skala", source_root / "skala")
        return

    module_name, rendered = render_compatibility_pyproject(repository, package)
    (staging / "pyproject.toml").write_text(rendered, encoding="utf-8")

    module = source_root / module_name
    module.mkdir()
    (module / "__init__.py").write_text("from skala import *\n", encoding="utf-8")
    (module / "py.typed").touch()


def build_package(repository: Path, output: Path, package: str) -> None:
    """Build a wheel and source distribution without modifying the checkout."""
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{package}-") as temporary_directory:
        staging = Path(temporary_directory)
        prepare_source(repository, staging, package)
        subprocess.run(
            [sys.executable, "-m", "build", "--outdir", str(output), str(staging)],
            check=True,
        )


def main() -> None:
    """Build the requested compatibility distribution."""
    parser = argparse.ArgumentParser()
    parser.add_argument("package", choices=PACKAGES)
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()

    repository = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    build_package(repository, output, args.package)


if __name__ == "__main__":
    main()
