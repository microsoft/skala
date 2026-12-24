#!/usr/bin/env bash
# Package native sources from this checkout and a fresh default CPU configure.
set -euo pipefail
build=$(realpath "${1:?usage: build-source.sh BUILD_DIRECTORY OUTPUT_DIRECTORY}")
mkdir -p -- "${2:?missing output directory}"
out=$(realpath -- "$2")
cd "$(dirname "$0")/.."
version=$(sed -n 's/^project(SkalaXC VERSION \([0-9.]*\) LANGUAGES .*/\1/p' CMakeLists.txt)
name="SkalaXC-${version:?cannot read SkalaXC project version}"
stage="$out/$name"
mkdir "$stage"
trap 'rm -rf "$stage"' EXIT

git ls-files -z -- CMakeLists.txt Doxyfile.in cmake examples include licenses src tests |
  tar --null -T - -cf - | tar -xf - -C "$stage"
cp ../LICENSE.txt INSTALL.md "$stage/"
sed 's|](SkalaXC/licenses/|](licenses/|g' ../NOTICE.md > "$stage/NOTICE.md"
mkdir -p "$stage/data/skala_models"
cp "$build"/data/skala_models/{ldax,pbe,tpss,skala-1.1}.fun "$stage/data/skala_models/"

# Export only committed files, not build outputs or Git metadata.
for dep in gauxc integratorxx exchcxx linalg-cmake-modules skalaxc_highfive_bootstrap; do
  src="$build/_deps/$dep-src"
  [[ -e "$src/.git" ]] || { echo "Missing configured checkout: $src" >&2; exit 1; }
  git -C "$src" archive --prefix="vendor/$dep/" HEAD | tar -xf - -C "$stage"
done
include="$stage/vendor/gauxc/include"
GIT_CEILING_DIRECTORIES="$stage" git -C "$include" apply --no-index --whitespace=fix \
  "$PWD/cmake/gauxc-shell-tolerance.patch"
cp cmake/gauxc-shell-cutoff.hpp "$include/gauxc/util/skalaxc_shell_cutoff.hpp"
touch "$stage/vendor/SkalaXC-source"

cd "$out"
tar --sort=name --mtime=@0 --owner=0 --group=0 --mode='u=rwX,go=rX' \
  -czf "$name.tar.gz" "$name"
sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
