#!/usr/bin/env bash
# Builds the libarticulus-dev Debian package for the current Linux distribution (core headers,
# AVX2 SIMD with private SLEEF, URDF loader with embedded TinyXML2, and browser viewer with
# embedded Three.js + TinyXML2).
#
# Usage: scripts/build_deb.sh [output_dir] [extra_cmake_args...]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out_dir="${1:-${root}/dist/deb}"
if [[ $# -gt 0 ]]; then
    shift
fi
mkdir -p "${out_dir}"
out_dir="$(cd "${out_dir}" && pwd)"

dep_mode="${ARTICULUS_DEPENDENCY_MODE:-FETCH}"
arch="${ARTICULUS_NATIVE_ARCHITECTURE:-x86-64-v3}"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

if [[ -n "${DEB_RELEASE:-}" ]]; then
    release="${DEB_RELEASE}"
elif [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    release="$(. /etc/os-release && if [[ -n "${VERSION_ID:-}" ]]; then echo "1~${ID}${VERSION_ID}"; else echo "1"; fi)"
else
    release="1"
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/articulus-deb.XXXXXX")"
trap 'rm -rf "${work}"' EXIT

cmake -S "${root}" -B "${work}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr \
    -DARTICULUS_INSTALL=ON \
    -DARTICULUS_BUILD_TESTS=OFF \
    -DARTICULUS_BUILD_SIMD_TESTS=OFF \
    -DARTICULUS_BUILD_PYTHON=OFF \
    -DARTICULUS_BUILD_CUDA=OFF \
    -DARTICULUS_BUILD_URDF=ON \
    -DARTICULUS_BUILD_VIEWER=ON \
    -DARTICULUS_ENABLE_SLEEF=ON \
    -DARTICULUS_HIDE_URDF_DEPENDENCIES=ON \
    -DARTICULUS_DEPENDENCY_MODE="${dep_mode}" \
    -DARTICULUS_NATIVE_ARCHITECTURE="${arch}" \
    -DARTICULUS_WARNINGS_AS_ERRORS=ON \
    "$@"

cmake --build "${work}/build" -j "${jobs}"

cpack --config "${work}/build/CPackConfig.cmake" -G DEB \
    -D "CPACK_DEBIAN_PACKAGE_RELEASE=${release}" \
    -B "${work}/package"

# Verify private dependency headers did not leak into the staged install tree.
if find "${work}/package/_CPack_Packages" \( -name "sleef.h" -o -name "tinyxml2.h" \) | grep -q .; then
    echo "Private dependency header leaked into Debian package!" >&2
    exit 1
fi

shopt -s nullglob
debs=("${work}"/package/*.deb)
if [[ ${#debs[@]} -eq 0 ]]; then
    echo "CPack produced no .deb files" >&2
    exit 1
fi

# GitHub Releases replaces ~ in asset filenames with ., so use - in the filename while keeping
# the proper Debian version inside the package control metadata.
for deb in "${debs[@]}"; do
    base="$(basename "${deb}")"
    dest="${out_dir}/${base//\~/-}"
    cp "${deb}" "${dest}"
    echo "Built ${dest}"
done
