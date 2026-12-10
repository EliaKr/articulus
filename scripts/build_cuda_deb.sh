#!/usr/bin/env bash
# Builds the libarticulus-cuda<N>-dev add-on Debian package for the current Linux distribution
# (CUDA headers, libarticulus_cuda.a, and articulusCudaTargets.cmake). Installs alongside
# libarticulus-dev (= <version>-<release>) without overlapping files.
#
# Usage: scripts/build_cuda_deb.sh [output_dir] [extra_cmake_args...]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
version="$(sed -n 's/^project(articulus VERSION \([0-9.]*\).*/\1/p' "${root}/CMakeLists.txt")"
out_dir="${1:-${root}/dist/deb}"
if [[ $# -gt 0 ]]; then
    shift
fi
mkdir -p "${out_dir}"
out_dir="$(cd "${out_dir}" && pwd)"

arch="${ARTICULUS_NATIVE_ARCHITECTURE:-x86-64-v3}"
cuda_archs="${ARTICULUS_CUDA_PACKAGE_ARCHITECTURES:-86-real;120-real;80-virtual}"
nvcc_threads="${NVCC_THREADS:-0}"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

if [[ -n "${DEB_RELEASE:-}" ]]; then
    release="${DEB_RELEASE}"
elif [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    release="$(. /etc/os-release && if [[ -n "${VERSION_ID:-}" ]]; then echo "1~${ID}${VERSION_ID}"; else echo "1"; fi)"
else
    release="1"
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/articulus-cuda-deb.XXXXXX")"
trap 'rm -rf "${work}"' EXIT

cmake -S "${root}" -B "${work}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr \
    -DARTICULUS_INSTALL=ON \
    -DARTICULUS_BUILD_TESTS=OFF \
    -DARTICULUS_BUILD_SIMD_TESTS=OFF \
    -DARTICULUS_BUILD_PYTHON=OFF \
    -DARTICULUS_BUILD_CUDA=ON \
    -DARTICULUS_BUILD_URDF=OFF \
    -DARTICULUS_BUILD_VIEWER=OFF \
    -DARTICULUS_ENABLE_SLEEF=OFF \
    -DARTICULUS_NATIVE_ARCHITECTURE="${arch}" \
    -DCMAKE_CUDA_ARCHITECTURES="${cuda_archs}" \
    -DCMAKE_CUDA_FLAGS="--compress-mode=size --threads ${nvcc_threads}" \
    -DARTICULUS_WARNINGS_AS_ERRORS=ON \
    "$@"

cmake --build "${work}/build" --target articulus_cuda -j "${jobs}"

cpack --config "${work}/build/CPackConfig.cmake" -G DEB \
    -D "CPACK_DEB_COMPONENT_INSTALL=ON" \
    -D "CPACK_COMPONENTS_ALL=cuda" \
    -D "CPACK_DEBIAN_PACKAGE_RELEASE=${release}" \
    -D "CPACK_DEBIAN_CUDA_PACKAGE_DEPENDS=libarticulus-dev (= ${version}-${release})" \
    -B "${work}/package"

# Verify no core or private files leaked into the CUDA add-on package.
if find "${work}/package/_CPack_Packages" \
    \( -name "articulusConfig.cmake" -o -name "articulusTargets.cmake" -o -name "sleef.h" -o -name "tinyxml2.h" \) \
    | grep -q .; then
    echo "Non-CUDA file leaked into CUDA add-on Debian package!" >&2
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
