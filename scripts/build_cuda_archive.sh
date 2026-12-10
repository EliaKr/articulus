#!/usr/bin/env bash
# Builds a self-contained relocatable Linux x86-64 binary archive (.tar.gz) containing the
# installed Articulus C++ package with CUDA support (core headers, AVX2 SIMD with private SLEEF,
# URDF loader, browser viewer, CUDA headers, libarticulus_cuda.a, and CMake package config).
# Intended to run inside docker/manylinux-cuda.Dockerfile for broad glibc compatibility.
#
# Usage: scripts/build_cuda_archive.sh [archive_name] [output_dir] [extra_cmake_args...]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
version="$(sed -n 's/^project(articulus VERSION \([0-9.]*\).*/\1/p' "${root}/CMakeLists.txt")"

cuda_major=""
if [[ -n "${ARTICULUS_CUDA_VERSION:-}" ]]; then
    cuda_major="${ARTICULUS_CUDA_VERSION%%.*}"
elif command -v nvcc >/dev/null 2>&1; then
    cuda_major="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p' | head -n 1)"
fi

default_name="articulus-cuda${cuda_major}-v${version}-linux-x86_64"
name="${1:-${default_name}}"
out_dir="${2:-${root}/dist/archive}"
if [[ $# -ge 2 ]]; then
    shift 2
elif [[ $# -eq 1 ]]; then
    shift 1
fi
mkdir -p "${out_dir}"
out_dir="$(cd "${out_dir}" && pwd)"

dep_mode="${ARTICULUS_DEPENDENCY_MODE:-FETCH}"
arch="${ARTICULUS_NATIVE_ARCHITECTURE:-x86-64-v3}"
cuda_archs="${ARTICULUS_CUDA_PACKAGE_ARCHITECTURES:-86-real;120-real;80-virtual}"
nvcc_threads="${NVCC_THREADS:-0}"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

work="$(mktemp -d "${TMPDIR:-/tmp}/articulus-cuda-archive.XXXXXX")"
trap 'rm -rf "${work}"' EXIT

# Force CMAKE_INSTALL_LIBDIR=lib so the archive layout is uniform across Debian/Ubuntu and
# RHEL/AlmaLinux/manylinux systems (which otherwise default to lib64).
cmake -S "${root}" -B "${work}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DARTICULUS_INSTALL=ON \
    -DARTICULUS_BUILD_TESTS=OFF \
    -DARTICULUS_BUILD_SIMD_TESTS=OFF \
    -DARTICULUS_BUILD_PYTHON=OFF \
    -DARTICULUS_BUILD_CUDA=ON \
    -DARTICULUS_BUILD_URDF=ON \
    -DARTICULUS_BUILD_VIEWER=ON \
    -DARTICULUS_ENABLE_SLEEF=ON \
    -DARTICULUS_HIDE_URDF_DEPENDENCIES=ON \
    -DARTICULUS_DEPENDENCY_MODE="${dep_mode}" \
    -DARTICULUS_NATIVE_ARCHITECTURE="${arch}" \
    -DCMAKE_CUDA_ARCHITECTURES="${cuda_archs}" \
    -DCMAKE_CUDA_FLAGS="--compress-mode=size --threads ${nvcc_threads}" \
    -DARTICULUS_WARNINGS_AS_ERRORS=ON \
    "$@"

cmake --build "${work}/build" -j "${jobs}"

stage="${work}/${name}"
cmake --install "${work}/build" --prefix "${stage}"

if find "${stage}" \( -name "sleef.h" -o -name "tinyxml2.h" \) | grep -q .; then
    echo "Private dependency header leaked into archive!" >&2
    exit 1
fi

for required in \
    "${stage}/lib/libarticulus_cuda.a" \
    "${stage}/lib/cmake/articulus/articulusCudaTargets.cmake" \
    "${stage}/include/articulus/cuda.hpp"; do
    if [[ ! -f "${required}" ]]; then
        echo "Missing expected CUDA file in archive: ${required}" >&2
        exit 1
    fi
done

cp "${root}/LICENSE" "${root}/README.md" "${root}/CHANGELOG.md" "${stage}/"

dest="${out_dir}/${name}.tar.gz"
tar -czf "${dest}" -C "${work}" "${name}"
echo "Built ${dest}"
