#!/usr/bin/env bash
# Builds a relocatable Linux x86-64 binary archive (.tar.gz) containing the installed Articulus
# C++ package (headers, static libraries with private SLEEF / embedded TinyXML2, and CMake
# package config). Intended to run inside manylinux_2_28_x86_64 for broad glibc compatibility.
#
# Usage: scripts/build_archive.sh [archive_name] [output_dir] [extra_cmake_args...]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
version="$(sed -n 's/^project(articulus VERSION \([0-9.]*\).*/\1/p' "${root}/CMakeLists.txt")"
name="${1:-articulus-v${version}-linux-x86_64}"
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
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

work="$(mktemp -d "${TMPDIR:-/tmp}/articulus-archive.XXXXXX")"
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

stage="${work}/${name}"
cmake --install "${work}/build" --prefix "${stage}"

if find "${stage}" \( -name "sleef.h" -o -name "tinyxml2.h" \) | grep -q .; then
    echo "Private dependency header leaked into archive!" >&2
    exit 1
fi

cp "${root}/LICENSE" "${root}/README.md" "${root}/CHANGELOG.md" "${stage}/"

dest="${out_dir}/${name}.tar.gz"
tar -czf "${dest}" -C "${work}" "${name}"
echo "Built ${dest}"
