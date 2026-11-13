#!/usr/bin/env bash
# Builds the CUDA plugin wheels (articulus-cudaNN) for CPython 3.10-3.14 inside the manylinux CUDA image
# (docker/manylinux-cuda.Dockerfile), repairs them to manylinux_2_28 and checks PyPI's 100 MiB file limit.
# With a directory of `articulus` wheels it also installs each plugin next to its base wheel and imports
# `articulus.cuda` (no GPU needed). From the repository root:
#
#   docker build -f docker/manylinux-cuda.Dockerfile --build-arg CUDA_VERSION=13.4 -t articulus-manylinux-cuda13 docker
#   docker run --rm -v "$PWD":/io -w /io articulus-manylinux-cuda13 scripts/build_cuda_wheels.sh [BASE_WHEEL_DIR]
#
# Wheels land in wheelhouse/; ccache keeps the CUDA objects in build/ccache (CCACHE_DIR overrides), so only
# the first Python compiles the .cu files. PYTHONS overrides the versions ("cp310 cp311 ..."), and
# NVCC_THREADS nvcc's --threads (the plugins use 0, every architecture at once: constrained_dynamics.cu
# then peaks at ~9.5 GB; 2 takes ~5 GB, for 16 GB CI runners).
set -euo pipefail

major="${ARTICULUS_CUDA_VERSION%%.*}"
if [[ -z "${major}" ]]; then
    echo "ARTICULUS_CUDA_VERSION is not set: run this in docker/manylinux-cuda.Dockerfile" >&2
    exit 1
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
project="${root}/python/cuda${major}"
base_wheels="${1:-}"
pythons="${PYTHONS:-cp310 cp311 cp312 cp313 cp314}"
limit=$((100 * 1024 * 1024))

export CCACHE_DIR="${CCACHE_DIR:-${root}/build/ccache}"
export CCACHE_BASEDIR="${root}" CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-5G}"
export CMAKE_CUDA_COMPILER_LAUNCHER=ccache CMAKE_CXX_COMPILER_LAUNCHER=ccache
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

cuda_flags=()
if [[ -n "${NVCC_THREADS:-}" ]]; then
    cuda_flags=("-Ccmake.define.CMAKE_CUDA_FLAGS=--compress-mode=size --threads ${NVCC_THREADS}")
fi

raw="$(mktemp -d)"
mkdir -p "${root}/wheelhouse"
for tag in ${pythons}; do
    python="/opt/python/${tag}-${tag}/bin/python"
    echo "=== articulus-cuda${major} ${tag} (CUDA ${ARTICULUS_CUDA_VERSION})"
    "${python}" -m pip wheel -v --no-deps --wheel-dir "${raw}/${tag}" "${project}" \
        -Ccmake.define.ARTICULUS_WARNINGS_AS_ERRORS=ON \
        -Ccmake.define.ARTICULUS_NATIVE_ARCHITECTURE=x86-64-v3 "${cuda_flags[@]}"
    auditwheel repair --plat manylinux_2_28_x86_64 --wheel-dir "${root}/wheelhouse" "${raw}/${tag}"/*.whl
    wheel="$(ls "${root}/wheelhouse"/articulus_cuda"${major}"-*-"${tag}"-*.whl)"
    size="$(stat -c %s "${wheel}")"
    echo "${wheel##*/}: $((size / 1024 / 1024)) MiB"
    if ((size >= limit)); then
        echo "over PyPI's 100 MiB limit" >&2
        exit 1
    fi
    if [[ -n "${base_wheels}" ]]; then
        venv="${raw}/venv-${tag}"
        "${python}" -m venv "${venv}"
        "${venv}/bin/pip" install --quiet --find-links "${base_wheels}" "${wheel}"
        (cd / && "${venv}/bin/python" -I -W error -c \
            "import articulus; assert articulus.cuda is not None and articulus.cuda.__name__ == 'articulus_cuda${major}._cuda'; print('articulus.cuda:', articulus.cuda.__name__)")
    fi
    ccache --show-stats | grep -E "Hits|Misses" | head -3
done
rm -rf "${raw}"
