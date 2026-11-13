# The manylinux_2_28 image (AlmaLinux 8, GCC 14, CPython 3.10-3.14 in /opt/python) with a CUDA toolkit, for
# building the CUDA plugin wheels (articulus-cuda12, articulus-cuda13); scripts/build_cuda_wheels.sh runs in it.
#
#   docker build -f docker/manylinux-cuda.Dockerfile --build-arg CUDA_VERSION=13.4 -t articulus-manylinux-cuda13 .
#
# Only the compiler and the runtime are installed (cuda-minimal-build: nvcc, cudart, CCCL): the wheels link
# cudart statically and need no other CUDA library. CUDA 12.9 is the last 12.x and the first-class 12.x for
# sm_120; both versions support GCC 14.
ARG BASE_IMAGE=quay.io/pypa/manylinux_2_28_x86_64
FROM ${BASE_IMAGE}

ARG CUDA_VERSION=13.4
RUN dnf config-manager --add-repo \
        https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo \
    && dnf install -y "cuda-minimal-build-$(echo "${CUDA_VERSION}" | tr . -)" \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# ccache 4 (EPEL's 3.7 predates nvcc support): the .cu objects do not depend on the Python version, so they
# are compiled once and reused by the wheels of every other Python.
ARG CCACHE_VERSION=4.14.3
ARG CCACHE_SHA256=d553fac006ed93a37342cee9228cf4e13dd66690fa1a8075c54c7bace9b72ae6
RUN curl -fsSL -o /tmp/ccache.tar.xz \
        "https://github.com/ccache/ccache/releases/download/v${CCACHE_VERSION}/ccache-${CCACHE_VERSION}-linux-x86_64-musl-static.tar.xz" \
    && echo "${CCACHE_SHA256}  /tmp/ccache.tar.xz" | sha256sum -c - \
    && tar -xJf /tmp/ccache.tar.xz -C /tmp \
    && install -m 755 "/tmp/ccache-${CCACHE_VERSION}-linux-x86_64-musl-static/ccache" /usr/local/bin/ccache \
    && rm -rf /tmp/ccache*

ENV CUDA_HOME=/usr/local/cuda \
    CUDACXX=/usr/local/cuda/bin/nvcc \
    PATH=/usr/local/cuda/bin:${PATH} \
    ARTICULUS_CUDA_VERSION=${CUDA_VERSION}
