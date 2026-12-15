# Building from source

This covers the full build surface: the quick path, the optional backends and
loaders, and the dependency-resolution modes that back them. For writing code
against an already-built Articulus, see the [Guides](../guides/index.md); for the guided
examples, see [Examples](../examples/index.md); for the Python package, see
[Python bindings](../guides/python.md) and [Installation](../getting-started/installation.md).

## Quick build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The public core API is header-only and has no mandatory dependencies. Every
backend and loader below is opt-in through a CMake option.

## Continuous integration

`.github/workflows/ci.yml` runs on pushes to `master` and on pull requests:

| Job | What it does |
| --- | --- |
| `docs` | `scripts/check_docs.py` |
| `linux` | GCC and Clang with every CPU option on, plus a portable configuration without SLEEF, AVX2, or the viewer: builds, then runs `ctest` |
| `sanitizers` | Debug GCC with AddressSanitizer and UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`), AVX2 SIMD included: runs the CPU tests (core, SIMD, structural, I/O URDF/MJCF, assets) |
| `pinocchio` | the comparison tests, against a cached dependency prefix |
| `cuda` | compiles the CUDA backend and its tests; hosted runners have no GPU, so the CUDA tests report as skipped |
| `python` | builds the package and runs `python/tests`, with CPU PyTorch and JAX |

`.github/workflows/docs.yml` runs on documentation, public-header, and Python-binding changes: it builds the
Python bindings and stubs (`_core_stub`, `_viz_stub`, `_cuda_stub`) and prepares `docs/api/python/` for
`mkdocstrings`, runs `scripts/check_docs.py` and `docs/mathematics/code/check_lessons.py`, generates the C++
API reference with Doxygen and `scripts/doxygen/cpp_reference.py`, builds the site with
`zensical build --clean --strict`, and deploys on pushes to `master`.

`.github/workflows/deb.yml` builds and smoke-tests the C++ binary packages on packaging pull requests, manual
runs, and `v*` tags: `scripts/build_deb.sh` produces `libarticulus-dev` `.deb` packages for Ubuntu 22.04 and
24.04 (`amd64`), `scripts/build_cuda_deb.sh` produces the `libarticulus-cuda12-dev` and `libarticulus-cuda13-dev`
add-on `.deb` packages for the same Ubuntu releases, and `scripts/build_archive.sh` /
`scripts/build_cuda_archive.sh` produce relocatable `manylinux_2_28` `.tar.gz` archives (CPU and CUDA 12/13).
Each package is installed or unpacked and verified against `tests/install`; on `v*` tags the workflow publishes
all assets to the GitHub Release.

`.github/workflows/wheels.yml` builds and tests the Python wheels (`articulus` CPU wheels plus the
`articulus-cuda12` and `articulus-cuda13` CUDA plugin wheels) across supported Python versions and publishes
them on releases.

## Developer presets

`CMakePresets.json` provides fast local configurations with Ninja and
`compile_commands.json`:

| Preset | Compiler | Highlights | Build directory |
| --- | --- | --- | --- |
| `dev-clang` | Clang | RelWithDebInfo, URDF, SLEEF | `build/dev-clang` |
| `dev-clang-ccache` | Clang | `dev-clang` + `ccache` | `build/dev-clang-ccache` |
| `dev-gcc` | GCC | RelWithDebInfo, URDF, SLEEF | `build/dev-gcc` |
| `dev-gcc-ccache` | GCC | `dev-gcc` + `ccache` | `build/dev-gcc-ccache` |
| `dev-cuda` | GCC + NVCC | `dev-gcc` + CUDA, `-Werror` | `build/dev-cuda` |
| `dev-asan` | GCC | Debug + ASan/UBSan (matches CI sanitizers job) | `build/dev-asan` |
| `dev-full` | GCC | `dev-gcc` + viewer, benchmarks, examples, `-Werror` | `build/dev-full` |

```sh
cmake --preset dev-clang
cmake --build --preset dev-clang
ctest --preset dev-clang
```

For GCC:

```sh
cmake --preset dev-gcc
cmake --build --preset dev-gcc
```

When `ccache` is installed and writable, use the corresponding `-ccache`
preset. It keeps the same configuration and caches repeated compilations:

```sh
cmake --preset dev-clang-ccache
cmake --build --preset dev-clang-ccache
```

For example, the GCC cached variant is `dev-gcc-ccache`. Cached and uncached
presets use separate build directories, so switching between them does not
invalidate the other configuration.

The presets keep the default dependency mode, so configure with the usual
cache variables or use a user preset when an offline/prebuilt dependency
prefix is required.

## Formatting

```sh
scripts/format.sh
scripts/format.sh --check
```

This formats C/C++/CUDA source files with the repository's `.clang-format`
configuration. It does not touch Markdown, CMake files, dependency caches, or
build artifacts.

## Examples

```sh
cmake -S . -B build-examples \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_EXAMPLES=ON \
  -DARTICULUS_BUILD_IO=ON
cmake --build build-examples
./build-examples/articulus_example_01_inverse_kinematics
```

Add `-DARTICULUS_BUILD_CUDA=ON` for the CUDA examples and
`-DARTICULUS_BUILD_VIEWER=ON` for the browser viewer; see
[Examples](../examples/index.md) for what each of the guided examples shows.

URDFs that omit a simulator-provided floating base can opt into one with
`free_floating_base` (the guided examples pass it for floating robots), or
directly through `UrdfOptions::free_floating_base`. Programmatic models use
`Model::add_free_floating_base(...)`. The repository-local URDF and MJCF fixtures are
under [assets/urdf](https://github.com/upatras-lar/articulus/blob/master/assets/urdf) and
[assets/mjcf](https://github.com/upatras-lar/articulus/blob/master/assets/mjcf) (the URDF directories
also include visual/collision meshes for the browser viewer; only the Python sdist omits the meshes).

## CUDA backend

```sh
cmake -S . -B build-cuda -DARTICULUS_BUILD_CUDA=ON
cmake --build build-cuda
ctest --test-dir build-cuda --output-on-failure
```

CUDA code targets the detected local GPU by default
(`ARTICULUS_CUDA_ARCHITECTURES=native`, used when `CMAKE_CUDA_ARCHITECTURES` is
not set). Override this when cross-compiling or distributing binaries, for
example with `-DCMAKE_CUDA_ARCHITECTURES=86`, or with
`-DARTICULUS_CUDA_ARCHITECTURES=all-major` or a semicolon-separated list.
`-DARTICULUS_CUDA_STATIC_RUNTIME=ON` links the CUDA runtime statically, so that
only the NVIDIA driver is needed at run time (the Python wheels use it).

## Optimization and architecture flags

Release builds use `-O3` (or `/O2` with MSVC). Every configuration, Debug and
RelWithDebInfo included, uses host-native CPU instructions by default
(`-march=native` with GCC/Clang-family compilers), so each one compiles the
same SIMD path: the SIMD width follows the compiler's target, and without AVX2
the SIMD backend runs one robot at a time. The optimization level applies to
Articulus and to the private dependency-cache builds, including Pinocchio.
Set `ARTICULUS_ENABLE_NATIVE_ARCHITECTURE=OFF` for portable artifacts, or set
`ARTICULUS_NATIVE_ARCHITECTURE` to a deployment baseline such as `x86-64-v3`.
An architecture already in `CMAKE_CXX_FLAGS` (every configuration) or
`CMAKE_CXX_FLAGS_RELEASE` (Release) is kept instead.

The SIMD math library (SLEEF wrappers, `src/simd/math.cpp`) is always compiled
with AVX2 on x86-64. Compile the code that includes Articulus with AVX2 as well
(the default, or an `x86-64-v3` or newer baseline): the width-8 `float` and
width-4 `double` packs are AVX2 registers in that library and plain arrays
without AVX2, so a non-AVX2 file that uses those pack types directly and is
linked with it has two definitions of the same type. Articulus' own headers
only call the library under AVX2, so this only concerns such hand-written uses.

## Dependency resolution modes

The dependency resolver defaults to `AUTO`. It searches for installed CMake
packages and accepts only static TinyXML2, Boost, Pinocchio, and SLEEF targets
by default. When SLEEF or TinyXML2 is not found, `AUTO` fetches and builds it
privately (`ARTICULUS_FETCH_SIMD_URDF_DEPENDENCIES`, on by default), so a plain
`cmake -S . -B build` has the SIMD transcendentals, the URDF loader and the
viewer. Eigen, Boost and Pinocchio, needed only by the Pinocchio comparison
tests and benchmarks, are fetched only with
`-DARTICULUS_FETCH_MISSING_DEPENDENCIES=ON`; otherwise those targets are
skipped.

For an offline build, or one that must use only installed packages, set
`-DARTICULUS_FETCH_SIMD_URDF_DEPENDENCIES=OFF` (a missing SLEEF falls back to
scalar transcendentals, a missing TinyXML2 skips the URDF loader and the
viewer, each with a configure message) or `-DARTICULUS_DEPENDENCY_MODE=SYSTEM`
(a missing dependency is an error). Use `-DARTICULUS_BUILD_IO=OFF` to disable
the URDF loader. Installed packages in non-standard locations are found through
`ARTICULUS_EIGEN_DIR`, `ARTICULUS_TINYXML2_DIR`, `ARTICULUS_BOOST_DIR`,
`ARTICULUS_PINOCCHIO_DIR`, and `ARTICULUS_SLEEF_DIR` (their CMake package
directories). With TinyXML2 sources available (fetched, or given by
`ARTICULUS_TINYXML2_SOURCE_DIR`), `ARTICULUS_HIDE_IO_DEPENDENCIES` (on by
default) compiles TinyXML2 into the static `articulus_io` archive, so that
consumers of the loader do not link TinyXML2 themselves.

### SLEEF (CPU SIMD transcendentals)

The CPU SIMD math backend uses SLEEF for native `Pack<float, 8>` and
`Pack<double, 4>` transcendental operations when a static SLEEF build is
available. When enabled, it adds a private static implementation target and
statically links SLEEF through the build graph; SLEEF headers and types are
not part of the Articulus API and no shared SLEEF runtime library is required.
Disable it with `-DARTICULUS_ENABLE_SLEEF=OFF` for a fully header-only core
build (the scalar `std` math fallback remains active).

SLEEF can be fetched and built privately alongside Articulus:

```sh
cmake -S . -B build-sleef \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_DEPENDENCY_MODE=FETCH \
  -DARTICULUS_BUILD_IO=OFF
cmake --build build-sleef
ctest --test-dir build-sleef --output-on-failure
```

For a pre-built SLEEF archive, provide its package directory through
`ARTICULUS_SLEEF_DIR` or its include directory and static archive through
`ARTICULUS_SLEEF_INCLUDE_DIR` and `ARTICULUS_SLEEF_LIBRARY`.

### `FETCH`: a reproducible local reference build

```sh
cmake -S . -B build-fetch \
  -DARTICULUS_DEPENDENCY_MODE=FETCH \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_PINOCCHIO_TESTS=ON
cmake --build build-fetch
ctest --test-dir build-fetch --output-on-failure
```

`FETCH` pins TinyXML2, Eigen, urdfdom, console_bridge, Pinocchio, Boost, and
SLEEF to the versions declared in the top-level `CMakeLists.txt`
(`ARTICULUS_<NAME>_GIT_TAG` and `ARTICULUS_<NAME>_GIT_REPOSITORY` cache
variables, which can be overridden). It searches for static
Boost filesystem and serialization archives first; if they are unavailable,
it fetches and builds only those Boost components statically. Eigen is
header-only, so it is fetched as headers rather than compiled as a library.

### A private dependency cache, then `PREBUILT`

Pinocchio and its dependency graph are only needed by the optional comparison
tests. SLEEF, used by the CPU SIMD backend, can be cached in the same way. They
can be built once into a private local artifact cache with the separate
dependency-cache project. The default prefix is inside the build tree; it is
not `/usr`, `/usr/local`, or the Articulus install prefix:

```sh
cmake -S cmake/dependencies -B build-dependencies \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_DEPENDENCY_CACHE_PREFIX=$PWD/build-dependencies/prefix
cmake --build build-dependencies
```

This builds static dependency artifacts under `build-dependencies/prefix`,
including SLEEF when `ARTICULUS_CACHE_BUILD_SLEEF=ON` (the default). Use a
different private directory by changing `ARTICULUS_DEPENDENCY_CACHE_PREFIX`.
The cache project has no public package-install step; its prefix is simply a
private directory containing static CMake package artifacts, including
`include/sleef.h`, `lib/libsleef.a`, and the SLEEF package files when SLEEF is
enabled. If no static system Boost is available, the cache project fetches and
builds only Boost filesystem and serialization statically.

Then reuse those private artifacts and run the Pinocchio comparison tests:

```sh
cmake -S . -B build-prebuilt-pinocchio \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_DEPENDENCY_MODE=PREBUILT \
  -DARTICULUS_BUILD_PINOCCHIO_TESTS=ON \
  -DARTICULUS_PREBUILT_PREFIX=$PWD/build-dependencies/prefix \
  -DARTICULUS_TINYXML2_SOURCE_DIR=$PWD/build-dependencies/external/tinyxml2/src/articulus_dep_tinyxml2 \
  -DARTICULUS_TINYXML2_DIR=$PWD/build-dependencies/prefix/lib/cmake/tinyxml2 \
  -DARTICULUS_PINOCCHIO_DIR=$PWD/build-dependencies/prefix/lib/pinocchio/cmake
cmake --build build-prebuilt-pinocchio
ctest --test-dir build-prebuilt-pinocchio --output-on-failure
```

To build the Pinocchio comparison tests against the cache, configure the main
project with `ARTICULUS_BUILD_PINOCCHIO_TESTS=ON` and the same
`ARTICULUS_PREBUILT_PREFIX`.

### `PREBUILT` against dependencies built elsewhere

To reuse dependencies built and installed separately, use `PREBUILT` and point
CMake at their private package prefix or package directories:

```sh
cmake -S . -B build-prebuilt \
  -DARTICULUS_DEPENDENCY_MODE=PREBUILT \
  -DARTICULUS_PREBUILT_PREFIX=$PWD/build-dependencies/prefix \
  -DARTICULUS_TINYXML2_SOURCE_DIR=$PWD/build-dependencies/external/tinyxml2/src/articulus_dep_tinyxml2 \
  -DARTICULUS_TINYXML2_DIR=$PWD/build-dependencies/prefix/lib/cmake/tinyxml2 \
  -DARTICULUS_PINOCCHIO_DIR=$PWD/build-dependencies/prefix/lib/pinocchio/cmake
```

For a fully self-contained static `articulus_io` archive in a pre-built
workflow, also provide the private TinyXML2 source checkout with
`ARTICULUS_TINYXML2_SOURCE_DIR` (the dependency-cache project keeps it at
`build-dependencies/external/tinyxml2/src/articulus_dep_tinyxml2`). Otherwise
the archive still uses the static TinyXML2 package privately, but a final
static application link must include that archive as well.

For a TinyXML2 build without a package file, set
`ARTICULUS_TINYXML2_INCLUDE_DIR` and `ARTICULUS_TINYXML2_LIBRARY` to its
headers and static archive. `SYSTEM` is the strict equivalent for installed
packages and fails configuration if a required static dependency is absent.

### Pinocchio comparison tests

Pinocchio tests are optional. In `AUTO` mode they are built when a compatible
static `pinocchio` CMake package is found:

```sh
cmake -S . -B build-pinocchio -DARTICULUS_BUILD_PINOCCHIO_TESTS=ON
```

The optional `articulus_io` target itself is a static parser library. When
the TinyXML2 source tree is available, its objects are compiled into that
archive so TinyXML2 is not exposed as a link dependency. When only a
pre-built TinyXML2 archive is available, it is still linked statically and
privately for the build.
