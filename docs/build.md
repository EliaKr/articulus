# Building Articulus

This covers the full build surface: the quick path, the optional backends and
loaders, and the dependency-resolution modes that back them. For writing code
against an already-built Articulus, see [usage.md](usage.md); for the guided
examples, see [examples.md](examples.md); for the Python package, see
[python.md](python.md).

## Quick build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The public core API is header-only and has no mandatory dependencies. Every
backend and loader below is opt-in through a CMake option.

## Installing

`cmake --install` writes the headers, the static helper libraries of the backends that were built,
and a relocatable CMake package. Fetch the dependencies so the SIMD math and the URDF loader are
included:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARTICULUS_DEPENDENCY_MODE=FETCH
cmake --build build
cmake --install build --prefix /opt/articulus
```

Then, in another project (with `CMAKE_PREFIX_PATH` containing the prefix):

```cmake
find_package(articulus 0.1 REQUIRED COMPONENTS urdf)
target_link_libraries(my_app PRIVATE articulus::articulus articulus::urdf)
```

| Target | Component | Installed when | Contents |
| --- | --- | --- | --- |
| `articulus::articulus` | always | always | the headers; links the SIMD math helper when SLEEF was found |
| `articulus::urdf` | `urdf` | the URDF loader is built | the URDF parser |
| `articulus::viewer` | `viewer` | `ARTICULUS_BUILD_VIEWER=ON` | the browser viewer, with its page embedded in the library |
| `articulus::cuda` | `cuda` | `ARTICULUS_BUILD_CUDA=ON` | the CUDA backend; the consumer also needs `enable_language(CUDA)` |

SLEEF and TinyXML2 stay private: consumers never look for them. TinyXML2 is compiled into the
libraries when its sources are available, and otherwise its archive is installed under a private name
next to them, as the SLEEF archive always is (`libarticulus_private_sleef.a`).

A package minor version is only compatible with itself until 1.0. A prebuilt shared SLEEF or
TinyXML2 (`ARTICULUS_REQUIRE_STATIC_DEPENDENCIES=OFF`) cannot be packaged, so it turns the install
rules off with a warning. Use `ARTICULUS_INSTALL=OFF` to omit them yourself; it defaults to `ON` in a
top-level project and `OFF` with the Python bindings or under `add_subdirectory`.

Set `ARTICULUS_NATIVE_ARCHITECTURE` to a baseline such as `x86-64-v3` for a package that will be
used on other machines. The architecture is part of the package: Release consumers compile with the
same `-march` as the libraries, which is what gives them the AVX2 SIMD path. With
`ARTICULUS_ENABLE_NATIVE_ARCHITECTURE=OFF` no flag is added, and consumers choose for themselves.

`ctest` covers this with `articulus_install`, which installs the build tree to a temporary prefix
and builds and runs the project in `tests/install` against it.

## Continuous integration

`.github/workflows/ci.yml` runs on pushes to `master` and on pull requests:

| Job | What it does |
| --- | --- |
| `docs` | `scripts/check_docs.py` |
| `linux` | GCC and Clang with every CPU option on, plus a portable configuration without SLEEF, AVX2, or the viewer: builds, then runs `ctest` |
| `pinocchio` | the comparison tests, against a cached dependency prefix |
| `cuda` | compiles the CUDA backend and its tests; hosted runners have no GPU, so the CUDA tests report as skipped |
| `python` | builds the package and runs `python/tests`, with CPU PyTorch |

## Developer presets

`CMakePresets.json` provides fast local configurations with Ninja and
`compile_commands.json`:

| Preset | Compiler | Compiler cache | Build directory |
| --- | --- | --- | --- |
| `dev-clang` | Clang | none | `build/dev-clang` |
| `dev-clang-ccache` | Clang | ccache | `build/dev-clang-ccache` |
| `dev-gcc` | GCC | none | `build/dev-gcc` |
| `dev-gcc-ccache` | GCC | ccache | `build/dev-gcc-ccache` |

```sh
cmake --preset dev-clang
cmake --build --preset dev-clang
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

This formats C/C++/CUDA source files with the repository's `.clangformat`
configuration. It does not touch Markdown, CMake files, dependency caches, or
build artifacts.

## Examples

```sh
cmake -S . -B build-examples \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_EXAMPLES=ON \
  -DARTICULUS_BUILD_URDF=ON
cmake --build build-examples
./build-examples/articulus_example_01_basics
```

Add `-DARTICULUS_BUILD_CUDA=ON` for the CUDA example and
`-DARTICULUS_BUILD_VIEWER=ON` for the browser viewer; see
[examples.md](examples.md) for what each of the fourteen guided examples shows.

URDFs that omit a simulator-provided floating base can opt into one with
`free_floating_base` (the guided examples pass it for floating robots), or
directly through `UrdfOptions::free_floating_base`. Programmatic models use
`Model::add_free_floating_base(...)`. The repository-local URDF fixtures are
under [assets/urdf](../assets/urdf); only the URDF text is bundled, meshes are
intentionally left for applications to resolve separately.

## CUDA backend

```sh
cmake -S . -B build-cuda -DARTICULUS_BUILD_CUDA=ON
cmake --build build-cuda
ctest --test-dir build-cuda --output-on-failure
```

CUDA code targets the detected local GPU by default. Override this when
cross-compiling or distributing binaries, for example with
`-DCMAKE_CUDA_ARCHITECTURES=86`.

## Release build flags

Release builds use `-O3` (or `/O2` with MSVC) and, by default, host-native CPU
instructions (`-march=native` with GCC/Clang-family compilers). This applies
to Articulus and to the private dependency-cache builds, including Pinocchio.
Set `ARTICULUS_ENABLE_NATIVE_ARCHITECTURE=OFF` for portable artifacts, or set
`ARTICULUS_NATIVE_ARCHITECTURE` to a deployment baseline such as `x86-64-v3`.
The native setting is intentionally not applied to Debug builds.

## Dependency resolution modes

The dependency resolver defaults to `AUTO`. It searches for installed CMake
packages and accepts only static TinyXML2, Boost, Pinocchio, and SLEEF targets
by default. Missing optional dependencies are skipped without downloading
anything. Use `-DARTICULUS_BUILD_URDF=OFF` to disable the URDF loader.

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
  -DARTICULUS_BUILD_URDF=OFF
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

`FETCH` pins TinyXML2, Eigen, urdfdom, console_bridge, and Pinocchio to the
versions declared in the top-level `CMakeLists.txt`. It searches for static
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

For a fully self-contained static `articulus_urdf` archive in a pre-built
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

The optional `articulus_urdf` target itself is a static parser library. When
the TinyXML2 source tree is available, its objects are compiled into that
archive so TinyXML2 is not exposed as a link dependency. When only a
pre-built TinyXML2 archive is available, it is still linked statically and
privately for the build.
