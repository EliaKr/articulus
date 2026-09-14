# Articulus

Articulus is a dependency-light rigid-body dynamics and kinematics library
intended for low-latency CPU execution and batched CPU/CUDA execution.

The current first slice contains:

- fixed, revolute, and prismatic runtime joints;
- `Vec3`, `Mat3`, `SO3`, and `SE3` operations;
- spatial motion, force, transform, and inertia types;
- explicit single-robot workspaces;
- scalar CPU forward kinematics and RNEA;
- an optional TinyXML2-based URDF loader;
- optional Pinocchio comparison tests using either a pre-built or fetched
  Pinocchio reference build.

The core target is header-only and has no runtime dependency on TinyXML2,
Eigen, Pinocchio, or any other third-party library.

## Build and test

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The dependency resolver defaults to `AUTO`. It searches for installed CMake
packages and accepts only static TinyXML2, Boost, and Pinocchio targets by
default. Missing optional dependencies are skipped without downloading
anything. Use `-DARTICULUS_BUILD_URDF=OFF` to disable the URDF loader.

For a reproducible local reference build, use CMake `FetchContent`:

```sh
cmake -S . -B build-fetch \
  -DARTICULUS_DEPENDENCY_MODE=FETCH \
  -DARTICULUS_BUILD_PINOCCHIO_TESTS=ON
cmake --build build-fetch
ctest --test-dir build-fetch --output-on-failure
```

`FETCH` pins TinyXML2, Eigen, urdfdom, console_bridge, and Pinocchio to the
versions declared in the top-level `CMakeLists.txt`. It searches for static
Boost filesystem and serialization archives first; if they are unavailable,
it fetches and builds only those Boost components statically. Eigen is
header-only, so it is fetched as headers rather than compiled as a library.

To reuse dependencies built and installed separately, use `PREBUILT` and
point CMake at their package prefix or package directories:

```sh
cmake -S . -B build-prebuilt \
  -DARTICULUS_DEPENDENCY_MODE=PREBUILT \
  -DARTICULUS_PREBUILT_PREFIX=/opt/articulus-deps \
  -DARTICULUS_TINYXML2_DIR=/opt/articulus-deps/lib/cmake/TinyXML2 \
  -DARTICULUS_PINOCCHIO_DIR=/opt/articulus-deps/lib/cmake/pinocchio
```

For a TinyXML2 build without a package file, set
`ARTICULUS_TINYXML2_INCLUDE_DIR` and `ARTICULUS_TINYXML2_LIBRARY` to its
headers and static archive. `SYSTEM` is the strict equivalent for installed
packages and fails configuration if a required static dependency is absent.

The native CUDA backend is optional:

```sh
cmake -S . -B build-cuda -DARTICULUS_BUILD_CUDA=ON
cmake --build build-cuda
ctest --test-dir build-cuda --output-on-failure
```

Pinocchio tests are optional. In `AUTO` mode they are built when a compatible
static `pinocchio` CMake package is found:

```sh
cmake -S . -B build-pinocchio -DARTICULUS_BUILD_PINOCCHIO_TESTS=ON
```

## Conventions

`SE3` poses map coordinates from the child frame into the parent frame:

```text
p_parent = R_parent_child * p_child + t_parent_child
```

`SpatialTransform` stores the equivalent Featherstone-style transform from
parent-frame motion coordinates to child-frame motion coordinates. Its
rotation maps parent vectors to child vectors, and its translation is the
child origin expressed in the parent frame.

The runtime model stores one body/joint record per link, with body zero as the
fixed root. Parent indices precede child indices. Joint axes are normalized and
expressed in the joint/child frame at zero configuration.

`SO3` currently uses a `Mat3` representation. That is an implementation
choice, not a restriction of the manifold API: the API is expressed in group
operations and tangent vectors so a quaternion-backed representation can be
added later without changing the rigid-body mathematics.
