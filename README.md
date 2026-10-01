# Articulus Dynamics

<p align="center">
  <img src="docs/assets/articulus_logo.png" alt="Articulus Dynamics" width="760">
</p>

Articulus Dynamics is a dependency-light rigid-body dynamics and kinematics library
intended for low-latency CPU execution and batched CPU/CUDA execution.

The current implementation supports:

- fixed, unwrapped revolute/hinge, principal-angle continuous rotation,
  prismatic, 3D translation, screw, cylindrical, `SO(2)`, `SO(3)`, `SE(2)`,
  and `SE(3)` joints;
- a statically defined `JointModel`/`JointModelView` collection with variable
  configuration and tangent dimensions, implemented without a public joint-type
  enum or joint-type switch;
- arbitrary fixed frames attached to bodies, with CPU/SIMD/CUDA frame propagation;
- body, frame, and joint-local geometric Jacobians, and their time derivatives;
- total mass, center of mass (position, velocity, acceleration), its Jacobian, and
  the Jacobian's time derivative;
- `Vec2`, `Vec3`, `Mat3`, quaternion, `SO(2)`, `SO(3)`, `SE(2)`, and `SE(3)` operations;
- spatial motion, force, transform, and inertia types;
- one reusable `Workspace` for single-robot algorithm scratch memory;
- state-owning `simd::Batch`, non-owning `simd::BatchView`, and CUDA `Batch` APIs
  with a shared `BatchState` layout for batched execution;
- single-robot CPU forward kinematics, body/frame velocities and accelerations,
  RNEA, and ABA;
- CPU SIMD-batched configuration algorithms, forward kinematics, body/frame
  velocities and accelerations, RNEA, and ABA using one reusable packed workspace;
- whole-robot manifold configuration algorithms for integration, interpolation,
  differences, distances, zero/neutral states, bounded random states, and validity checks;
- batched CUDA forward kinematics, body/frame velocities and accelerations,
  Jacobians, RNEA, ABA, and manifold configuration algorithms;
- an optional TinyXML2-based URDF loader;
- Python bindings (nanobind, numpy) for the scalar, packed-SIMD batch and (optionally) CUDA batch algorithms,
  `float64` and `float32`, installable with `pip install .` (see `docs/python.md`);
- optional Pinocchio comparison tests using either a pre-built or fetched
  Pinocchio reference build.

The public core API is header-only. When enabled, the CPU SIMD transcendental
backend adds a private static implementation target and statically links SLEEF
through the build graph; SLEEF headers and types are not part of the Articulus
API and no shared SLEEF runtime library is required. Disable it with
`-DARTICULUS_ENABLE_SLEEF=OFF` for a fully header-only core build.

To expose the documentation target through CMake, configure with
`-DARTICULUS_BUILD_DOCS=ON` and build `articulus_docs`:

```sh
cmake -S . -B build-docs -DARTICULUS_BUILD_DOCS=ON
cmake --build build-docs --target articulus_docs
```

The detailed implementation contracts, including frame directions, storage
layouts, manifold conventions, workspace ownership, and current limits, are in
[docs/core.md](docs/core.md).

The developer-oriented architecture, mathematical conventions, performance
tradeoffs, extension workflow, storage decisions, and testing checklist are in
[docs/developers.md](docs/developers.md). The public headers carry Doxygen
comments; generate the API reference with `doxygen docs/Doxyfile` when Doxygen
is installed. The generated HTML/XML is written under `docs/api/` and is not
tracked. Doxygen is the current lightweight choice; Sphinx + Breathe is a good
future option if the project needs a hosted, versioned documentation site.

The algorithm equations and tree recursions are implemented once in the
internal `algorithm/detail/core` templates. Scalar, SIMD, and CUDA contexts
adapt that same implementation to ordinary values, packed robot lanes, or
device-resident robot environments; backend entry points provide only storage,
validation, scheduling, and launch details.

The common exception taxonomy and invalid-input rules are in
[docs/errors.md](docs/errors.md).

The step-by-step API guide with runnable CPU, SIMD, and CUDA examples is in
[docs/usage.md](docs/usage.md).

Eleven guided examples, identical in C++ and Python, cover the basics, fixed- and floating-base
simulation, inverse kinematics, inverse-dynamics control, gravity compensation, whole-body control of a
floating base, SIMD and CUDA batches, a robot viewer, and a multi-robot viewer scene; each checks its own results
and can be watched in a browser with `--viewer`
([docs/examples.md](docs/examples.md)).

The mathematical derivations and their compact API mapping are in
[docs/articulus_guide.pdf](docs/articulus_guide.pdf); the editable LaTeX source is
[docs/articulus_guide.tex](docs/articulus_guide.tex).

Analytical (closed-form) derivatives of RNEA and ABA and the mass-matrix inverse are
available on the scalar CPU path and, as batches, on the SIMD and CUDA backends; see "Analytical derivatives" in
[docs/usage.md](docs/usage.md).

The latest reproducible performance snapshot and benchmark methodology are in
[docs/benchmarks.md](docs/benchmarks.md). The report is generated from repeated runs
(median and percentiles, CUDA in float and double) by the scripts in
[scripts/benchmarks](scripts/benchmarks). A worked example of profiling and closing
part of a specific performance gap (CRBA versus Pinocchio) is in
[docs/crba_performance_investigation.md](docs/crba_performance_investigation.md).

The optional `articulus_urdf` target is a static parser library. When the
TinyXML2 source tree is available, its objects are compiled into that archive
so TinyXML2 is not exposed as a link dependency. When only a pre-built
TinyXML2 archive is available, it is still linked statically and privately for
the build.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Format C/C++/CUDA source files with the repository configuration:

```sh
scripts/format.sh
scripts/format.sh --check
```

The formatter does not modify Markdown, CMake files, dependency caches, or
build artifacts.

Build the optional examples (see [docs/examples.md](docs/examples.md); the CUDA one needs
`-DARTICULUS_BUILD_CUDA=ON`, the browser viewer `-DARTICULUS_BUILD_VIEWER=ON`) with:

```sh
cmake -S . -B build-examples \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_EXAMPLES=ON \
  -DARTICULUS_BUILD_URDF=ON
cmake --build build-examples
./build-examples/articulus_example_01_basics
```

URDFs that omit a simulator-provided floating base can opt into one with
`free_floating_base` (the guided examples pass it for floating robots), or directly through
`UrdfOptions::free_floating_base`. Programmatic models use
`Model::add_free_floating_base(...)`.

The repository-local URDF fixtures are under [assets/urdf](assets/urdf). Only
the URDF text is bundled; meshes are intentionally left for applications to
resolve separately.

Enable `-DARTICULUS_BUILD_CUDA=ON` to build and run the CUDA example as well.
See [docs/usage.md](docs/usage.md) for the CUDA build, batch layouts, and
benchmark commands.

The optional benchmarks support a synthetic 7-DoF arm plus the A1, G1, Go2,
Panda, and Talos URDFs through `--model arm|a1|g1|go2|panda|talos|all`
(`chain` remains accepted as an alias). RNEA and ABA are separate host
executables. Pinocchio, when enabled with
`-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`, contributes only single-robot
scalar CPU reference rows for every selected model; it is not linked into the
CUDA benchmark. All URDF assets use a valid neutral configuration; Go2 also
has valid `standing` and `crouched` poses. Select one with `--pose` or run all
available poses with `--pose all`. Use
`--merge-fixed on` for the standard comparison against Pinocchio: both loaders
collapse fixed joints into the articulated model while retaining fixed-link
frames. Use `--merge-fixed off` only to study the unmerged Articulus topology.
For floating-root benchmarks, add `--free-floating-base on`; the host
Pinocchio row then uses a free-flyer too.

The multi-step simulation benchmark (`articulus_simulation_benchmark`, built
when Pinocchio comparison benchmarks are enabled) runs three fixed/floating-
base control scenarios and reports a CPU scalar, CPU-loop, SIMD, and
Pinocchio row per scenario, the same backend set as RNEA/ABA/CRBA/kinematics;
`articulus_cuda_benchmark` adds the matching CUDA-f64/CUDA-f32 rows (no
Pinocchio dependency, like its other rows). See the "Multi-step simulation"
section of [docs/benchmarks.md](docs/benchmarks.md) for the scenario
descriptions, including the floating-base contact-balance solve's modeling
limits. Host benchmark executables accept `--precision float|double` and
`--threads N` (`0` means automatic worker selection); CUDA accepts the same
precision choices plus `--threads-per-block N` for explicit launch geometry.

Release builds use `-O3` (or `/O2` with MSVC) and, by default, host-native
CPU instructions (`-march=native` with GCC/Clang-family compilers). This is
enabled for Articulus and for the private dependency-cache builds, including
Pinocchio. Set `ARTICULUS_ENABLE_NATIVE_ARCHITECTURE=OFF` for portable
artifacts, or set `ARTICULUS_NATIVE_ARCHITECTURE` to a deployment baseline such
as `x86-64-v3`. The native setting is intentionally not applied to Debug
builds.

For an optional comparison with the PyTorch-native [Bard](https://github.com/YueWang996/bard-pytorch-dynamics)
library, install Bard in a separate Python environment and run
`scripts/benchmarks/bard_benchmark.py`. The comparison is restricted to G1 and
Go2, whose URDFs have no mimic joints:

```sh
PYTHONPATH=build-prebuilt-pinocchio/python \
  python3 scripts/benchmarks/bard_benchmark.py \
  --precision float --device both --backend all
```

The script reports batch and per-robot times for Jacobian, RNEA, ABA, and CRBA.
It prepares Bard's batch-first tensors and Articulus' batch-last tensors before
timing; Bard's `update_kinematics()` and all transfers/conversions are also
outside the timed regions. `--floating-base` enables the same floating-base
model in both libraries, `--threads` controls Articulus SIMD workers, and
`--torch-threads` controls Bard's CPU PyTorch thread count. CUDA rows use
automatic Articulus launch selection and keep results on the device. With
`--backend all`, each row also performs an untimed checksum/max-difference
check against Bard; the Jacobian's spatial-row ordering is normalized before
comparison.

The dependency resolver defaults to `AUTO`. It searches for installed CMake
packages and accepts only static TinyXML2, Boost, Pinocchio, and SLEEF targets
by default. Missing optional dependencies are skipped without downloading
anything. Use `-DARTICULUS_BUILD_URDF=OFF` to disable the URDF loader.

The CPU SIMD math backend uses SLEEF for native `Pack<float, 8>` and
`Pack<double, 4>` transcendental operations when a static SLEEF build is
available. SLEEF can be fetched and built privately alongside Articulus:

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
`ARTICULUS_SLEEF_INCLUDE_DIR` and `ARTICULUS_SLEEF_LIBRARY`. If SLEEF is not
available, the scalar `std` math fallback remains active.

For a reproducible local reference build, use CMake `FetchContent`:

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

This builds static dependency artifacts under
`build-dependencies/prefix`, including SLEEF when
`ARTICULUS_CACHE_BUILD_SLEEF=ON` (the default). Use a different private
directory by changing `ARTICULUS_DEPENDENCY_CACHE_PREFIX`.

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

The cache project has no public package-install step. Its prefix is simply a
private directory containing static CMake package artifacts, including
`include/sleef.h`, `lib/libsleef.a`, and the SLEEF package files when SLEEF is
enabled. To build the
Pinocchio comparison tests against it, configure the main project with
`ARTICULUS_BUILD_PINOCCHIO_TESTS=ON` and the same
`ARTICULUS_PREBUILT_PREFIX`. If no static system Boost is available, the cache
project fetches and builds only Boost filesystem and serialization statically.

To reuse dependencies built and installed separately, use `PREBUILT` and
point CMake at their private package prefix or package directories:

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
`build-dependencies/external/tinyxml2/src/articulus_dep_tinyxml2`). Otherwise the archive
still uses the static TinyXML2 package privately, but a final static
application link must include that archive as well.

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

CUDA code targets the detected local GPU by default. Override this when
cross-compiling or distributing binaries, for example with
`-DCMAKE_CUDA_ARCHITECTURES=86`.

Pinocchio tests are optional. In `AUTO` mode they are built when a compatible
static `pinocchio` CMake package is found:

```sh
cmake -S . -B build-pinocchio -DARTICULUS_BUILD_PINOCCHIO_TESTS=ON
```

## References and acknowledgments

Articulus implements established rigid-body dynamics algorithms; it does not claim new ones.
The [Articulus Guide](docs/articulus_guide.pdf) cites the sources where each result is used and
ends with two reference lists, the scientific literature and the software and code
(source: [docs/references.bib](docs/references.bib)). The main sources are:

- R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008
  ([doi:10.1007/978-1-4899-7560-7](https://doi.org/10.1007/978-1-4899-7560-7)): the spatial-vector formulation
  and the ABA/CRBA/RNEA recursions used throughout.
- J. Y. S. Luh, M. W. Walker, R. P. C. Paul, "On-line computational scheme for mechanical manipulators",
  *J. Dyn. Syst. Meas. Control* 102(2), 1980 ([doi:10.1115/1.3149599](https://doi.org/10.1115/1.3149599)): RNEA.
- R. Featherstone, "The calculation of robot dynamics using articulated-body inertias",
  *IJRR* 2(1), 1983 ([doi:10.1177/027836498300200102](https://doi.org/10.1177/027836498300200102)): ABA.
- M. W. Walker, D. E. Orin, "Efficient dynamic computer simulation of robotic mechanisms",
  *J. Dyn. Syst. Meas. Control* 104(3), 1982 ([doi:10.1115/1.3139699](https://doi.org/10.1115/1.3139699)): CRBA.
- J. Carpentier, N. Mansard, "Analytical derivatives of rigid body dynamics algorithms", RSS 2018
  ([doi:10.15607/RSS.2018.XIV.038](https://doi.org/10.15607/RSS.2018.XIV.038)) and J. Carpentier,
  "Analytical inverse of the joint space inertia matrix", 2018
  ([hal-01790934](https://laas.hal.science/hal-01790934)): the derivative and inverse-mass-matrix recursions.
- J. Solà, J. Deray, D. Atchuthan, "A micro Lie theory for state estimation in robotics", 2018
  ([arXiv:1812.01537](https://arxiv.org/abs/1812.01537)): the manifold/Lie-group conventions.
- J. Carpentier et al., "The Pinocchio C++ library", SII 2019
  ([doi:10.1109/SII.2019.8700380](https://doi.org/10.1109/SII.2019.8700380)): the reference implementation used
  by the comparison tests and benchmarks; Articulus' `Local`, `LocalWorldAligned`, and `World` reference frames
  correspond to Pinocchio's `LOCAL`, `LOCAL_WORLD_ALIGNED`, and `WORLD`.

Third-party code: SLEEF (optional AVX2 sine/cosine), TinyXML2 (URDF loader), the CUDA toolkit (CUDA backend), and,
for the optional comparison tests and benchmarks only, Pinocchio with Eigen, Boost, urdfdom, and console_bridge.
The URDF robot descriptions under `assets/` (Unitree A1, G1, Go2; Franka Emika Panda; TALOS) are third-party
assets and remain subject to their own licenses.

## Conventions

`SE3` poses map coordinates from child frame $C$ into parent frame $P$.
We write the pose as ${}^{P}\!T_C$:

```math
{}^{P}\!\mathbf{x}
  ={}^{P}\!R_C\,{}^{C}\!\mathbf{x}+{}^{P}\!\mathbf{t}_C.
```

The superscript on a vector identifies its expression frame. For example,
${}^{C}\!\boldsymbol{\omega}={}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega}$
maps parent-expressed angular velocity components into child components.

`SpatialTransform` stores the equivalent Featherstone-style motion transform
${}^{C}\!X_P$ from parent-frame motion coordinates to child-frame motion
coordinates. Its rotation is ${}^{C}\!R_P$ and its displacement is
${}^{P}\!r_C={}^{P}\!t_C$, the child origin expressed in the parent frame.

The runtime model stores one body/joint record per dynamic link component, with
body zero as the fixed root. Parent indices precede child indices. Joint axes
are normalized and expressed in the joint/child frame at zero configuration.
The URDF loader can collapse fixed-joint components; removed links remain
available as model frames.

Joint configuration storage uses one unwrapped scalar for revolute/hinge joints,
one principal-angle scalar for continuous rotation and `SO(2)`, one scalar for
prismatic and screw joints; `(translation[3])` for 3D translation; `(rotation,
translation)` for cylindrical joints;
`(angle, translation[2])` for `SE(2)`; a unit quaternion in `(w, x, y, z)`
order for `SO(3)`; and
`(quaternion[w,x,y,z], translation[3])` for `SE(3)`. Tangent storage uses the
matching scalar, linear, or angular-plus-linear layouts; in particular,
`SE(2)` uses `(angular_z, linear_x, linear_y)`, while `SO(3)` and `SE(3)` use
`(angular[3])` and `(angular[3], linear[3])`. Pinocchio comparisons remap these
coordinates to its conventions.

`SO3` uses `Mat3` for spatial transforms because transforms are applied to
vectors frequently and the fixed-size matrix is straightforward for SIMD and
CUDA. Joint configurations use quaternions to avoid storing redundant nine-
scalar rotation matrices; both representations expose the same manifold API.

Frames are separate from bodies and joints. Adding a frame does not change the
configuration or tangent dimensions. `Model::add_frame` takes a `frame -> body`
pose. `forward_kinematics` computes bodies only, `update_frames` updates frame
poses from already-computed body poses, and `forward_frame_kinematics` computes
both. Jacobians use the `[angular; linear]` ordering and are
returned as $6\times n_v$ column-major matrices. CPU Jacobians use `Workspace`, which
also owns the Jacobian propagation scratch memory; CUDA
batch Jacobian storage is allocated only when a batched Jacobian is requested.
`compute_jacobians_time_derivative` caches the joint columns and their rates for repeated
derivative queries. The center-of-mass Jacobian is $3\times n_v$ in the same layout. `body_jacobian_time_derivative`,
`frame_jacobian_time_derivative` and `center_of_mass_jacobian_time_derivative` return the
total time derivative of those Jacobians for $\dot q=v$, so $Ja+\dot Jv$ is the
acceleration of the velocity $Jv$ in the same reference convention (for `Local`, the spatial
acceleration).

For motion queries, `frame_velocity` and `frame_acceleration` compute one
registered frame from cached body motion, while `update_frame_velocities` and
`update_frame_accelerations` populate every registered frame. SIMD and CUDA
provide the same target-only scope and avoid copying unrelated frame results.

Single-robot algorithm calls consistently place arguments in the order
`model, workspace, inputs, outputs`. CUDA calls use the analogous
`model, batch, inputs, outputs` order, with the optional stream last.

<p align="center">
  <img src="docs/assets/articulus_logo_small.png" alt="Articulus logo mark" height="110">
</p>
