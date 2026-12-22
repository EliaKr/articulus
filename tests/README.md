# Test layout

For a family-by-family description of the suite, see
[`test_suites.md`](test_suites.md).

The test suite is organized by backend and dependency boundary. Each directory
builds one executable from a small runner (`main.cpp`/`main.cu`) and one source
per test *family*: `aba_tests.cpp` is family `aba`. Each family returns a list of
named cases (one per float/double or SIMD-width variant), and a failing case does
not stop the others.

CMake registers one CTest test per family, named `<executable>.<family>` (for
example `articulus_simd_tests.aba`) and labelled with both its backend and its
family name. A new `<family>_tests.cpp` must also be added to its directory's
runner: the runner rejects an unknown family, so a missing entry fails the test.
The single-source structural executables are one CTest test each.

An executable can also be run directly:

```text
articulus_simd_tests --list              # families and their cases
articulus_simd_tests aba                 # one family
articulus_simd_tests aba light_links     # cases of a family whose name contains a substring
```

The backend directories use the same family names, so the same algorithm family can be found
(and selected with `ctest -L <family>`) on every backend:

| Family | `core/` | `simd/` | `cuda/` | `pinocchio/` | Contents |
| --- | :-: | :-: | :-: | :-: | --- |
| `math` | ✓ | | | | constants, vectors/matrices, spatial algebra, inertia kernels |
| `pack` | | ✓ | | | packed SIMD arithmetic and transcendentals |
| `lie` | ✓ | | ✓ | ✓ | SO(2)/SO(3)/SE(2)/SE(3) maps, accuracy, Gram-Schmidt, Lie-group derivatives |
| `model` | ✓ | | ✓ | | joint collection, layouts, casting, joint manifolds, model metadata |
| `configuration` | ✓ | ✓ | ✓ | ✓ | neutral/random/valid, integrate/difference/interpolate/distance |
| `kinematics` | ✓ | ✓ | ✓ | ✓ | FK, frames, velocities, accelerations, World frame, axis specialization |
| `frame_kinematics` | ✓ | ✓ | ✓ | | multi-frame poses, velocities, accelerations, and their JVPs/VJPs |
| `jacobian` | ✓ | ✓ | ✓ | | Jacobians and their time derivatives |
| `center_of_mass` | ✓ | ✓ | ✓ | ✓ | total mass, COM, COM Jacobian and derivative |
| `energy` | ✓ | | | | kinetic and potential energy and their gradients/VJPs |
| `joint_dynamics` | ✓ | | | | armature, viscous damping, and Coulomb friction |
| `coriolis`, `centroidal` | ✓ | | | | nonlinear effects, Coriolis matrix, centroidal dynamics and their products: identities, differences, adjoints |
| `coriolis_centroidal` | | ✓ | ✓ | ✓ | the same, against the scalar routines per robot, and against Pinocchio |
| `rnea` / `aba` / `crba` | ✓ | ✓ | ✓ | | inverse/forward dynamics, mass matrix, numerical edge cases |
| `dynamics` | | | | ✓ | RNEA and ABA (random chain, spherical/free model, Go2) |
| `contacts` | ✓ | ✓ | ✓ | ✓ | contact sets, contact Jacobians, accelerations, forces in RNEA/ABA, and derivatives |
| `constrained_dynamics` | ✓ | ✓ | ✓ | ✓ | constrained ABA, impulse dynamics, Delassus matrix, and derivatives |
| `derivatives` / `jvp` / `vjp` | ✓ | ✓ | ✓ | | analytical, directional, and cotangent derivatives |
| `parameter_derivatives` | ✓ | | | | parameter JVPs/VJPs, dense regressors, and Log-Cholesky conversions |
| `parameters` | | ✓ | ✓ | | per-robot inertias, gravity, armature, damping, and friction overrides |
| `step` | | ✓ | | | semi-implicit Euler `step`, `constrained_step`, and their JVPs/VJPs |
| `thread_team` | | ✓ | | | SIMD worker pool scheduling and concurrency |
| `umbrella_header` | | ✓ | | | `<articulus/algorithm/simd.hpp>` umbrella header compilation |
| `mimic` | ✓ | | | | mimic-joint semantics; SIMD and CUDA run each algorithm family on a mimic model (`mimic<...>` cases) |
| `all_joints` | ✓ | ✓ | ✓ | | end-to-end coverage across all joint types (revolute through free/SE(3)) |
| `physics` | ✓ | ✓ | ✓ | | physical conservation laws, Euler rigid-body dynamics, and contact impulse invariants |
| `degenerate_models` | ✓ | ✓ | ✓ | | empty (0-body), single-fixed-body, zero-DoF, and massless-body edge cases |
| `regime` | | | ✓ | | CUDA execution regimes (thread/warp/block), wide branching trees, and regime configuration |
| `batch` | | ✓ | ✓ | | batch facade/views and batch-size boundaries |
| `allocation` | ✓ | ✓ | | | algorithm calls do not allocate |
| `error` | ✓ | ✓ | ✓ | | runtime input validation |
| `asset` | (`assets/`) | ✓ | ✓ | ✓ | repository URDF robots (A1, G1, Go2, Panda, Talos) |

- `core/` contains the scalar CPU tests, the reference for every other backend.
- `simd/` contains the SIMD batch tests, compared with the scalar results.
- `support/` holds shared fixtures and parity oracles, including `models.hpp` (small hand-built
  models shared by several families), `all_joints_model.hpp` (all-joint-types model),
  `no_dof_models.hpp` (empty/fixed/zero-DoF models), `random_scalar_models.hpp` (seeded random
  scalar chains and trees), `random_tree_model.hpp` (random trees with mixed joint families,
  floating bases and mimic followers, built constrained and free), `simd_batch_state.hpp` /
  `cuda_batch_state.hpp` (random batched states), `simd_mimic_model.hpp` / `cuda_mimic_batch.hpp`
  (the mimic model the SIMD and CUDA families run on), `cuda_ball_free_chain.hpp` (the CUDA
  kinematics/dynamics fixture), `parity/` (shared SIMD/CUDA scalar oracles and verifiers for
  `assets`, `branching_tree_batch`, `center_of_mass`, `derivatives`, `frame_kinematics`, `jvp_vjp`,
  `parameters`, and `physics`), and the Pinocchio comparison helpers (`pinocchio_common.hpp`,
  `pinocchio_center_of_mass.hpp`, `pinocchio_go2.hpp`, `pinocchio_manifold_joints.hpp`, ...).
- `cuda/` contains the CUDA batch tests, compared with the scalar results, plus
  `prod_smoke_tests.cu` (`articulus_cuda_prod_smoke_tests`, linking the production CUDA library
  with runtime validation off).
- `io/` contains the URDF and MJCF parser and model/metadata/frame tests.
- `viz/` contains the optional browser viewer and WebSocket/HTTP server tests (`articulus_viz_tests`).
- `assets/` contains the scalar tests on the project URDF assets (the SIMD, CUDA and
  Pinocchio asset tests are each backend's `asset` family).
- `../python/tests/` contains the pytest suite of the Python bindings (model building, dynamics identities,
  finite-difference checks of the derivatives, batch-versus-scalar parity on SIMD and, when a device is present, CUDA,
  PyTorch/JAX autodiff and CUDA-graph capture in `test_torch_cuda_graph.py`, validation, and `float32`),
  built on shared fixture/helper modules (`conftest.py`, `torch_helpers.py`, `jax_helpers.py`); see
  [docs/guides/python.md](../docs/guides/python.md).
- `../examples/cpp/` and `../examples/python/` hold the guided examples ([docs/examples/index.md](../docs/examples/index.md)).
  They verify their own results, so each C++ example is a CTest test (`articulus_example_*`, when examples and
  tests are both enabled) and the Python ones run under `python/tests/test_examples.py`.
- `pinocchio/` contains comparison tests only; Pinocchio is not part of the
  ordinary library tests.
- `structural/` contains the structural-error tests (model topology, names,
  limits, batch and launch-configuration sizes). Unlike every other suite these
  do not force runtime validation on, so they verify that structural checks
  fire in the shipped default build.
- `install/` contains the `articulus_install` test (label `install`), which installs the build tree to a
  temporary prefix and builds and runs a consumer CMake project against the installed package.

CTest labels make it possible to select a backend, category, or family:

```text
ctest --test-dir build -L aba    # ABA on every backend
ctest --test-dir build -L cpu
ctest --test-dir build -L simd
ctest --test-dir build -L cuda
ctest --test-dir build -L pinocchio
ctest --test-dir build -L io
ctest --test-dir build -L viz
ctest --test-dir build -L structural
```
