# Test layout

For a function-by-function description of the suite, see
[`test_suites.md`](test_suites.md).

The test suite is organized by backend and dependency boundary. Each directory
contains focused translation units and a small runner; the CMake target remains
the same as before, so a backend is still built and run as one CTest test.

- `core/` contains scalar CPU tests. Algorithm coverage is split into
  `kinematics_tests.cpp`, `jacobian_tests.cpp`, `center_of_mass_tests.cpp`, `rnea_tests.cpp`,
  `aba_tests.cpp`, and `configuration_tests.cpp`.
- `core/property/` contains randomized manifold and algorithm properties.
- `simd/` contains packed arithmetic, batch configuration, kinematics, center of mass,
  RNEA, ABA, and batch facade/view tests.
- `support/` holds shared fixtures, including `random_tree_model.hpp` (random trees with
  mixed joint families, floating bases and mimic followers, built constrained and free),
  `simd_batch_state.hpp` / `cuda_batch_state.hpp` (random batched states), and
  `pinocchio_center_of_mass.hpp` (Pinocchio comparison helpers).
- `cuda/` contains device configuration, model metadata, kinematics, center of mass,
  Jacobian derivative, RNEA, and ABA tests.
- `urdf/` contains parser, model/metadata/frame, and asset kinematics tests.
- `assets/` contains smoke tests for the project URDF assets.
- `../python/tests/` contains the pytest suite of the Python bindings (model building, dynamics identities,
  finite-difference checks of the derivatives, batch-versus-scalar parity on SIMD and, when a device is present, CUDA, validation and `float32`); see
  `docs/python.md`.
- `../examples/cpp/` and `../examples/python/` hold the guided examples ([docs/examples.md](../docs/examples.md)).
  They verify their own results, so each C++ example is a CTest test (`articulus_example_*`, when examples and
  tests are both enabled) and the Python ones run under `python/tests/test_examples.py`.
- `pinocchio/` and `assets/pinocchio_algorithm_tests.cpp` contain comparison
  tests only; Pinocchio is not part of the ordinary library tests.
- `structural/` contains the structural-error tests (model topology, names,
  limits, batch and launch-configuration sizes). Unlike every other suite these
  do not force runtime validation on, so they verify that structural checks
  fire in the shipped default build.
- `support/` contains test runners, shared assertions, and shared asset fixtures.

CTest labels make it possible to select a backend or category:

```text
ctest --test-dir build -L cpu
ctest --test-dir build -L simd
ctest --test-dir build -L cuda
ctest --test-dir build -L pinocchio
ctest --test-dir build -L structural
```
