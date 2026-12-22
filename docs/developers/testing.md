# Testing

## Testing the backends

The dependency-free tests cover scalar CPU and CPU SIMD:

```sh
ctest --test-dir build --output-on-failure
```

`-DARTICULUS_BUILD_SIMD_TESTS=OFF` leaves out the CPU SIMD tests (the Python
package build does so). The asset tests, examples and benchmarks read the robot fixtures from
`ARTICULUS_ASSET_DIR` (default `assets/`, with `ARTICULUS_URDF_ASSET_DIR` and `ARTICULUS_MJCF_ASSET_DIR`
under it).

With CUDA enabled, the same command adds `articulus_cuda_tests`. The CUDA test
is marked skippable when no usable device is available. The backend tests
compare batched results against scalar CPU results, including RNEA and ABA,
external forces, body/frame propagation, Jacobians, manifold configuration
operations, and non-multiple-of-width SIMD tails. When modifying CUDA kernels or `algorithm_core` `Exec` passes, run `articulus_cuda_tests`
across every execution regime (the `regime` family also checks `LaunchConfig::regime`
in-process on wide trees, mimic RNEA, and floating-base humanoids with contacts) and verify
zero shared-memory hazards under `compute-sanitizer`:

```sh
for r in auto thread warp block; do
  ARTICULUS_CUDA_REGIME=$r ./build/articulus_cuda_tests
done
compute-sanitizer --tool racecheck ./build/articulus_cuda_tests regime
```

Optional URDF and Pinocchio comparison tests remain separate from the public
library and can be enabled with the private dependency prefix described in
[Building from source](building.md#a-private-dependency-cache-then-prebuilt).

## Verification strategy

The tests are split so core correctness never depends on an external reference:

* `articulus_core_tests` provides direct smoke and API coverage, plus deterministic
  random states, group round-trips, finite-difference Jacobians, spatial duality,
  gravity gradients, mass-matrix identities, standalone physical-law checks
  (`physics`), empty/zero-DoF/massless edge models (`degenerate_models`), invalid
  model operations, and edge dimensions.
* `articulus_io_tests` covers valid URDF and MJCF models (including official MuJoCo Menagerie fixtures) plus malformed XML and invalid graph
  and attribute cases.
* `articulus_asset_tests` loads the repository's A1, G1, Go2, Panda, and Talos
  URDF fixtures and checks neutral validity, merged/unmerged dimensions, FK,
  RNEA, and ABA.
* `articulus_pinocchio_tests` is optional and compares valid URDF models,
  manifold joints, randomized scalar chains, FK, RNEA, and local/world-aligned/world Jacobians
  against a private static reference build; its `asset` family repeats FK, RNEA, and ABA
  comparisons for all five repository robot fixtures using joint-name mappings.

The full per-family breakdown across scalar CPU, SIMD, CUDA, I/O, structural,
and Pinocchio executables is maintained in
[`tests/test_suites.md`](https://github.com/upatras-lar/articulus/blob/master/tests/test_suites.md).

Run the dependency-free checks with:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARTICULUS_BUILD_IO=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

Add the optional parser/reference checks by enabling the corresponding CMake
options and pointing them at the private dependency prefix described in
[Building from source](building.md#a-private-dependency-cache-then-prebuilt).

## Testing strategy

Run the smallest relevant layer first:

```sh
cmake -S . -B build-dev -DCMAKE_BUILD_TYPE=Debug \
  -DARTICULUS_ENABLE_RUNTIME_VALIDATION=ON
cmake --build build-dev
ctest --test-dir build-dev --output-on-failure
```

Useful test categories are:

* identity and round-trip tests for math/manifold operations;
* standalone physical invariants (`physics`: energy/momentum conservation, Euler's equations, contact impulses, Lagrange multipliers);
* degenerate-model edge cases (`degenerate_models`: 0-body, fixed-only, zero-DoF, and massless-body models);
* structural model tests for parent order, offsets, frames, physical inertias, and limits;
* scalar numerical tests against hand values or a trusted reference;
* finite-difference checks for derivatives;
* allocation tests around the first call after workspace construction;
* scalar/SIMD/CUDA agreement tests using the same model and state layout (shared per-family oracles under `tests/support/parity/`); and
* optional Pinocchio comparisons, remembering that fixed-joint merging and
  floating-base choices must match before numerical differences are meaningful.

### Source-based coverage

Clang source-based coverage is configured via the `dev-coverage` preset in
`CMakePresets.json` and driven by `scripts/coverage.sh`:

```sh
./scripts/coverage.sh          # prints llvm-cov report summary
./scripts/coverage.sh --html   # also writes build/dev-coverage/html/index.html
```

For changes to a hot loop, add or update a benchmark only after correctness
tests pass. Benchmark changes belong with their methodology and should not be
used as a substitute for a regression test. A new benchmark row goes in the
family source of its algorithm on every backend it runs on
([`benchmarks/README.md`](https://github.com/upatras-lar/articulus/blob/master/benchmarks/README.md)); give it the same algorithm
name on every backend and a checksum of robot 0's whole output computed from the
shared states, so `make_tables.py` can verify that the backends compute the same
thing, and run `ctest -L benchmark` before publishing. Keep generated benchmark results
and unrelated working-tree changes intact when working on documentation or
algorithm code.

## Error handling and validation

A top-level build compiles Articulus's own targets with `-Wall -Wextra` (`ARTICULUS_ENABLE_WARNINGS`, not passed on to
projects that include the headers). They must stay clean on GCC and Clang; CI sets `ARTICULUS_WARNINGS_AS_ERRORS=ON`.

The normal build favors speed. `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` adds
buffer, dimension, model/workspace pairing, enum, and finite-value checks to
public operations. Tests enable it so invalid-input behavior remains covered.

Use the taxonomy in [Errors and invalid input](../guides/errors.md):

* `std::invalid_argument` for malformed values, dimensions, or buffers;
* `std::out_of_range` for body/frame/name/index lookup failures;
* `std::logic_error` for invalid operation order or unavailable cached state;
* a documented dynamics failure for singular articulated inertia; and
* `std::runtime_error` for host-reported CUDA/optional backend failures.

Validation should happen at the public boundary, not inside the equation-level
inner loop. If a condition can be validated once at model or batch construction,
do that rather than checking it for every body and every environment.

When adding a pointer-based API, specify behavior for empty dimensions. The
project permits null pointers when the corresponding required length is zero;
non-empty inputs must be valid when validation is enabled.
