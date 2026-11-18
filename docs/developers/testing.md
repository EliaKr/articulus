# Testing

## Testing the backends

The dependency-free tests cover scalar CPU and CPU SIMD:

```sh
ctest --test-dir build-bench --output-on-failure
```

With CUDA enabled, the same command adds `articulus_cuda_tests`. The CUDA test
is marked skippable when no usable device is available. The backend tests
compare batched results against scalar CPU results, including RNEA and ABA,
external forces, body/frame propagation, Jacobians, manifold configuration
operations, and non-multiple-of-width SIMD tails.

Optional URDF and Pinocchio comparison tests remain separate from the public
library and can be enabled with the private dependency prefix described in the
main README.

## Verification strategy

The tests are split so core correctness never depends on an external reference:

* `articulus_core_tests` provides direct smoke and API coverage, plus deterministic
  random states, group round-trips, finite-difference Jacobians, spatial duality,
  gravity gradients, mass-matrix identities, invalid model operations, and edge
  dimensions.
* `articulus_urdf_tests` covers valid models plus malformed XML and invalid graph
  and attribute cases.
* `articulus_asset_tests` loads the repository's A1, G1, Go2, Panda, and Talos
  URDF fixtures and checks neutral validity, merged/unmerged dimensions, FK,
  RNEA, and ABA.
* `articulus_pinocchio_tests` is optional and compares valid URDF models,
  manifold joints, randomized scalar chains, FK, RNEA, and local/world-aligned/world Jacobians
  against a private static reference build; its `asset` family repeats FK, RNEA, and ABA
  comparisons for all five repository robot fixtures using joint-name mappings.

Run the dependency-free checks with:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARTICULUS_BUILD_URDF=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

Add the optional parser/reference checks by enabling the corresponding CMake
options and pointing them at the private dependency prefix described in the
README.
