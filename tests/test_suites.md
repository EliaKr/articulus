# Test suite reference

This document describes the test cases implemented in the repository. The
CTest targets aggregate several translation units into one executable per
backend/group; the functions below are the individual cases invoked by those
executables. `run()` functions and shared assertion/fixture helpers are
dispatch or support code and are not listed as test cases.

Parameterized SIMD tests are run for the native SIMD width and, where useful,
for a scalar-width configuration. The CUDA tests use device execution and
compare results with scalar CPU references. Asset tests use the URDF files in
the project asset directory.

## Cross-backend parity matrix

The comparison tests use the scalar CPU implementation as the numerical
reference for SIMD and CUDA. Pinocchio comparisons use matching scalar models
and explicitly remap its linear-then-angular spatial/Jacobian layout to
Articulus' angular-then-linear layout.

| Algorithm family | Scalar CPU | SIMD vs scalar | CUDA vs scalar | Pinocchio vs scalar |
| --- | --- | --- | --- | --- |
| `zero`, `neutral`, `random_configuration`, `is_configuration_valid` | Full values, validity, bounds | Values where deterministic; validity/bounds for random values | Values where deterministic; validity/bounds for random values | Validity/geometry semantics; random samples are not expected to match |
| `integrate`, `interpolate`, `difference`, `distance` | Full mixed-manifold coverage | Full batch parity | Full batch parity | Full scalar-chain and Go2 parity |
| Body/frame FK and frame updates | Bodies, frames, split and combined paths | Full body/frame parity | Full body/frame parity | Body and representative frame parity |
| Body/frame velocities and accelerations | Local/world-aligned/world and split/combined paths | Full body/frame parity | Full body/frame parity | Full body/frame parity on the randomized chain |
| Body/frame Jacobians | Local/world-aligned/world, angular-then-linear layout | Full body/frame parity | Full body/frame parity | Full body/frame parity on the randomized chain |
| RNEA and ABA | External-force and edge-case coverage | Full batch parity | Full batch parity | Full scalar-chain and Go2 parity, including external forces on Go2 |

The matrix intentionally does not require identical random-number streams: each
backend may use a different generator and execution order. Random outputs are
instead checked for manifold validity, principal-angle conventions, and bounds.

## Scalar CPU

### Spatial math

Source: [`core/spatial_tests.cpp`](core/spatial_tests.cpp)

- `test_math_constants` checks type-dependent mathematical constants and
  numerical thresholds for `float` and `double`.
- `test_spatial_math` covers vector cross products, SO(3)/SE(3) exponential and
  logarithmic maps, pose inversion/action, and spatial force transforms.

### Model, joints, and state layout

Source: [`core/model_tests.cpp`](core/model_tests.cpp)

- `test_batch_state_layout` verifies coordinate-major batch storage, dimensions,
  accessors, and rejection of invalid batch sizes.
- `test_static_joint_collection` checks the statically supported joint families,
  their dimensions, poses, motion subspaces, and continuous-angle wrapping.
- `test_float_and_batch_types` checks model casting between scalar types and
  basic `float` model, workspace, and batch-state operation.
- `test_joint_models_and_variable_dimensions` exercises SO(3) and SE(3) joint
  configuration/tangent layouts, manifold integration and difference, model
  offsets, neutral values, and finite dynamics outputs.
- `test_free_floating_base_construction` verifies free-floating base topology,
  quaternion/translation layout, forward kinematics, and RNEA/ABA consistency.

### Kinematics and frames

Source: [`core/kinematics_tests.cpp`](core/kinematics_tests.cpp)

- `test_frames_and_kinematics` checks arbitrary frame registration and lookup,
  body-only forward kinematics, frame updates, combined body/frame kinematics,
  the split and combined body/frame velocity and acceleration paths in local
  and world-aligned representations, frame-independent state dimensions, and
  model casting.
- `test_world_reference_frame` checks `ReferenceFrame::World` (world axes,
  world origin) against `LocalWorldAligned` plus the lever-arm term for body and
  frame velocities and accelerations, and that world Jacobians contract with
  the tangent velocity to the world-origin velocity.

### Jacobians

Source: [`core/jacobian_tests.cpp`](core/jacobian_tests.cpp)

- `test_frames_and_jacobians` verifies body, joint, and frame Jacobians in local
  and world-aligned representations, including the expected angular/linear ordering.

### Inverse dynamics

Source: [`core/rnea_tests.cpp`](core/rnea_tests.cpp)

- `test_one_link_rnea` checks a one-link gravity torque analytically, external
  force contributions, and equivalence of null and zero external-force inputs.

### Forward dynamics

Source: [`core/aba_tests.cpp`](core/aba_tests.cpp)

- `test_velocities_accelerations_and_aba` checks body/frame velocities and
  accelerations, local/world-aligned propagation, RNEA, ABA, Jacobian-related workspace
  use, and external-force handling on a mixed joint chain.
- `test_aba_positive_definite_edge_cases` checks small but valid inertias and
  rejection of negative, indefinite, and numerically near-singular joint-space
  inertia blocks. An isolated tiny-mass body is accepted because the tolerance
  is relative to its own subtree, not to a fixed unit.
- `test_aba_light_links` (`float` and `double`) checks that revolute joints with
  joint-space inertia down to 1e-7 are accepted and give `tau / I`; the old
  absolute floor rejected everything below about 1.5e-5 in float.
- `test_aba_singular_collinear_joints` (`float` and `double`, several scales)
  checks that a massless body followed by a collinear joint is rejected at every
  inertia magnitude.
- `test_aba_failure_poisons_output` (`float` and `double`) checks that when ABA
  throws, the whole output vector is NaN rather than stale, including when the
  failing joint is found deep in the tree.
- `test_aba_tolerance_is_local_to_subtree` checks that a heavy trunk does not
  raise the tolerance of a light child branch.

### Configuration algorithms

Source: [`core/configuration_tests.cpp`](core/configuration_tests.cpp)

- `test_configuration_algorithms` exercises zero, neutral, random,
  integrate, interpolate, difference, distance, validity checks, joint limits,
  one-sided limits, principal-angle manifolds, invalid quaternions, and empty
  models.

### Error and input validation

Source: [`core/error_tests.cpp`](core/error_tests.cpp)

- `test_null_and_nonfinite_inputs` checks rejection of null buffers for
  non-empty scalar operations and non-finite integration, interpolation,
  random-sampling, and validity parameters, plus invalid reference-frame
  values.
- `test_workspace_state_and_indices` checks model/workspace ownership,
  workspace lifecycle prerequisites, invalid indices, malformed batch state and
  workspace dimensions, and the scalar ABA domain-error contract for singular
  inertia.
- `test_predicates_and_model_metadata` checks the distinction between a
  validity predicate returning `false` for bad values and exceptions for bad
  arguments, plus validation of frame names, gravity, and joint limits.

### Allocation

Source: [`core/allocation_tests.cpp`](core/allocation_tests.cpp)

- `check_scalar_calls_do_not_allocate` replaces the global allocation functions
  and counts every heap allocation across the scalar algorithms, starting with
  the first call after the workspace is constructed (no warm-up), in `float` and
  `double` on a model mixing bounded revolute, SO(2), SE(2), SO(3), and SE(3)
  joints with frames. It covers poses, velocities and accelerations in both
  reference frames, RNEA and ABA with and without external forces, Jacobians from
  `q` and from cached poses, and every configuration operation. A self-check
  fails the test if the counter cannot see a known allocation.

### Randomized and property-style CPU tests

#### Manifolds and spatial identities

Source: [`core/property/manifold_tests.cpp`](core/property/manifold_tests.cpp)

- `test_vectors_and_matrices` checks randomized vector/matrix algebra,
  skew/cross-product identities, orthogonality, determinants, and normalization
  behavior.
- `test_so2_so3_and_quaternion_edges` covers small angles, branch cuts, and
  near-π rotations for SO(2), SO(3), and quaternions, including exp/log,
  inverse, sign equivalence, matrix round trips, and Jacobian inverses.
- `test_se2_and_se3_manifolds` checks SE(2)/SE(3) exp/log reconstruction,
  inverses, near-π behavior, random composition, and adjoint identities.
- `test_small_angle_accuracy` (`float` and `double`) sweeps rotation angles from
  1e-5 to 3 rad, including the range where `1 - cos(theta)` used to cancel, and
  requires `SE3::exp`, `SE3::log`, `SO3::left_jacobian_inverse` and `SE2::exp`/`log`
  to stay within 8 eps of a long-double reference (the fixed code is within ~3).
  The older float edge test below used an absolute tolerance of 2e-5, about 170
  eps, which hid a ~200 eps error.
- `test_small_rotation_difference_accuracy` (`float` and `double`) checks the same
  through the public `difference()` API for a free joint and a planar joint whose
  relative rotation sweeps 1e-4 to 0.3 rad (inputs from
  `support/small_rotation_case.hpp`, shared with the SIMD and CUDA suites).
- `test_quaternion_exp_accuracy` (`float` and `double`) checks `Quaternion::exp`
  against an independent long-double sin/cos evaluation for angles from 1e-6 to 3
  rad, including 3e-5 to 2.4e-4 and near the small-angle cutoff. The small-angle
  branch once normalized `(1, w/2)`, which is only correct to O(theta^2): up to
  ~1500 double eps.
- `test_se3_integrate_convention` (`float` and `double`) checks free-joint
  integration: no quaternion sign flip along a 2000-step, ~60 rad trajectory;
  `-identity` stays `-identity` after a small step; the rotation part equals
  `SO3Joint::integrate` coefficient for coefficient; the pose equals
  `pose(q) * SE3::exp(v dt)` (in long double) for steps from 1e-6 to 6 rad and
  both quaternion signs; and the stored norm stays within a few eps.
- `test_integrate_matches_long_double` runs the public `integrate()` on a free,
  a planar, and a spherical joint (both quaternion representatives, steps up to 5
  rad) and compares every coefficient, including the quaternion signs, with the
  same algorithm in long double.
- `test_se3_float_log_edges` specifically checks numerical stability of the SE(3)
  logarithm for `float` at small and near-π rotations.
- `test_spatial_identities` verifies randomized spatial-transform composition,
  motion/force duality, cross-product duality, inertia momentum equivalence, and
  inertia symmetry.
- `test_joint_manifold_properties` checks randomized joint motion subspaces and
  integrate/difference behavior across scalar, continuous, cylindrical,
  translation, SO(2), SE(2), SO(3), and SE(3) joints.

#### Model and algorithm properties

Source: [`core/property/algorithm_tests.cpp`](core/property/algorithm_tests.cpp)

- `test_model_algorithms_and_edges` checks empty-model behavior, model and frame
  validation errors, fixed-body kinematics, split versus combined frame updates,
  finite-difference Jacobians in local/world-aligned forms, gravity gradients, mass-matrix
  symmetry/application, batch-state initialization, and zero-sized batches.

## SIMD batch backend

### Packed arithmetic and math

Source: [`simd/pack_tests.cpp`](simd/pack_tests.cpp)

- `test_pack_arithmetic` verifies lane-wise load/store and packed arithmetic for
  supported scalar types and widths.
- `test_pack_any_not_greater` checks the lane test behind ABA's validity check:
  each lane in turn being smaller, equal, negative, or NaN (on either side) is
  reported, and all-greater is not, for native widths, width 1, and an odd width.
- `test_pack_transcendental_math` compares packed sine, cosine, combined sine/cosine,
  and `atan2` against scalar references over ordinary, large, and edge-case angles.

### Configuration algorithms

Source: [`simd/configuration_tests.cpp`](simd/configuration_tests.cpp)

- `test_configuration_batch` compares batched SIMD integration, interpolation,
  difference, distance, zero, neutral, random configuration, and validity
  operations with scalar references across mixed Euclidean and manifold joints,
  including tail batches and branch-cut rotations.
- `test_packed_quaternion_exp_accuracy` checks the packed quaternion exponential
  against an independent long-double evaluation from 1e-6 to 3 rad (its small-angle
  branch was off by up to ~300 double eps).
- `test_integrate_matches_reference` checks packed integration of a free, planar,
  and spherical joint against the long-double scalar reference, coefficient for
  coefficient (so a quaternion sign disagreement with the scalar path fails).
- `test_small_rotation_difference_accuracy` checks that the packed SE(3)/SE(2)
  logarithms are within 8 eps of a long-double reference (the code is within ~3)
  for relative rotations of 1e-4 to 0.3 rad, at native width and width 1, for
  `float` and `double`, on a batch that is not a multiple of the lane width.

### Kinematics

Source: [`simd/kinematics_tests.cpp`](simd/kinematics_tests.cpp)

- `test_fk_batch` compares SIMD body/frame forward kinematics with scalar
  references, including separate body/frame passes, combined execution, mixed
  joint types, branch-cut rotations, and batches that are not multiples of the
  SIMD width.
- `test_kinematics_batch` compares the standalone body and frame velocity and
  acceleration paths, their combined counterparts, and local/world-aligned
  representations against scalar references through both direct SIMD
  workspaces and the owning batch facade.
- `test_world_reference_frame` compares `ReferenceFrame::World` velocities,
  accelerations, and body/frame Jacobians with the scalar implementation lane
  by lane.

### Jacobians

Source: [`simd/jacobian_tests.cpp`](simd/jacobian_tests.cpp)

- `test_jacobian_parity` compares SIMD body and frame Jacobians in local/world-aligned
  references with scalar results for ordinary and free-floating models,
  including non-multiple-of-width batches and multi-DoF joints.
- `test_batch_view` checks Jacobian execution through non-owning and owning
  SIMD batch facades, including the owning batch's download path.

### Dynamics

Source: [`simd/rnea_tests.cpp`](simd/rnea_tests.cpp)

- `test_dynamics_batch` compares SIMD RNEA and ABA against independent scalar
  references for mixed one- and multi-DoF joints, prescribed forces, and
  external body forces.

### ABA and numerical edges

Source: [`simd/aba_tests.cpp`](simd/aba_tests.cpp)

- `test_free_floating_base_batch` checks SIMD FK, RNEA, and ABA for a batch of
  free-floating robots using the quaternion/translation base layout.
- `test_aba_positive_definite_edge_cases` checks that small valid inertias remain
  finite and that indefinite inertias are rejected consistently by the SIMD path.
- `test_aba_light_links` checks light links in float and double, including the
  padded tail lane of a batch that is not a multiple of the lane width.
- `test_aba_singular_collinear_joints` checks that a singular collinear-joint
  model does not throw and that every robot's whole output vector is NaN.
- `test_aba_failure_is_per_robot` (`float` and `double`, native width and width
  1) puts non-finite states in the first lane, the middle of a pack, and the
  padded tail lane of a batch. It checks that no call throws, every failed robot
  is entirely NaN, every healthy robot matches scalar ABA, and the result is
  identical for 1, 2, and 3 threads.

### Batch facade and views

Source: [`simd/batch_tests.cpp`](simd/batch_tests.cpp)

- `test_batch_facade` verifies the owning SIMD batch object, state upload/download,
  algorithm dispatch, output storage, and workspace reuse.
- `test_batch_view` verifies non-owning batch views, in-place operation, external
  storage, and consistency with the owning batch interface.

### Batch-size boundaries

Source: [`simd/batch_size_tests.cpp`](simd/batch_size_tests.cpp)

- `test_batch_size_boundaries` checks zero, short, exact-width, and tail batch
  sizes through the owning and non-owning SIMD batch interfaces, including
  kinematics, dynamics, configuration algorithms, and scalar-reference
  agreement.

### Error and input validation

Source: [`simd/error_tests.cpp`](simd/error_tests.cpp)

- `test_buffers_and_parameters` checks null SIMD buffers, non-finite scalar
  parameters, invalid reference-frame values, model/workspace ownership, and
  split frame-operation order.
- `test_batch_validation_and_download_lifecycle` checks negative thread counts,
  malformed/non-owning batch storage, and rejection of downloads before the
  corresponding computation.

### Allocation

Source: [`simd/allocation_tests.cpp`](simd/allocation_tests.cpp)

- `check_calls_do_not_allocate` counts every heap allocation, on every thread,
  across the SIMD algorithms from the first call after construction, in `float`
  and `double`. The matrix runs 1, 2, and 3 threads, an automatic thread count
  with enough packs to keep every worker busy, and more requested threads than
  packs (the pool is capped); the multi-threaded cases assert that more than one
  worker thread exists. The batch size is never a multiple of the pack width, so
  the trailing partial pack is covered. Calls cover kinematics with outputs and
  the `download_*` methods, velocities and accelerations in both reference
  frames, RNEA and ABA through `Batch`, the raw `Workspace` entry points, and
  `BatchView` (including external forces), Jacobians from `q` and from cached
  poses, and every configuration helper. The same counter self-check as the scalar
  test guards against a vacuous pass.

### Representative URDF assets

Source: [`simd/asset_tests.cpp`](simd/asset_tests.cpp)

- `test_asset` (instantiated for `float` and `double`) loads the Go2 and Panda
  assets, exercises Go2's free-floating standing pose and Panda's fixed-base
  7-DoF arm, and compares SIMD FK, frame propagation, velocities,
  accelerations, body/frame Jacobians, RNEA, and ABA with scalar references over
  a tail batch.

## CUDA backend

The CUDA algorithm and metadata cases below are instantiated for both
`float` and `double`; tolerances are adjusted by scalar type.

### Configuration algorithms

Source: [`cuda/configuration_tests.cu`](cuda/configuration_tests.cu)

- `test_cuda_configuration_algorithms` compares CUDA integration, interpolation,
  difference, distance, zero, neutral, random configuration, and validity
  operations with scalar references for mixed joint/manifold batches.
- `test_cuda_integrate_matches_reference` checks device integration of a free,
  planar, and spherical joint against the long-double reference, quaternion signs
  included, for a 70-robot batch.
- `test_cuda_small_rotation_difference_accuracy` runs the same accuracy check on
  the device for a 70-robot batch (more than one block), `float` and `double`.

### Replicated model metadata

Source: [`cuda/model_tests.cu`](cuda/model_tests.cu)

- `test_cuda_model_metadata` verifies that position/velocity/effort limits,
  damping/friction metadata, expanded coordinate limits, and unbounded values
  are correctly replicated to `float` and `double` device model views.

### Kinematics and derived quantities

Source: [`cuda/kinematics_tests.cu`](cuda/kinematics_tests.cu)

- `test_cuda_kinematics_and_rnea` compares CUDA and CPU body/frame poses,
  velocities, and accelerations on a mixed SO(3)/SE(3) model with external
  forces. It exercises the standalone body and frame propagation calls as well
  as the combined paths, in local, world-aligned, and world representations,
  and compares every body/frame pose and motion component, frame and body
  Jacobians (including `World`), RNEA, and ABA; it also checks automatic versus
  explicit launch configuration.

### RNEA

Source: [`cuda/rnea_tests.cu`](cuda/rnea_tests.cu)

- `test_cuda_rnea_external_forces` compares batched CUDA RNEA with scalar RNEA
  for `float` and `double` multi-link models with body-aligned external forces
  and nontrivial gravity.

### ABA

Source: [`cuda/aba_tests.cu`](cuda/aba_tests.cu)

- `test_cuda_one_dof_aba` compares the CUDA one-DoF ABA path with scalar ABA
  across multiple environments and external forces for both scalar types.
- `test_cuda_free_floating_base` compares CUDA free-floating FK, RNEA, and ABA
  with scalar references for `float` and `double`, including base layout and a
  revolute child.
- `test_cuda_two_dof_aba` exercises the CUDA multi-DoF factorization path with a
  cylindrical joint for both scalar types and compares accelerations with
  scalar ABA.
- `test_cuda_aba_positive_definite_edge_cases` checks finite results for small
  valid inertias and detects invalid/indefinite inertias in both device paths.
- `test_cuda_aba_scale_aware_tolerance` checks that light links (down to 1e-7)
  are accepted in float and double and that a singular collinear-joint model
  gives an entirely NaN acceleration vector (not only the failing joint) for
  every robot.
- `test_cuda_aba_failure_is_per_robot` (`float` and `double`) puts non-finite
  states in a 70-robot batch (more than one block, across warp boundaries) and
  checks that every failed robot is entirely NaN and every healthy robot matches
  scalar ABA.

### Batch-size boundaries

Source: [`cuda/batch_size_tests.cu`](cuda/batch_size_tests.cu)

- `test_cuda_batch_size_boundaries` checks zero, short, launch-boundary, and
  one-element-tail batches for kinematics, Jacobians, RNEA, ABA, and all CUDA
  configuration entry points, with float/double scalar-reference comparisons.

### Error and input validation

Source: [`cuda/error_tests.cu`](cuda/error_tests.cu)

- `run_cuda_error_tests` checks synchronous validation of CUDA buffers,
  dimensions, model/batch ownership, launch configuration, non-finite
  parameters, invalid reference-frame values and indices, split-operation
  prerequisites, malformed state transfers, and downloads before computation.

### Representative URDF assets

Source: [`cuda/asset_tests.cu`](cuda/asset_tests.cu)

- `test_asset` (instantiated for `float` and `double`) loads the Go2 and Panda
  assets, exercises Go2's free-floating standing pose and Panda's fixed-base
  7-DoF arm, and compares CUDA FK, frame propagation, velocities,
  accelerations, RNEA, ABA, and representative body/frame Jacobians with
  scalar references.

## URDF parser and model integration

### Parser validation

Source: [`urdf/parser_tests.cpp`](urdf/parser_tests.cpp)

- `test_invalid_urdf_inputs` verifies rejection of malformed XML, missing or
  duplicate links, invalid roots/cycles, unknown links, unsupported joints,
  invalid axes and limits, unsupported mimic joints, malformed vectors/inertials,
  and missing files.

  Content failures use `std::invalid_argument`; missing-file I/O uses
  `std::runtime_error`.

### URDF model and metadata

Source: [`urdf/model_tests.cpp`](urdf/model_tests.cpp)

- `test_urdf_model_and_metadata` checks URDF topology and FK, explicit and
  synthesized free-floating bases, static joint-family selection, joint limits
  and dynamics metadata, expanded DoF limits, model casting, fixed-joint merging,
  retained link frames, visual/collision/inertial frames, and merge opt-out.

### Go2 merged/unmerged behavior

Source: [`urdf/kinematics_tests.cpp`](urdf/kinematics_tests.cpp)

- `test_go2_fk_and_rnea` compares merged and unmerged Go2 models over standing and
  randomized joint configurations, checking retained link poses, joint metadata,
  RNEA consistency, and fixed-link frame access.

## Structural error tests

Sources: [`structural/core_tests.cpp`](structural/core_tests.cpp),
[`structural/simd_tests.cpp`](structural/simd_tests.cpp),
[`structural/cuda_tests.cu`](structural/cuda_tests.cu)

These targets do not define `ARTICULUS_ENABLE_RUNTIME_VALIDATION`, so they run
against the shipped default (per-call validation off) and prove that structural
checks are independent of it. Each prints the macro value it was built with.

- Core (`articulus_structural_tests`):
  - `test_unknown_names` checks that unknown body/frame names throw
    `out_of_range` and that body and frame namespaces are distinct.
  - `test_joint_info_index` checks negative and past-the-end indices.
  - `test_invalid_parent` covers a parent past the end, negative, and equal to the
    new body's own index, through every `add_body` overload, and a model with no
    root.
  - `test_duplicate_and_empty_names` covers duplicate/empty body and frame names,
    cross-collisions between bodies and frames, and frames on missing bodies.
  - `test_single_root` checks a second root and a floating base on a non-empty
    model.
  - `test_joint_limits_and_dynamics` checks inverted, NaN and infinite limits,
    limits on multi-DoF joints, and invalid velocity, effort, damping and
    friction.
  - `test_gravity` and `test_batch_state_size` check non-finite gravity and a
    negative batch size.
  - Every rejected mutation must leave the model unchanged and usable (RNEA still
    runs).
- SIMD (`articulus_simd_structural_tests`) checks negative batch sizes and thread
  counts, every null storage pointer of a `BatchView`, and a workspace or state
  built for a different model or batch size.
- CUDA (`articulus_cuda_structural_tests`, links the production backend) checks a
  negative batch size and a negative or over-limit block size, and that valid
  fixed and automatic launch configurations still work.

## URDF asset smoke tests

Source: [`assets/algorithm_tests.cpp`](assets/algorithm_tests.cpp)

- `test_asset` is executed for `a1`, `g1`, `go2`, `panda`, and `talos`. It checks
  that each URDF loads, neutral configurations are valid, FK/RNEA/ABA produce
  finite results, fixed-joint merging preserves DoF dimensions, and the
  free-floating loading option produces valid finite dynamics results. Each
  robot is also cast to `float`; float ABA must succeed and agree with the double
  result, which guards the scale-aware ABA tolerance on real link inertias.

## Pinocchio comparison backend

These tests are only built when Pinocchio is enabled. They compare numerical
results and conventions; they are not required by the ordinary library tests.

### Manifolds

Source: [`pinocchio/manifold_tests.cpp`](pinocchio/manifold_tests.cpp)

- `test_manifold_joints_against_pinocchio` compares mixed SO(3)/SE(3) joint
  dimensions, configuration algorithms, body kinematics, local/world-aligned
  velocities and accelerations, Jacobians, RNEA, and ABA with Pinocchio.
- `test_se3_log_against_pinocchio` compares SE(3) logarithms over small, random,
  and near-π rotations against Pinocchio's Lie-group logarithm.

### Go2 and random-chain kinematics, Go2 dynamics

Source: [`pinocchio/kinematics_tests.cpp`](pinocchio/kinematics_tests.cpp)

- `test_go2_against_pinocchio` compares Go2 FK, frame placements, RNEA with
  external forces, ABA, and integrate/interpolate/difference/distance over
  standing and randomized states.
- `test_random_scalar_chain_kinematics` builds a matching randomized scalar
  chain (shared fixture `support/pinocchio_random_chain.hpp`) and compares FK,
  body/frame velocities and accelerations, and body/frame Jacobians (target-only
  and full-tree cache) in all three reference frames: `Local`,
  `LocalWorldAligned` (Pinocchio `LOCAL_WORLD_ALIGNED`), and `World` (Pinocchio
  `WORLD`).

### Random scalar-chain configuration

Source: [`pinocchio/configuration_tests.cpp`](pinocchio/configuration_tests.cpp)

- `test_random_scalar_chain_configuration` compares integrate, difference,
  interpolate, and distance with Pinocchio over ordinary and branch-cut states.

### Random scalar-chain dynamics

Source: [`pinocchio/dynamics_tests.cpp`](pinocchio/dynamics_tests.cpp)

- `test_random_scalar_chain_dynamics` compares RNEA and ABA with Pinocchio on
  the same randomized scalar chain.

## Pinocchio comparisons on URDF assets

Source: [`assets/pinocchio_algorithm_tests.cpp`](assets/pinocchio_algorithm_tests.cpp)

- `test_asset` is executed for `a1`, `g1`, `go2`, `panda`, and `talos`; it maps
  joint names between the two models and compares dimensions, valid generated
  configurations, FK, RNEA, and ABA with fixed joints retained.
- `test_free_floating_asset` runs the same asset set with a synthesized
  free-floating base and compares the base/joint layout, FK, RNEA, and ABA,
  including Articulus' angular-then-linear tangent ordering versus Pinocchio's
  free-flyer ordering.
