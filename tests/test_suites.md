# Test suite reference

This document describes the test cases implemented in the repository. Each
backend/group builds one executable, and CMake registers one CTest test per
source file (test family); see [`README.md`](README.md). The functions below are
the checks each family's `cases()` list registers, usually once per float/double
or SIMD-width variant. Shared assertion/fixture helpers are support code and are
not listed as test cases.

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
| Body/frame Jacobian time derivatives | Finite differences, $Ja+\dot Jv$ versus spatial acceleration, three conventions, random trees with mimic joints and a floating base | Full body/frame parity | Full body/frame parity | Full body/frame parity on the random chain, Go2 and the URDF assets (free-flyer base, mimic joints through the expanded model) |
| `total_mass`, `center_of_mass` (position, velocity, acceleration), COM Jacobian and its derivative | Brute force, finite differences, hand-checked chain, random trees with mimic joints and a floating base | Full batch parity | Full batch parity | Full parity on the random chain, Go2 and the URDF assets (merged fixed joints) |
| RNEA and ABA | External-force and edge-case coverage | Full batch parity | Full batch parity | Full scalar-chain and Go2 parity, including external forces on Go2 |

The matrix intentionally does not require identical random-number streams: each
backend may use a different generator and execution order. Random outputs are
instead checked for manifold validity, principal-angle conventions, and bounds.

## Scalar CPU

### Math and spatial algebra

Source: [`core/math_tests.cpp`](core/math_tests.cpp)

- `test_math_constants` checks type-dependent mathematical constants and
  numerical thresholds for `float` and `double`.
- `test_spatial_math` covers vector cross products, SO(3)/SE(3) exponential and
  logarithmic maps, pose inversion/action, and spatial force transforms.
- `test_symmetric_inertia_kernels` (`float` and `double`) checks the symmetry-exploiting
  articulated-inertia kernels used by ABA against the general, unsymmetrized formulas and
  that their results are exactly symmetric.
- `test_vectors_and_matrices` checks randomized vector/matrix algebra,
  skew/cross-product identities, orthogonality, determinants, and normalization
  behavior.
- `test_spatial_identities` verifies randomized spatial-transform composition,
  motion/force duality, cross-product duality, inertia momentum equivalence, and
  inertia symmetry.

### Lie groups and manifolds

Source: [`core/lie_tests.cpp`](core/lie_tests.cpp)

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
  $\mathrm{pose}(q)\,\exp_{\mathrm{SE(3)}}(v\,dt)$ (in long double) for steps from $10^{-6}$ to 6 rad and
  both quaternion signs; and the stored norm stays within a few eps.
- `test_integrate_matches_long_double` runs the public `integrate()` on a free,
  a planar, and a spherical joint (both quaternion representatives, steps up to 5
  rad) and compares every coefficient, including the quaternion signs, with the
  same algorithm in long double.
- `test_se3_float_log_edges` specifically checks numerical stability of the SE(3)
  logarithm for `float` at small and near-π rotations.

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
- `test_joint_manifold_properties` checks randomized joint motion subspaces and
  integrate/difference behavior across scalar, continuous, cylindrical,
  translation, SO(2), SE(2), SO(3), and SE(3) joints.
- `test_model_algorithms_and_edges` checks empty-model behavior, model and frame
  validation errors, fixed-body kinematics, split versus combined frame updates,
  finite-difference Jacobians in local/world-aligned forms, gravity gradients, mass-matrix
  symmetry/application, batch-state initialization, and zero-sized batches.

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
- `test_axis_specialization` covers the specialised kinematics path taken by rotations about
  an exact coordinate axis: `AxisKind` classification for every axis and sign (revolute,
  continuous, and after a cast to `float`); the specialised composition against the general
  one for every axis sign over a range of angles; and, end to end, a chain with exactly
  axis-aligned joints against the same chain with every axis tilted by a tiny amount (poses,
  dynamics, and Jacobians agree up to the size of the tilt).

### Jacobians

Source: [`core/jacobian_tests.cpp`](core/jacobian_tests.cpp)

- `test_frames_and_jacobians` verifies body, joint, and frame Jacobians in local
  and world-aligned representations, including the expected angular/linear ordering.
- `test_time_derivatives` checks the body and frame Jacobian time derivatives on 32 random
  trees (fixed and floating base, every joint family, with and without mimic joints)
  in `Local`, `LocalWorldAligned`, and `World`: against central finite differences of the
  Jacobian along $\mathrm{integrate}(q,tv)$, against the cached-state overload, and, for `Local`,
  $Ja+\dot Jv$ against the spatial acceleration of the acceleration recursion. It also checks
  the joint-rate cache of `compute_jacobians_time_derivative`: results through the cache equal
  the uncached ones, and after new velocities the cache is reported invalid and the next cached
  query uses the new velocities (not the stale rates) both before and after rebuilding the cache.

### Center of mass

Source: [`core/center_of_mass_tests.cpp`](core/center_of_mass_tests.cpp)

- `test_hand_checked_chain` checks total mass, COM, velocity, acceleration and the
  Jacobian of a two-link chain against values worked out by hand.
- `test_random_trees` runs the same random trees as the Jacobian tests through
  `check_model`: the COM against a brute-force sum over the body poses, velocity and
  acceleration against finite differences, $Jv=v_{\mathrm{com}}$, $Ja+\dot Jv=a_{\mathrm{com}}$, the COM
  Jacobian derivative against finite differences of the Jacobian, the cached
  joint-Jacobian path against the direct one, and the COM Jacobian derivative through the
  joint-rate cache.

### Inverse dynamics

Source: [`core/rnea_tests.cpp`](core/rnea_tests.cpp)

- `test_one_link_rnea` checks a one-link gravity torque analytically, external
  force contributions, and equivalence of null and zero external-force inputs.

### Mass matrix (CRBA)

Source: [`core/crba_tests.cpp`](core/crba_tests.cpp)

RNEA is affine in $a$, so a difference of two RNEA evaluations at fixed $(q,v)$ recovers one
column of $M(q)$ exactly (an identity, not an approximation); every CRBA test uses it as the oracle.

- `test_crba_matches_rnea_and_is_symmetric` builds a hinge, a spherical joint and a free
  joint under gravity, checks that $M$ is symmetric, and that every column equals the RNEA
  column at a different non-zero $v$ per column (so $M$ does not depend on velocity).
- `test_crba_empty_model` checks that an empty model with null buffers is accepted.
- `test_crba_branching_model` (`float` and `double`) checks a tree whose body numbering
  interleaves two branches, the layout the packed subtree scratch must handle, for symmetry and
  against RNEA.
- `test_crba_packed_chain` (`float` and `double`) checks a 20-body chain against RNEA.

### Analytical derivatives

Source: [`core/derivatives_tests.cpp`](core/derivatives_tests.cpp)

- `test_analytical_derivatives` checks `crba_derivatives`, `rnea_derivatives` and
  `aba_derivatives` on scalar chains and branching trees, including a fixed body in the middle of a
  chain. $M$ is built column by column from RNEA (the derivative of RNEA with respect to $a$) and
  must be inverted by $M^{-1}$; the derivatives are compared with central finite differences of
  `rnea` and `aba`, with external forces, and with Euler's theorem for the velocity-quadratic bias
  ($\left(\partial\tau/\partial v\right)v=2\left(\mathrm{RNEA}(q,v,a)-\mathrm{RNEA}(q,0,a)\right)$, exact). A reused `DerivativeWorkspace` is
  dirtied first, and the dense outputs must be rewritten even when the caller's buffers hold stale
  values.
- `test_aba_derivatives_float_wide_chain` exercises the masked tails of the AVX2/FMA fast path in
  `aba_derivatives` with `float` and `double` on chains wider than one row block.

### Directional derivatives (JVP)

Source: [`core/jvp_tests.cpp`](core/jvp_tests.cpp)

- `test_rnea_jvp` checks `rnea_jvp` against central finite differences and the analytical
  Jacobians, including the external-force direction (finite differences only).
- `test_crba_mvp` checks $M(q)x$ exactly against `crba` and against RNEA's affinity in the acceleration.
- `test_aba_jvp` checks `aba_jvp` against the analytical Jacobians, central finite differences of
  `aba`, and an exact identity, on models with and without mimic joints.
- `test_crba_jvp` checks $M(q)^{-1}x$ exactly against `crba_derivatives` and against `aba_jvp` with
  zero $dq$ and $dv$.

### Cotangents (VJP)

Source: [`core/vjp_tests.cpp`](core/vjp_tests.cpp)

- `test_rnea_vjp` checks `rnea_vjp` against the dense Jacobians contracted with $\bar\tau$ and the
  adjoint dot-product identity against `rnea_jvp`.
- `test_aba_vjp` checks `aba_vjp` the same way against `aba_derivatives` and `aba_jvp`, on the mimic
  and non-mimic cluster paths.
- `test_crba_vjp` checks `crba_mvp_vjp` and `crba_vjp` with the adjoint identity against central finite
  differences of `crba_mvp`/`crba_jvp`, and their primal outputs exactly.

### Mimic joints

Source: [`core/mimic_tests.cpp`](core/mimic_tests.cpp)

A constrained model (mimic joints, $q_m=\kappa q_s+\beta$) is compared with the same model built
with independent joints (same body order and names) at the expanded state
$(Gy+\beta,Gv,Ga)$, where $G$ maps the public coordinates to the tree coordinates. Two hand-built models are used,
plus randomly generated trees.

- `test_dimensions_and_resolution` checks that mimic joints add no public coordinates, that a
  mimic of a mimic resolves to the underlying leader with the composed multiplier and offset,
  the `mimic_positions`, `mimic_velocities` and `mimic_accelerations` accessors including
  chains, and rejection of the universe as a mimic source and of a non-scalar mimic joint.
- `test_kinematics_match_unconstrained` compares body poses, velocities and accelerations with the
  independent model.
- `test_rnea_is_projected_full_rnea` checks $\mathrm{RNEA}=G^T\mathrm{RNEA}_{\mathrm{full}}$, with and without external
  forces.
- `test_jacobians_are_reduced` checks that body Jacobians equal $J_{\mathrm{full}}G$ in the `Local`,
  `LocalWorldAligned` and `World` conventions, and that assembly from the cached joint Jacobians
  equals direct assembly.
- `test_aba_and_minv_match_reduced_dynamics` checks ABA against the reduced dynamics
  $M_r^{-1}(\tau-h_r)$ with $M_r=G^TMG$, that ABA inverts RNEA, and that `crba_derivatives`
  inverts $G^TMG$.
- `test_complex_clusters` runs `check_against_full` (RNEA, ABA, $M^{-1}$) and
  `check_crba_and_derivatives` (CRBA against $G^TMG$, and every analytical derivative against
  central finite differences on the manifold, with $\partial a/\partial\tau=M^{-1}$) on a tree with a
  six-DoF joint between a leader and its follower, overlapping clusters, followers in sibling
  branches, and a leader that is not an ancestor of its follower.
- `test_random_trees` runs the same checks on 24 random nine-body trees (12 fixed-base and 12
  floating-base) with revolute, prismatic, continuous, SO(3), SE(3) and SE(2) joints and mimic
  followers of any earlier scalar body (chains included); at least 20 must contain mimic joints.
- `test_cast_keeps_mimics` checks that a cast to another scalar type keeps the mimic table and
  the public dimensions.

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
- `test_inverse_failure_policy` checks that `crba_derivatives` and `aba_derivatives` report a
  non-positive joint-space inertia like ABA does: the call throws and every output is NaN, never
  stale or partly written.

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
- `test_center_of_mass_and_derivative_errors` checks null inputs and outputs of every
  center-of-mass and Jacobian-derivative overload, states that were not computed (no poses,
  no velocities, and poses only), out-of-range body and frame indices, unknown reference
  frames, and a workspace from another model, and that valid calls still work afterwards. It also
  covers `compute_jacobians_time_derivative` (no velocities, poses only, null `q`/`v`, foreign
  workspace, both caches built, both dropped by new velocities).

### Allocation

Source: [`core/allocation_tests.cpp`](core/allocation_tests.cpp)

- `check_scalar_calls_do_not_allocate` replaces the global allocation functions
  and counts every heap allocation across the scalar algorithms, starting with
  the first call after the workspace is constructed (no warm-up), in `float` and
  `double` on a model mixing bounded revolute, SO(2), SE(2), SO(3), and SE(3)
  joints with frames. It covers poses, velocities and accelerations in both
  reference frames, RNEA and ABA with and without external forces, Jacobians from
  `q` and from cached poses, the center of mass with its Jacobian, the Jacobian time
  derivatives (from `(q, v)` and through the joint-rate cache, including
  `compute_jacobians_time_derivative` itself), and every configuration operation. A self-check
  fails the test if the counter cannot see a known allocation.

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
- `test_random_configuration_matches_scalar_sequence` checks that the batched sampler, which draws
  robot by robot and joint by joint, reproduces the scalar sampler's configurations exactly for a
  given seed, including in a trailing partial pack, and that the validity check agrees with the
  scalar one.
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
- `check_batch_matches_tilted` (native width and width 1, `float` and `double`) compares a chain of
  exactly axis-aligned joints (the specialised packed path, dispatched on `AxisKind`) with the same
  chain with every axis tilted by a tiny amount (the general path): batched poses, RNEA, ABA and the
  body Jacobian must agree up to the size of the tilt. All lanes share one model, so this checks
  the numerical result, not the absence of divergence.

### Jacobians

Source: [`simd/jacobian_tests.cpp`](simd/jacobian_tests.cpp)

- `test_jacobian_parity` compares SIMD body and frame Jacobians in local/world-aligned
  references with scalar results for ordinary and free-floating models,
  including non-multiple-of-width batches and multi-DoF joints.
- `test_batch_view` checks Jacobian execution through non-owning and owning
  SIMD batch facades, including the owning batch's download path.
- `test_time_derivative_parity` compares the SIMD body and frame Jacobian time
  derivatives, in all three conventions, with the scalar ones robot by robot, on random
  trees (fixed and floating base, with and without mimic joints), pack widths 1, 4 and
  native, `float` and `double`, batches that are not a multiple of the width, and both the
  `(q, v)`, the cached-state and the joint-rate-cache overloads (`compute_jacobians_time_derivative`),
  and that new velocities invalidate the cache.

### Center of mass

Source: [`simd/center_of_mass_tests.cpp`](simd/center_of_mass_tests.cpp)

- `check_parity` compares the SIMD COM position, velocity and acceleration (all three
  overloads), the COM Jacobian and its derivative with the scalar results robot by robot,
  on the same random trees, widths and precisions, and the COM Jacobian derivative through the
  joint-rate cache.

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

### Mass matrix (CRBA)

Source: [`simd/crba_tests.cpp`](simd/crba_tests.cpp)

- `test_crba_batch_matches_scalar` compares the SIMD mass matrix with the scalar one (which is
  validated against RNEA) on a revolute, spherical and free-joint model over a batch of width + 1
  (a partial trailing pack) and two worker threads, in `float` and `double`.

### Analytical derivatives

Source: [`simd/derivatives_tests.cpp`](simd/derivatives_tests.cpp)

- `test_derivatives_match_scalar` compares SIMD `crba_derivatives`, `rnea_derivatives` and
  `aba_derivatives` ($\partial\tau/\partial q$, $\partial\tau/\partial v$, $M^{-1}$,
  $\partial a/\partial q$, $\partial a/\partial v$, $\partial a/\partial\tau$ and the primal
  acceleration) with the scalar results on a tree with a revolute, a spherical and a floating-base
  joint, a sibling branch (so $M^{-1}$ has fill-in) and a fixed body in the middle of a chain,
  over a batch of width + 1 with two worker threads, in `float` and `double`.

### Mimic joints

Source: [`simd/mimic_tests.cpp`](simd/mimic_tests.cpp)

- `test_matches_scalar` builds a tree with a six-DoF joint between a leader and its follower, two
  overlapping clusters, followers in sibling branches and a leader that is not an ancestor of its
  follower, and compares SIMD poses, velocities, the `World` body Jacobian, RNEA, ABA, CRBA,
  `crba_derivatives`, `rnea_derivatives` and `aba_derivatives` (with external forces) with the
  scalar results on a batch of width + 1. It runs at native width in `float` and `double`, with two
  worker threads, at width 1, and with a free-floating base (`float` with one thread, `double` with
  two).

### Batch facade, views, and batch sizes

Source: [`simd/batch_tests.cpp`](simd/batch_tests.cpp)

- `test_batch_facade` verifies the owning SIMD batch object, state upload/download,
  algorithm dispatch, output storage, and workspace reuse.
- `test_batch_view` verifies non-owning batch views, in-place operation, external
  storage, and consistency with the owning batch interface.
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
- `test_center_of_mass_and_derivative_errors` checks null inputs and per-level null outputs,
  states that were not computed, out-of-range targets, unknown reference frames and a
  workspace from another model for the SIMD center-of-mass and Jacobian-derivative calls, and
  `compute_jacobians_time_derivative` (no velocities, poses only, null inputs, foreign workspace,
  invalidation by new velocities).

### Allocation

Source: [`simd/allocation_tests.cpp`](simd/allocation_tests.cpp)

- `check_calls_do_not_allocate` (which also covers the center of mass and the Jacobian
  time derivatives) counts every heap allocation, on every thread,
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

### Lie groups

Source: [`cuda/lie_tests.cu`](cuda/lie_tests.cu)

- `test_cuda_se3_exp`, `test_cuda_so3_exp` and `test_cuda_se2_exp` (`float` and `double`) compare the
  device exponential maps and their derivatives with the CPU implementation.
- `test_cuda_se3_gram_schmidt`, `test_cuda_so3_gram_schmidt` and `test_cuda_se2_gram_schmidt` do the
  same for the Gram-Schmidt (6D-rotation) decoders.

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
- `check_batch_matches_tilted` compares CUDA FK, RNEA, ABA and the body Jacobian for a chain of
  exactly axis-aligned joints (the specialised path) with the same chain tilted by a tiny amount
  (the general path), in `float` and `double`.

### Center of mass and Jacobian time derivatives

Sources: [`cuda/center_of_mass_tests.cu`](cuda/center_of_mass_tests.cu),
[`cuda/jacobian_tests.cu`](cuda/jacobian_tests.cu)

- `run_cuda_center_of_mass_tests` compares the CUDA COM position, velocity and acceleration
  (computed in sequence to exercise the cached state), the COM Jacobian and its derivative
  with the scalar routines robot by robot on random trees, fixed and floating base, with and
  without mimic joints, in `float` and `double`; the COM Jacobian derivative is also computed
  through the joint-rate cache.
- `run_cuda_jacobian_tests` does the same for the body and frame Jacobian time derivatives in
  all three reference conventions, both from `(q, v)` and through the joint-rate cache
  (`compute_jacobians_time_derivative`), and that a new state invalidates the cache so the next
  query uses it (before and after rebuilding).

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

### Mass matrix (CRBA)

Source: [`cuda/crba_tests.cu`](cuda/crba_tests.cu)

- `test_cuda_crba_matches_scalar` compares the device mass matrix and the `Batch` download layout
  with the scalar CRBA on 37 robots (a partial trailing block), in `float` and `double`.

### Analytical derivatives

Source: [`cuda/derivatives_tests.cu`](cuda/derivatives_tests.cu)

- `test_cuda_derivatives_match_scalar` compares `rnea_derivatives`, `crba_derivatives` and
  `aba_derivatives` (and the acceleration returned by the latter) with the scalar results on the
  same revolute, spherical, floating-base and branching model as the SIMD test, on 37 robots.

### Mimic joints

Source: [`cuda/mimic_tests.cu`](cuda/mimic_tests.cu)

- `test_cuda_mimic_matches_scalar` (`float` and `double`, fixed and floating base) builds the same
  tree as the SIMD mimic test and compares CUDA poses, the `World` body Jacobian, RNEA, ABA, CRBA,
  `crba_derivatives`, `rnea_derivatives` and `aba_derivatives` (with external forces) with the
  scalar results on 37 robots. The kernels test for mimic joints at run time.

### Batch-size boundaries

Source: [`cuda/batch_tests.cu`](cuda/batch_tests.cu)

- `test_cuda_batch_size_boundaries` checks zero, short, launch-boundary, and
  one-element-tail batches for kinematics, Jacobians, RNEA, ABA, and all CUDA
  configuration entry points, with float/double scalar-reference comparisons.

### Error and input validation

Source: [`cuda/error_tests.cu`](cuda/error_tests.cu)

- `run_cuda_error_tests` checks synchronous validation of CUDA buffers,
  dimensions, model/batch ownership, launch configuration, non-finite
  parameters, invalid reference-frame values and indices, split-operation
  prerequisites, malformed state transfers, and downloads before computation. Its
  `run_center_of_mass_error_tests` covers the center-of-mass and Jacobian-derivative calls:
  invalid `level`, reference frame and indices, a batch from another device model, every
  download before computation and with a wrong-size buffer, that only the requested level is
  available, and result invalidation by new poses and by a new state. The joint-rate cache is
  covered too: absent before `compute_jacobians_time_derivative`, dropped by new poses and by a
  new state, and rejected for a batch of another device model.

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
- `test_mimic_joints` loads a gripper whose mimic joint is declared before its source (the loader
  must still add the source first) with `constrain_mimic_joints`: no public coordinate for the
  mimic, the mimic table (body, source, multiplier, offset, source index below the mimic), and the
  RNEA torque equal to `tau_a - 1.5 tau_b` of the independent model at the expanded state.

### URDF model and metadata

Source: [`urdf/model_tests.cpp`](urdf/model_tests.cpp)

- `test_urdf_model_and_metadata` checks URDF topology and FK, explicit and
  synthesized free-floating bases, static joint-family selection, joint limits
  and dynamics metadata, expanded DoF limits, model casting, fixed-joint merging,
  retained link frames, visual/collision/inertial frames, and merge opt-out.

- `test_fixed_component_anchor_reordering` checks that the merged body of a fixed-joint component is
  the link its incoming non-fixed joint names as child, whatever order the links are declared in:
  `decoration` is declared before `real_link` but hangs 0.3 m off it on a fixed joint. The body must
  be `real_link`, the merged inertia (mass 1.5, centre of mass 0.1 m along x) must be expressed in its
  frame, and rotating the hinge must swing the decoration frame around `real_link`'s origin (body and
  frame poses are checked at zero and at a rotated configuration).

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
  counts (`test_sizes`), every null storage pointer of a `BatchView` (`test_null_storage`), and a
  workspace or state built for a different model or batch size
  (`test_mismatched_workspace_and_state`).
- CUDA (`articulus_cuda_structural_tests`, links the production backend) checks a
  negative batch size and a negative or over-limit block size, and that valid
  fixed and automatic launch configurations still work.

## URDF asset smoke tests

Source: [`assets/asset_tests.cpp`](assets/asset_tests.cpp)

- `test_asset` is executed for `a1`, `g1`, `go2`, `panda`, and `talos`. It checks
  that each URDF loads, neutral configurations are valid, FK/RNEA/ABA produce
  finite results, fixed-joint merging preserves DoF dimensions, and the
  free-floating loading option produces valid finite dynamics results. Each
  robot is also cast to `float`; float ABA must succeed and agree with the double
  result, which guards the scale-aware ABA tolerance on real link inertias.
- `test_mimic_asset` loads each asset with `constrain_mimic_joints` (Panda and Talos have mimic
  joints; the test fails if fewer than two assets do) and compares it with the independent-joint model
  at the expanded state: RNEA against $G^T\mathrm{RNEA}_{\mathrm{full}}$, ABA recovering the acceleration given to RNEA, CRBA against
  $G^TM_{\mathrm{full}}G$, and `crba_derivatives` against the inverse of $G^TMG$.
- `test_go2_fk_and_rnea` compares merged and unmerged Go2 models over standing and
  randomized joint configurations, checking retained link poses, joint metadata,
  RNEA consistency, and fixed-link frame access.

## Pinocchio comparison backend

These tests are only built when Pinocchio is enabled. They compare numerical
results and conventions; they are not required by the ordinary library tests.

### Lie groups

Source: [`pinocchio/lie_tests.cpp`](pinocchio/lie_tests.cpp)

- `test_se3_log_against_pinocchio` compares SE(3) logarithms over small, random,
  and near-π rotations against Pinocchio's Lie-group logarithm.
- `test_se3_exp_jacobian_against_pinocchio`, `test_se3_log_jacobian_against_pinocchio` and
  `test_se3_adjoint_against_pinocchio` compare the SE(3) exponential and logarithm Jacobians and
  the adjoint with Pinocchio.
- `test_se3_compose_inverse_act_log_derivatives`, `test_so3_derivatives` and `test_se2_derivatives`
  check the composition, inverse, action and logarithm derivatives, and
  `test_se3_gram_schmidt_derivatives`, `test_so3_gram_schmidt_derivatives` and
  `test_se2_gram_schmidt_derivatives` the Gram-Schmidt decoders' derivatives.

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
  `WORLD`); the same file compares the body and frame Jacobian time derivatives with
  `getJointJacobianTimeVariation` / `getFrameJacobianTimeVariation` on the random chain and Go2.

### Center of mass

Source: [`pinocchio/center_of_mass_tests.cpp`](pinocchio/center_of_mass_tests.cpp)
(helpers in `support/pinocchio_center_of_mass.hpp`)

- `test_random_scalar_chain` and `test_go2` compare `total_mass`, the COM position, velocity
  and classical acceleration, the COM Jacobian, and its time derivative (Pinocchio's
  centroidal-map derivative, linear rows, divided by the mass) with Pinocchio. Go2 is loaded
  with merged fixed joints, because Pinocchio lumps mass welded to the universe into the
  universe and ignores it.

### Configuration

Source: [`pinocchio/configuration_tests.cpp`](pinocchio/configuration_tests.cpp)

- `test_random_scalar_chain_configuration` compares integrate, difference,
  interpolate, and distance with Pinocchio over ordinary and branch-cut states.
- `test_manifold_joints_against_pinocchio` compares mixed SO(3)/SE(3) joint
  dimensions, configuration algorithms, body kinematics, local/world-aligned
  velocities and accelerations, Jacobians, RNEA, and ABA with Pinocchio.

### Random scalar-chain dynamics

Source: [`pinocchio/dynamics_tests.cpp`](pinocchio/dynamics_tests.cpp)

- `test_random_scalar_chain_dynamics` compares RNEA and ABA with Pinocchio on
  the same randomized scalar chain.

### URDF assets

Source: [`pinocchio/asset_tests.cpp`](pinocchio/asset_tests.cpp)

- `test_asset` is executed for `a1`, `g1`, `go2`, `panda`, and `talos`; it maps
  joint names between the two models and compares dimensions, valid generated
  configurations, FK, RNEA, and ABA with fixed joints retained.
- `test_free_floating_asset` runs the same asset set with a synthesized
  free-floating base and compares the base/joint layout, FK, RNEA, and ABA,
  including Articulus' angular-then-linear tangent ordering versus Pinocchio's
  free-flyer ordering.
- `test_asset_center_of_mass` and `test_asset_jacobian_derivatives` (built on
  `for_each_expanded_state`) compare the COM quantities and the Jacobian time derivatives with
  Pinocchio for the same assets, with merged fixed joints, fixed and free-floating. Mimic joints
  are constrained in Articulus; Pinocchio keeps them independent, so its state is the expanded
  one and its matrices are folded onto the sources ($J_{\mathrm{red}}=J_{\mathrm{full}}G$). Each case also
  checks that the asset loads mimic joints exactly when the asset table says it has them (Panda
  and Talos).
- `test_asset_mimic_dynamics` compares FK, body velocities and accelerations, RNEA, and CRBA with
  Pinocchio's own DOF-folding mimic model (`buildMimicModel`) on Panda; Talos is excluded because
  Pinocchio cannot build a mimic model for its joint order, and ABA because Pinocchio's ABA does
  not support mimic joints. `test_synthetic_mimic_topology` runs the same comparison on a
  hand-built branching model with a subtree below a mimic joint.

## Guided examples

Sources: [`../examples/cpp/`](../examples/cpp), [`../examples/python/`](../examples/python) (see
[`../docs/examples.md`](../docs/examples.md)); Python driver:
[`../python/tests/test_examples.py`](../python/tests/test_examples.py).

Each example exits non-zero when one of its own checks fails; CTest runs the C++ executables
(`articulus_example_<name>`) and pytest runs the Python scripts.

- `01_basics` checks $\mathrm{RNEA}(a)=Ma+\mathrm{RNEA}(0)$ (CRBA against RNEA),
  $\mathrm{ABA}(\mathrm{RNEA}(a))=a$, $MM^{-1}=I$, $Jv$ and $\dot Jv$ against finite
  differences of the frame pose and Jacobian, $J_{\mathrm{com}}v$ against the center-of-mass velocity
  and $\partial\tau/\partial v$ against finite differences on a floating-base robot.
- `02_fixed_base_simulation` checks the energy balance of a damped swinging arm (kinetic + potential +
  dissipated, relative to the initial energy) and finite state.
- `03_floating_base_simulation` (`gantry` and `ground`) checks finiteness, that the body stays upright, that the
  external-wrench support holds the base near its hover point, and that the penalty contacts carry the robot's
  weight on average without the body collapsing.
- `04_inverse_kinematics` (pose and `--position-only`) checks that every random reachable target converges to
  1e-9 in fewer than 30 iterations on average.
- `05_inverse_dynamics_control` checks the RMS tracking error with an unmodelled payload, that plain PD is at least
  5x worse, and that the commanded torques stay within the effort limits.
- `06_gravity_compensation` checks that $\tau=g(q)$ holds the arm with no drift ($10^{-9}$), that damping stops a
  pushed arm, and that PD on top of $g(q)$ reaches the target.
- `07_floating_base_control` checks the RMS tracking error of the base position and orientation and of the legs
  (including a push unknown to the controller) and the final error over all coordinates.
- `08_simd_batch` checks RNEA, CRBA and a frame Jacobian of sample robots of an N-robot batch against the scalar
  algorithms, and that ABA inverts RNEA for every robot.
- `09_cuda_batch` does the same on the GPU (and skips when there is no CUDA device).
- `10_visualize_robot` checks that the animated configuration stays valid and finite while the joint limits are
  applied.
- `11_multi_robot_viewer` checks two different model instances and their independent configuration validity;
  with `--viewer` it additionally exercises the multi-model/object scene API.
- `test_example_passes_its_own_checks` (pytest) runs the Python invocations (the CUDA one is skipped without a device); `test_viewer_runs_in_real_time_without_a_browser`
  checks the pacing of `--viewer` without a tab, and `test_viewer_serves_its_page_and_converts_poses` the
  `articulus.viz.Viewer` binding (page served, `update` / `update_poses` size validation); `test_viewer_supports_multiple_models_and_scene_objects`
  covers multiple copied model instances, independent primitives, and whole-model/object pose updates; `test_viewer_uses_cache_headers_for_meshes`
  checks that mesh responses are reusable by the browser;
  `test_viewer_waits_until_a_tab_reports_its_meshes_loaded` drives the load handshake with a raw WebSocket tab
  and a GET of `/ready` (`wait_until_loaded` is false with no tab and while loading, true after the report).
