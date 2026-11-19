# Errors and invalid input

Articulus checks its inputs in two tiers. The exception type identifies whether
the problem is in the caller's data, the requested index, the operation order,
the numerical problem, or the backend runtime.

**Structural checks are always on.** They guard the shape of the model or of an
object being built and run once, at set-up time, so they cost nothing per call:

- `Model` construction and lookup: a single root, valid parent indices, unique
  and non-empty body/frame names, valid joint limits, damping, friction and
  gravity, and `body_index`/`frame_index`/`joint_info` lookups.
- Object construction: `BatchState`, `simd::Workspace`, `simd::Batch`,
  `simd::BatchView` and `cuda::Batch` sizes, thread counts and CUDA launch
  configuration, null storage for a `BatchView`, and a workspace or state that
  does not belong to the model or batch size.
- `BatchState::validate()`, when called explicitly.
- URDF loading, which reports content errors regardless of build options.

A rejected structural call leaves the object unchanged, so a caller that catches
the error can keep using it. Without these checks a mistake corrupts every later
call, for example an unknown name would dereference `end()` and an out-of-range
parent would be read out of bounds by every algorithm.

**Per-call checks are optional.** Buffers, finite arguments, enumerations,
indices, operation order (`update_frames` before FK), transfer sizes and
lifecycle state are checked on every algorithm call and data transfer. They sit
on the hot path, so they are disabled by default for maximum performance. The
compile-time CMake option `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` enables them
for development and debugging; with validation disabled, the caller is
responsible for every documented precondition and invalid input can result in
undefined behavior. The validity predicate `is_configuration_valid` still
computes configuration validity when called.

The CMake test targets enable per-call validation explicitly so that invalid
input and operation-order behavior is tested even when the library default is
used. The separate `*_structural_tests` targets do not, so they verify the
structural checks in the shipped default configuration.

| Exception | Meaning | Typical examples |
| --- | --- | --- |
| `std::invalid_argument` | The supplied object, dimensions, buffer, or scalar parameter is not an acceptable input. | null non-empty buffer, mismatched `BatchState`, negative batch size, non-finite `dt`, invalid limits, workspace/model mismatch |
| `std::out_of_range` | An index or named model element is outside the model. | invalid body/frame index, unknown body/frame name, invalid `BatchState::q_of()` environment |
| `std::logic_error` | The inputs may be well-formed, but the requested operation is not valid for the current workspace state. | `update_frames` before FK, frame motion update before body motion propagation, downloading a result that has not been computed |
| `std::domain_error` | The requested numerical operation has no valid result for the supplied model. | single-robot `aba`, `inverse_mass_matrix` and `aba_derivatives` detect a non-positive-definite joint-space inertia, **only when per-call validation is enabled** (batched calls never throw; see [ABA failure reporting](#aba-failure-reporting)) |
| `std::runtime_error` | A backend or external-resource operation failed. | CUDA runtime/launch failure, failure to open a URDF file |

Enumerations are validated as well: an unknown `ReferenceFrame` value is a
caller error and produces `std::invalid_argument` consistently across scalar,
SIMD, and CUDA APIs.

## Buffer rules

For public CPU and SIMD algorithms, a pointer is valid when it is non-null or
its logical element count is zero. Consequently, null pointers are accepted for
empty models and zero-length batches. A non-null output pointer must still point
to storage for the documented number of elements; Articulus cannot inspect the
capacity of a raw pointer.

Outputs described as optional may be passed as `nullptr`; this means that the
algorithm computes and caches the result without copying that result to a
caller-owned array. CUDA APIs distinguish this from device buffers: a device
buffer is required whenever its logical count is non-zero.

`BatchState::validate()` checks its dimensions and the exact sizes of `q`, `v`,
`a`, and `tau`. SIMD and CUDA batch transfer operations call it before copying.
Malformed state therefore produces `std::invalid_argument`, rather than a
partial transfer or an out-of-bounds access.

### Center of mass and Jacobian derivatives

The center-of-mass and Jacobian-derivative calls follow the buffer rules above, with two
points. The outputs of the requested level are required: `center_of_mass(q, v, com, vcom)`
rejects a null `vcom` (it is not a request to skip the velocity). The overloads that read
the workspace throw `std::logic_error` when the state they need was not computed: the COM
Jacobian needs the body poses, and every time derivative needs the body velocities (poses
alone are not enough, because the world velocities come from the velocity cache). Body and
frame indices outside the model throw `std::out_of_range`, an unknown `ReferenceFrame`
throws `std::invalid_argument`, and so does a workspace, `Batch` or `DeviceModel` that
belongs to another model. `compute_jacobians_time_derivative` needs the body velocities (`std::logic_error` otherwise, for a
workspace without any state or with poses only), rejects null `q`/`v` in its `(q, v)` overload, and
rejects a workspace or `DeviceModel` of another model; the cache it builds is invalidated by new
poses, velocities or accelerations, so a derivative query never returns rates of older velocities.
The CUDA `Batch::download_center_of_mass*` and
`download_jacobian_time_derivative` throw `std::logic_error` before the result was computed
and after new poses or a new state invalidated it, and `std::invalid_argument` for a buffer
of the wrong size.

## ABA positive definiteness

ABA eliminates each joint through its joint-space inertia $D=S^TI^AS$, which
must be positive. Testing it costs a comparison (or a pivot check) per joint on
every call, so like every other per-call check it is enabled by
`ARTICULUS_ENABLE_RUNTIME_VALIDATION` and compiled out by default. With
validation on, a `D` that is zero, negative, or NaN is rejected, as is a `D`
that is too small to be distinguished from round-off. With validation off no
check runs: a model whose joint-space inertia is not positive definite is the
caller's responsibility (a documented precondition) and the result is
unspecified, typically `inf`/`NaN`. The model itself is never rejected here, since
this is a numerical property of a state, not a structural one. A model that is
singular at every state (a massless link on a moving joint) is caught once
instead, whatever the build: the URDF loader calls `check_joint_space_inertia`
(`UrdfOptions::check_inertia`, Python `check_inertia=True`), and a model built in
code can call it directly.

"Too small" is judged against the size of the body's own subtree, not against a
fixed unit. Eliminating a child leaves round-off of about `eps` times that
child's unreduced inertia even when the exact `D` is zero (for example a
massless body followed by a collinear joint), so `Model` stores, for every body,
a floor of $128\,\varepsilon$ times a bound on the unreduced inertia of everything below
it along the joint axes. Consequences:

- A light link is valid in every scalar type. A finger with $I_{zz}=10^{-7}$ works in
  float, and a heavy trunk does not raise the floor of its light branches.
- A singular model is rejected at any inertia magnitude, in float and double.
- Multi-DoF joints are also required to keep every Cholesky pivot above
  $128\,\varepsilon$ times the largest entry of their own block.

The bound uses the fixed link offsets along the path and ignores translation
added by prismatic, screw, cylindrical, planar and free joints. That can only
underestimate the scale, which makes the check more permissive; it never
rejects a valid model. `Model::joint_inertia_tolerance()` exposes the per-body
floor.

With mimic joints enforced, ABA eliminates a cluster (source plus followers)
instead of a single joint, and the positive-definiteness test applies to the
cluster's reduced joint-space block (the Cholesky pivots of the source
coordinate and open variables). A cluster whose reduced inertia is singular is
reported through the same channel as an ordinary singular joint.

### ABA failure reporting

When per-call validation is enabled, every backend follows one contract when a
robot's `D` is rejected (or its state is not finite, which shows up as a NaN `D`).
With validation disabled none of this happens (there is no check, hence no
exception and no poisoning):

- **That robot's whole output is NaN** (the generalized-acceleration vector for `aba`; the
  inverse mass matrix; the accelerations and matrices of `aba_derivatives`). It is never
  stale and never partly written, so no joint keeps a plausible-looking value.
- **No other robot is affected.** Robots in a batch are independent: SIMD lanes
  and CUDA threads carry on, and every healthy robot gets its correct result
  regardless of thread count or of where the failed robot sits in a pack.

How the failure is signalled depends on whether there is one robot or many:

| API | Signal | Output of the failed robot |
| --- | --- | --- |
| `aba` (single robot) | throws `std::domain_error` | all NaN (filled before the throw, so a caught error cannot expose stale values) |
| `simd::aba` (batch, `Batch`, `BatchView`, `Workspace`) | does not throw | all NaN |
| `cuda::aba` (batch) | none (a kernel cannot throw) | all NaN after synchronization |
| `inverse_mass_matrix`, `aba_derivatives` (single robot) | throws `std::domain_error` | every output (the matrix; for `aba_derivatives` the primal acceleration and all three matrices) is NaN, filled before the exception leaves the call |
| `simd::inverse_mass_matrix`, `simd::aba_derivatives` | does not throw | every output of the failed lanes is NaN |
| `cuda::inverse_mass_matrix`, `cuda::aba_derivatives` | none | every output of the failed robot is NaN after synchronization |

The batched APIs deliberately do not throw for a numerical failure: a single
diverged environment must not discard the results of the others, and the SIMD
and CUDA batches are meant to be interchangeable in application code. Detect a
failed robot by checking its outputs with `std::isnan`/`std::isfinite`.

A NaN in a robot's `q` does not always reach a joint-space inertia (for example
a NaN in the first joint only reaches the root), in which case ABA does not
report a failure and the outputs are simply NaN; non-finite inputs are not
scanned, as described in [Values and predicates](#values-and-predicates).

## Workspace lifecycle

Each workspace belongs to the model used to construct it. Passing a workspace
to an algorithm for another `Model`, or a malformed scratch object, produces
`std::invalid_argument`.
Kinematic split operations have explicit prerequisites:

```text
forward_kinematics       -> update_frames
forward_velocities       -> update_frame_velocities
forward_accelerations    -> update_frame_accelerations
```

The corresponding combined functions perform both stages. RNEA and ABA use
their own local dynamics scratch and invalidate the cached body/frame result
state; callers must run the desired kinematics pass again before requesting
cached poses or frame/body motion outputs.

## Values and predicates

Finite scalar parameters are required for integration timesteps,
interpolation parameters, random unbounded ranges, and validity tolerances.
Hot-path state values (`q`, `v`, `a`, `tau`, and external forces) are not
scanned for finiteness by dynamics or kinematics; callers can use
`is_configuration_valid` for configuration values and should validate other
numeric state before dispatch when needed.
`is_configuration_valid` returns `false` for a malformed configuration value,
such as a non-finite scalar or a non-unit quaternion. A null configuration for a
non-empty model or an invalid tolerance is a caller error and throws
`std::invalid_argument`.

Model construction rejects malformed finite limits, damping/friction values,
and gravity. `Model::with_gravity`, `with_inertia` and `with_inertias`, and the
per-robot `upload_inertias`, `upload_gravity`, `upload_armature`, `upload_damping` and `upload_friction`, reject a wrong size, a value
that is not finite, a negative mass, an inertia that is not symmetric and an
index out of range; these checks run
in every build, and a rejected upload changes nothing. Invalid body/frame names and parent indices use the same
`invalid_argument`/`out_of_range` distinction as algorithm calls.

URDF content errors—malformed XML, unsupported joints, missing references,
invalid limits, and invalid inertial data—are `std::invalid_argument`. A file
that cannot be opened remains `std::runtime_error`, because it is an I/O
failure rather than invalid URDF content.

## CUDA timing

CUDA entry points perform argument, model/batch, index, and launch-configuration
checks synchronously before kernel launch. CUDA runtime and launch failures are
reported as `std::runtime_error`. Kernel execution is asynchronous with respect
to the host, so callers must synchronize the stream/device before consuming
device results or relying on errors that can only occur during kernel
execution.

The SIMD and CUDA batch façades track which cached poses, motions, Jacobians,
and generalized accelerations have been computed. Downloading an uncomputed
result throws `std::logic_error`; a download with the wrong host vector size or
state dimensions throws `std::invalid_argument`. Updating state, generalized
forces, or external forces invalidates dependent generalized acceleration
output. Target-frame velocity and acceleration queries mark only the selected
frame result as available; an all-frame download still requires the complete
frame propagation pass. CUDA target downloads accept a one-value-per-robot
vector and do not require downloading unrelated frame results.

CUDA ABA cannot throw a C++ exception from a device kernel. With validation
enabled, a robot with a non-positive-definite joint-space inertia has its whole
generalized-acceleration vector set to NaN, visible after synchronization; the
other robots are unaffected. The SIMD batch path behaves the same way, and only
the single-robot `aba` throws `std::domain_error` (see
[ABA failure reporting](#aba-failure-reporting)). Without validation none of the
checks run.
