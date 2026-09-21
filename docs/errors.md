# Invalid input and error behavior

When enabled, Articulus validates public host-side entry points before
changing outputs or enqueueing CUDA work. The exception type identifies
whether the problem is in the caller's data, the requested index, the
operation order, the numerical problem, or the backend runtime.

Runtime validation is disabled by default for maximum performance. The
compile-time CMake option `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` enables
public-input and workspace lifecycle validation for development and debugging;
with validation disabled, the caller is responsible for every documented
precondition and invalid input can result in undefined behavior. The validity
predicate `is_configuration_valid` still computes configuration validity when
called.

The CMake test targets enable runtime validation explicitly so that invalid
input and operation-order behavior is tested even when the library default is
used.

| Exception | Meaning | Typical examples |
| --- | --- | --- |
| `std::invalid_argument` | The supplied object, dimensions, buffer, or scalar parameter is not an acceptable input. | null non-empty buffer, mismatched `BatchState`, negative batch size, non-finite `dt`, invalid limits, workspace/model mismatch |
| `std::out_of_range` | An index or named model element is outside the model. | invalid body/frame index, unknown body/frame name, invalid `BatchState::q_at()` index |
| `std::logic_error` | The inputs may be well-formed, but the requested operation is not valid for the current workspace state. | `update_frames` before FK, frame motion update before body motion propagation, downloading a result that has not been computed |
| `std::domain_error` | The requested numerical operation has no valid result for the supplied model. | scalar/SIMD ABA detects a non-positive-definite joint-space inertia |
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
and gravity. Invalid body/frame names and parent indices use the same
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

CUDA ABA cannot throw a C++ exception from a device kernel. If a batch lane has
non-positive-definite joint-space inertia, that lane's generalized acceleration
output is non-finite after synchronization; the scalar and SIMD paths report
the same condition as `std::domain_error`.
