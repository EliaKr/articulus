# Errors and invalid input

What Articulus checks, when, and what it raises.

## Two tiers of checks

| | Structural checks | Per-call checks |
|---|---|---|
| **When** | always, in every build | only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` |
| **Cost** | once, at set-up | on every algorithm call and transfer |
| **What** | building models, workspaces, batches; URDF loading; uploads of parameters | buffers, sizes, indices, finite arguments, enumerations, the order of operations, ABA's pivots |
| **Without them** | a mistake would corrupt every later call | the caller is responsible for every documented precondition; invalid input is undefined behavior |

- **Structural checks** cover a model's single root, parent indices, unique names, limits, damping,
  friction and gravity, name lookups, the sizes of `BatchState`, workspaces and batches, thread counts, CUDA
  launch configurations, and a workspace or state that belongs to another model or batch size.
- **A rejected structural call changes nothing**, so a caller that catches the error can keep using the
  object.
- **Per-call checks** are off by default, for speed. Turn them on while developing. In Python,
  `arti.has_runtime_validation` tells whether they are on; `out=` shapes and stale workspaces/batches
  (after a model changes structure) are always checked.
- **The test targets** turn per-call checks on, and the `*_structural_tests` targets leave them off, so both
  configurations are tested.

## Exceptions

| C++ | Python | Meaning | Examples |
|---|---|---|---|
| `std::invalid_argument` | `ValueError` | an input is not acceptable | a null non-empty buffer, a mismatched `BatchState`, a negative batch size, a non-finite `dt`, invalid limits, a workspace of another model, an unknown `ReferenceFrame` |
| `std::out_of_range` | `IndexError` | an index or name is outside the model | a body or frame index, an unknown name, `BatchState::q_of()` of a robot outside the batch |
| `std::logic_error` | `RuntimeError` | the operation is not valid in the current state | `update_frames` before forward kinematics, downloading a result that was not computed |
| `std::domain_error` | `ValueError` | the numerical problem has no valid result | single-robot `aba`, `inverse_mass_matrix`, `aba_derivatives` on a singular joint-space inertia, with per-call checks on ([below](#aba-failure-reporting)) |
| `std::runtime_error` | `RuntimeError` | a backend or resource failed | a CUDA launch, a URDF file that cannot be opened |

## Buffer rules

- **Null pointers** are valid for empty outputs: a pointer is valid when it is non-null or its element count
  is zero.
- **Capacity:** a non-null pointer must point to the documented number of elements. Articulus cannot check
  the capacity of a raw pointer.
- **Optional outputs** may be `nullptr`: the algorithm then caches the result without copying it out. CUDA
  device buffers are required whenever their count is nonzero.
- **Requested outputs are required:** `center_of_mass(q, v, com, vcom)` rejects a null `vcom`; it is not a
  request to skip the velocity.
- **`BatchState::validate()`** checks the sizes of `q`, `v`, `a` and `tau`. Batch transfers call it before
  copying, so malformed state never causes a partial transfer.

## Workspace lifecycle

A workspace belongs to the model it was built for: another model's workspace raises `std::invalid_argument`.
In Python, a `Workspace` or `BatchWorkspace` created before the model changed structure (`add_body`,
`add_frame`, ...) also raises `ValueError` in every build (`articulus.torch` caches adapt automatically).
The split kinematics have prerequisites:

```text
forward_kinematics       -> update_frames
forward_velocities       -> update_frame_velocities
forward_accelerations    -> update_frame_accelerations
```

- **The combined functions** (`forward_frame_kinematics`, ...) run both stages.
- **RNEA and ABA invalidate** the cached poses and motions: run the kinematics again before querying them.
- **Cached-state queries** need their state: the COM Jacobian needs the poses, every time derivative needs
  the velocities (poses alone are not enough). Otherwise they throw `std::logic_error`.
- **`compute_jacobians_time_derivative`** needs the velocities, and its cache is invalidated by new poses,
  velocities or accelerations, so a query never returns rates of older velocities.
- **Batches** track which results were computed. A download before the computation, or after an upload
  invalidated it, throws `std::logic_error`; a host vector of the wrong size throws
  `std::invalid_argument`. One-frame queries mark only that frame as available.

## ABA positive definiteness

ABA eliminates each joint through its joint-space inertia $\boldsymbol{D} = \boldsymbol{\mathcal{S}}^{\mathsf T} \boldsymbol{\mathcal{I}}^A \boldsymbol{\mathcal{S}}$, which must be positive.

- **Per-call check:** with runtime validation on, a $\boldsymbol{D}$ that is zero, negative, NaN, or too small to tell
  from round-off is rejected. Without it, the result of a singular state is unspecified, typically `inf` or
  NaN.
- **Models that are singular everywhere** (a massless link on a moving joint) are caught once, in every
  build: by the URDF loader (`check_inertia`), or by `check_joint_space_inertia(model)` for a model built
  in code.
- **"Too small"** is relative to the body's subtree: $128\,\varepsilon$ times a bound on the inertia below it
  along the joint axes (`Model::joint_inertia_tolerance()`). So a light finger ($I_{zz} = 10^{-7}$) works in
  `float`, a heavy trunk does not raise the floor of its light branches, and a singular model is rejected
  at any scale.
- **Multi-DoF joints** keep every Cholesky pivot above $128\,\varepsilon$ times the largest entry of their block.
- **Mimic clusters** (a source and its followers) are tested on their reduced block, and reported the same
  way.

### ABA failure reporting

With per-call checks on, when a robot's $\boldsymbol{D}$ is rejected:

- **That robot's whole output is NaN:** the accelerations of `aba`, the inverse mass matrix, every output of
  `aba_derivatives`. It is never stale or partly written.
- **No other robot is affected,** at any thread count and wherever the failed robot sits in a pack.

| API | Signal | Failed robot's output |
|---|---|---|
| `aba`, `inverse_mass_matrix`, `aba_derivatives` (one robot) | throws `std::domain_error` | all NaN, filled before the throw |
| `simd::` versions (batch, `Batch`, `BatchView`, `Workspace`) | none | all NaN |
| `cuda::` versions | none (a kernel cannot throw) | all NaN after synchronization |

- **Batches do not throw** for a numerical failure: one diverged robot must not discard the others. Check
  the outputs with `std::isnan` or `np.isnan`.
- **A NaN in `q`** does not always reach a joint-space inertia (a NaN in the first joint only reaches the
  root). ABA then reports nothing, and the outputs are simply NaN.

## Values and predicates

- **Finite parameters are required:** time steps, interpolation parameters, random ranges and tolerances.
- **Step size and restitution:** with `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON`, `step` and
  `constrained_step` reject `dt < 0` (`dt == 0` preserves `(q, v)`), and `impulse_dynamics` rejects
  non-finite `restitution` or values outside `[0, 1]`.
- **State finiteness:** with `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON`, `rnea`, `aba`, `crba`, `step`,
  and `constrained_dynamics` reject non-finite (`NaN`/`Inf`) entries in `q`, `v`, `a`, and `tau`.
  Without runtime validation, state buffers are not scanned on the hot path; use
  `is_configuration_valid` to validate configurations explicitly.
- **Quaternions:** `is_configuration_valid` returns `false` for a non-finite value or a non-unit
  quaternion (a null configuration or an invalid tolerance throws `std::invalid_argument`). Dynamics
  routines normalize non-unit quaternions on the fly (mapping a zero quaternion to identity).
- **Physical inertias and parameter changes:** `add_body`, `add_mimic_body`, `add_free_floating_base`,
  `set_body_inertia`, `with_gravity`, `with_inertia`, and host per-robot `upload_inertias` reject a
  wrong size, a non-finite value, a negative mass, an asymmetric or non-PSD inertia tensor, a tensor
  violating the principal-moment triangle inequality ($I_a + I_b \ge I_c$, within URDF/MJCF rounding
  tolerance), and an index out of range, in every build. Callers that intentionally construct
  non-physical test models may opt out with `validate_physical = false`; CUDA device-to-device
  `upload_inertias_device` skips host validation for zero overhead.
- **URDF/MJCF content errors** (malformed XML, unsupported joints, missing references, invalid limits or
  inertias) are `std::invalid_argument`. A file that cannot be opened is `std::runtime_error`.

## CUDA timing

- **Before the launch:** arguments, model and batch, indices and the launch configuration are checked on the
  host, synchronously.
- **Launch and runtime failures** are `std::runtime_error`.
- **Kernels are asynchronous:** synchronize before using results, or before relying on errors that can only
  happen while a kernel runs.
- **No exceptions from kernels:** a failed robot's output is NaN, as above.
