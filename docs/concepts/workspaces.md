# Workspaces

Articulus separates what does not change while a robot moves, the **model**, from the memory that every
evaluation needs, the **workspace**. You create both once, before the loop, and the algorithms then run
without allocating memory.

## The rule

```text
model, workspace(s), inputs, outputs
```

Every algorithm takes its arguments in this order. A workspace belongs to one model and is used by one
thread at a time: give each thread its own, and share the model freely (it is never written to).

## Which workspace an algorithm needs

On the scalar CPU there are four workspace types. Every algorithm takes a `Workspace`; the dense
derivatives, the JVPs and the VJPs take one more, of their own kind:

| Workspace | Needed by | Holds |
|---|---|---|
| `Workspace<T>` | every algorithm that walks the tree: kinematics, Jacobians, RNEA, ABA, CRBA, center of mass, centroidal, contacts, constrained dynamics, and the derivatives below | body transforms, poses, velocities, accelerations and forces; frame poses and motions; the joint-Jacobian cache; articulated-body and composite-inertia scratch; center-of-mass scratch |
| `DerivativeWorkspace<T>` | `rnea_derivatives`, `aba_derivatives`, `coriolis_matrix` and its `_jvp`/`_vjp`, `centroidal_map_vjp`, `centroidal_map_time_variation_jvp`/`_vjp`, `constrained_aba_derivatives`, `impulse_dynamics_derivatives` | world-frame velocities, accelerations and 6x6 inertias of every body, per-coordinate scratch, and two `nv` x `nv` scratch matrices |
| `JvpWorkspace<T>` | `rnea_jvp`, `aba_jvp`, `mass_matvec`, `inverse_mass_matvec`, `nonlinear_effects_jvp`, `frame_kinematics_jvp`, `centroidal_map_time_variation_matvec`, the `_jvp` of the contact, Coriolis and centroidal products, `constrained_aba_jvp`, `impulse_dynamics_jvp` (and, with the `DerivativeWorkspace`, the dense constrained derivatives) | one tangent velocity, acceleration and force per body |
| `VjpWorkspace<T>` | `rnea_vjp`, `aba_vjp`, `mass_matvec_vjp`, `inverse_mass_matvec_vjp`, `nonlinear_effects_vjp`, `frame_kinematics_vjp`, the `_vjp` of the contact, Coriolis and centroidal products, `constrained_aba_vjp`, `impulse_dynamics_vjp` | one cotangent per body and quantity, and the matrix-free mass solve's scratch |
| none | `integrate`, `difference`, `interpolate`, `distance`, `neutral`, `random_configuration` and their derivatives | (they work joint by joint, without the tree) |

The Jacobian products (`frame_jacobian_jvp`, `body_jacobian_vjp`, `center_of_mass_jacobian_vjp`, ...)
and the gravity and energy gradients only need the `Workspace`.

```cpp
articulus::Workspace<double> workspace(model);
articulus::DerivativeWorkspace<double> derivatives(model);   // only if you use dense derivatives
articulus::JvpWorkspace<double> jvp(model);                  // only if you use JVPs
articulus::VjpWorkspace<double> vjp(model);                  // only if you use VJPs

articulus::rnea_derivatives(model, workspace, derivatives, q, v, a, dtau_dq, dtau_dv);
articulus::rnea_vjp(model, workspace, vjp, q, v, a, tau_bar, tau, q_bar, v_bar, a_bar);
```

## Why they are split

- **You pay only for what you use.** A control loop that runs RNEA needs a few kilobytes; the dense
  derivatives need `nv` x `nv` matrices and 6x6 world inertias per body, which a controller should not
  carry. A reverse-mode training loop needs cotangents but no tangents.
- **No allocation after construction.** Every scalar workspace allocates all its memory in its
  constructor, so the guarantee is simple to state and to test: once the workspaces exist, no call
  allocates. A single workspace that grew on demand would allocate on the first call of each kind.
- **Movable, not copyable.** All four scalar C++ workspaces (`Workspace`, `DerivativeWorkspace`,
  `JvpWorkspace`, `VjpWorkspace`) default `noexcept` move construction and assignment, so they can be
  returned from functions or stored in `std::vector`, while copying is deleted to prevent accidental
  scratch duplication.

## Batches and Python

The batched backends trade this explicitness for convenience, because they are created once per batch
and their size is dominated by the robots anyway:

| | Workspace | Derivative, tangent and cotangent scratch |
|---|---|---|
| SIMD (`simd::Workspace`, `simd::Batch`) | one object, created for a batch size and a thread count | inside the same workspace, allocated by the first call that needs it (later calls do not allocate) |
| CUDA (`cuda::Batch`) | the batch: state, scratch and results on the device | inside the batch, allocated by the first call that needs it |
| Python, scalar (`arti.Workspace`) | one object that holds all four scalar workspaces | included |
| Python, batches (`articulus.batch.BatchWorkspace`, `articulus.cuda.Batch`) | as SIMD and CUDA above | as SIMD and CUDA above |

Python calls use a default workspace per model when you do not pass one; pass your own with
`workspace=` for each thread. `articulus.torch` creates and caches its batch workspaces itself.

## What a workspace remembers

A workspace also caches results between calls, so that several queries at the same state do not repeat
the work:

```text
body poses  ->  body velocities  ->  body accelerations
     |
     +--> joint-Jacobian cache (compute_jacobians) --> joint-column rates (compute_jacobians_time_derivative)
```

- Functions that take `q` (and `v`, `a`) compute what they need and leave it in the workspace.
- Overloads that do not take `q` read the workspace: `frame_jacobian(model, workspace, frame, J)` after
  `forward_kinematics`, `frame_velocity` after `forward_velocities`, and so on.
- New poses invalidate everything after them; new velocities invalidate the accelerations and the
  rates. A query on a workspace that lacks what it needs throws `std::logic_error` (`RuntimeError` in
  Python) in a build with runtime validation.
- `has_body_poses()`, `has_body_velocities()`, `has_body_accelerations()`, `has_jacobians()` and
  `has_jacobian_rates()` tell what a workspace currently holds.

The CUDA `Batch` keeps a validity flag per result as well: a download before its computation, or after
the state changed, throws. See [Errors and invalid input](../guides/errors.md#workspace-lifecycle).

## Memory

The scalar workspaces grow with the number of bodies, and the dense-derivative one with `nv`²: a few
kilobytes to a few hundred for typical robots. A SIMD workspace grows linearly with the batch, about
23 KB per robot for Go2 in double precision; see [SIMD batches](../guides/simd.md#allocation-memory-and-batch-size).
The CUDA derivative scratch is about 125-180 KB per robot for a humanoid in double precision.

**C++ API reference:** [Workspaces & checks](../reference/cpp/articulus/workspaces.md).
