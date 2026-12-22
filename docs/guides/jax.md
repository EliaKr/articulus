# JAX

`articulus.jax` turns Articulus's batched CPU SIMD and CUDA rigid-body algorithms into native **XLA FFI
custom calls** (`jax.ffi`), composable with `jax.jit`, `jax.vmap`, `jax.jvp`, `jax.vjp`, `jax.grad`,
`jax.jacfwd`, `jax.jacrev`, `jax.lax.scan`, and `jax.checkpoint` (`remat`). Derivatives come from
Articulus's analytical JVPs and VJPs rather than tracing through the algorithms.
[Tutorial 10](../tutorials/10-jax.md) is a gentler start.

```python
import jax
import jax.numpy as jnp
import numpy as np
import articulus as arti
import articulus.jax as aj

jax.config.update("jax_enable_x64", True)   # optional: float32 works out of the box too

model = arti.load_urdf("panda.urdf", constrain_mimic_joints=True)   # fixed base: q is a plain array
q = jnp.asarray(np.stack([arti.random_configuration(model, seed=i) for i in range(4)]))
v = jnp.zeros((4, model.nv))
tau = jnp.zeros((4, model.nv))

@jax.jit
def loss(q, v, tau):
    a = aj.aba(model, q, v, tau)      # (batch, nv), an ordinary JAX array
    return jnp.sum(a ** 2)

dq, dv, dtau = jax.grad(loss, argnums=(0, 1, 2))(q, v, tau)
```

- **Install JAX separately** (`pip install "articulus[jax]"` for CPU, or
  `pip install "articulus[cuda13]" "jax[cuda13]"` / `cuda12` for GPU — or `jax[cuda13-local]` with a
  system CUDA toolkit).
  Requires `jax >= 0.4.35` (typed XLA FFI API). `import articulus` never imports `jax`, and Articulus
  builds with zero build-time dependency on JAX or XLA libraries.
- **Shapes:** both unbatched `(dims,)` and arbitrarily batched `(*batch, dims)` arrays are accepted;
  `jax.vmap` flattens leading axes into a single batched C++/CUDA FFI call with zero Python loops.
- **Precision auto-conversion:** JAX defaults to `float32` (`jax_enable_x64=False`), while
  `articulus.load_urdf` returns a `float64` `Model`. `articulus.jax` caches both `float32` and `float64`
  model handles transparently and dispatches to the precision of the input arrays.
- **The same code runs on the GPU** when arrays live on a JAX CUDA device ([CUDA](#cuda)).
- **A floating base** (or any `so3`, `se2`, `se3` joint) needs `q` as an `aj.Configuration`
  ([Differentiable dynamics](#differentiable-dynamics-jax)).
- **Examples:** eight Articulus examples have JAX counterparts in
  [`examples/jax/`](https://github.com/upatras-lar/articulus/tree/master/examples/jax), including
  [06](../examples/06_jvp_gauss_newton_contacts.md) (forward-mode Gauss–Newton through contacts),
  [07](../examples/07_vjp_contact_policy_friction.md) (BPTT contact policy with friction cones),
  [10](../examples/10_pytorch_domain_randomized_learning.md) (domain-randomized learning), and
  [11](../examples/11_pytorch_compile_and_cuda_graphs.md) (`jax.jit` + `jax.lax.scan` rollouts).

## Differentiable SE(3) poses (JAX)

```python
xi1 = jnp.ones((4, 6)) * 0.1
xi2 = jnp.ones((4, 6)) * -0.05
xi3 = jnp.zeros((4, 6))

@jax.jit
def pose_loss(x1, x2, x3):
    a, b, c = aj.SE3.exp(x1), aj.SE3.exp(x2), aj.SE3.exp(x3)   # decode a network's output
    r = aj.log6(a @ b, c)                                      # log(c^-1 (a @ b)), (4, 6)
    return jnp.sum(r ** 2)

g1, g2, g3 = jax.grad(pose_loss, argnums=(0, 1, 2))(xi1, xi2, xi3)
```

| Type | Storage `.value` | Tangent `.carrier` | Point |
|---|---|---|---|
| `SE3` | `(..., 7)`: quaternion `(w, x, y, z)`, translation | `(..., 6)`, angular first | `(..., 3)` |
| `SO3` | `(..., 4)`: quaternion `(w, x, y, z)` | `(..., 3)` | `(..., 3)` |
| `SE2` | `(..., 3)`: angle, translation | `(..., 3)`, angular first | `(..., 2)` |

- **Registered JAX PyTrees:** `SE3`, `SO3`, `SE2`, and `Configuration` pass cleanly through `jax.jit`,
  `jax.vmap`, `jax.jvp`, `jax.grad`, `jax.lax.scan`, and `jax.checkpoint`.
- **Decoders** turn unconstrained network outputs into poses: `SE3.exp(xi)` (exponential coordinates,
  `(..., 6)`) and `SE3.from_gram_schmidt(z)` (`(..., 9)`), `SO3.from_gram_schmidt(z)` (`(..., 6)`),
  `SE2.from_gram_schmidt(z)` (`(..., 4)`).
- **Operations:** `compose` (or `@`), `inverse`, `act` (on points), `integrate`, and `log6`, `log3`,
  `se2_log`. With a second pose, the log is the relative one, `log(other^-1 pose)`.
- **`p.integrate(xi)`** is `p @ SE3.exp(xi)` as one FFI op: the update of a floating base,
  `base.integrate(dt * v[..., :6])`.
- **`SE3.from_value(pose)`** wraps a constant pose.
- **The gradient is the body tangent.** `pose.value`, the `(..., 7)` storage, never carries a gradient.
  The gradient travels through the `(..., 6)` `.carrier` leaf, the pose's intrinsic tangent.

### Poses on CUDA

`exp`, `from_gram_schmidt`, `compose`, `integrate`, `inverse`, `act`, and the logs lower automatically to
Articulus's CUDA FFI kernels on JAX GPU devices, with no host round trip.

## Differentiable dynamics (JAX)

=== "Plain array q"

    ```python
    a   = aj.aba(model, q, v, tau)                 # (..., nv); q (..., nq) when nq == nv
    tau = aj.rnea(model, q, v, a)
    y   = aj.mass_matvec(model, q, x)              # M(q) x
    z   = aj.inverse_mass_matvec(model, q, y)      # M(q)^-1 y
    M   = aj.crba(model, q)                        # (..., nv, nv)
    Minv = aj.inverse_mass_matrix(model, q)        # (..., nv, nv)
    dtau_dq, dtau_dv, M_rnea = aj.rnea_derivatives(model, q, v, a)
    da_dq, da_dv, Minv_aba = aj.aba_derivatives(model, q, v, tau)
    ```

=== "Configuration, from blocks (recommended for `jit` / `scan`)"

    ```python
    base = aj.SE3.exp(xi)                                   # (..., 7) value, (..., 6) carrier
    q = aj.Configuration.from_blocks(model, base, joints)
    a = aj.aba(model, q, v, tau)
    base_out, joints_out = q.blocks()
    ```

=== "Configuration, from a raw `q` array"

    ```python
    q = aj.Configuration.from_q(model, q_array)             # wraps manifold segments via from_value
    a = aj.aba(model, q, v, tau)
    q_array_out, _ = q.assemble()
    ```

=== "Configuration, per body"

    ```python
    q = aj.Configuration(model)
    q["base"] = aj.SE3.exp(xi)
    q["FL_hip"] = angle
    ...
    ```

- **Why a `Configuration`:** a quaternion has four numbers but only a three-dimensional tangent, so a plain
  array is the wrong shape for `q`'s gradient. A `Configuration` holds an `SE3`, `SO3`, or `SE2` for each
  manifold joint, and plain arrays for the rest.
- **`from_blocks`** is the form for `jit` and `lax.scan` loops: one block per manifold joint, and one array
  per contiguous run of Euclidean joints.

## Threads and CPU sharding

- **`threads=1` (default):** every op accepts a static `threads: int = 1` keyword argument controlling
  Articulus's C++ SIMD thread pool on CPU.
- **Single-device batching:** set `threads=N` for a single large batched call on CPU.
- **Multi-core loops (`jax.shard_map`):** for multi-core CPU rollouts or optimization loops, shard the
  batch across multiple JAX CPU host devices (`XLA_FLAGS="--xla_force_host_platform_device_count=N"`) with
  `jax.shard_map` and `threads=1`. Each core then runs its own `lax.scan` loop independently without
  per-step thread-pool barrier synchronization.

## Nonlinear effects, Coriolis and centroidal dynamics

```python
h   = aj.nonlinear_effects(model, q, v)
g   = aj.generalized_gravity(model, q)
C   = aj.coriolis_matrix(model, q, v)
Cx  = aj.coriolis_matvec(model, q, v, x)
CTx = aj.coriolis_transpose_matvec(model, q, v, x)
T   = aj.kinetic_energy(model, q, v)
V   = aj.potential_energy(model, q)

hg  = aj.centroidal_momentum(model, q, v)
dhg = aj.centroidal_momentum_time_variation(model, q, v, a)
Ag  = aj.centroidal_map(model, q)
Ag, Ig, hg = aj.centroidal_map(model, q, v)
```

Also available: `centroidal_map_matvec`, `centroidal_map_transpose_matvec`,
`centroidal_map_time_variation`, `centroidal_map_time_variation_matvec`, and
`centroidal_map_time_variation_transpose_matvec`.

## Contacts

Pass an `articulus.ContactSet` (captured statically at trace time, like `model`):

```python
contacts = arti.ContactSet(
    model,
    [
        ("FL_foot", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED),
        ("FR_foot", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED),
    ],
)

tau   = aj.rnea(model, q, v, a, contacts=contacts, contact_forces=lam)
a_out = aj.aba(model, q, v, tau, contacts=contacts, contact_forces=lam)
a_c   = aj.contact_acceleration(model, contacts, q, v, a)
tau_c = aj.contact_jacobian_transpose_matvec(model, contacts, q, lam)
```

`contact_forces` also plugs directly into `step` and `nonlinear_effects`.

## Constrained dynamics

```python
settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.RECURSIVE, Kd=20.0)

a, lam = aj.constrained_aba(model, contacts, q, v, tau, settings=settings)
v_plus, impulse = aj.impulse_dynamics(model, contacts, q, v, restitution=0.2, settings=settings)
```

Both `ConstraintSolver.RECURSIVE` and `ConstraintSolver.DIRECT` are supported, with analytical JVPs and
VJPs on both CPU SIMD and CUDA.

## Simulation steps

```python
qn, vn = aj.step(model, q, v, tau, dt)
qn, vn, lam = aj.constrained_step(
    model, contacts, q, v, tau, dt, settings=settings, lambda_guess=lam
)
```

`step` and `constrained_step` fuse ABA / constrained ABA, the velocity update, and manifold configuration
integration into a single XLA FFI custom call, forward and backward.

## Configuration operations

```python
q_next = aj.integrate(model, q, v, dt)
dq     = aj.difference(model, q1, q2)
q_mid  = aj.interpolate(model, q1, q2, alpha)
```

## Frames and the center of mass

```python
pose = aj.frame_pose(model, q, frame_id)                            # aj.SE3
R, p = aj.frame_placement(model, q, frame_ids)                      # (..., F, 3, 3), (..., F, 3)
vel  = aj.frame_velocity(model, q, v, frame_ids)
acc  = aj.frame_acceleration(model, q, v, a, frame_ids)
poses, vels, accs = aj.frame_kinematics(model, q, frame_ids, v=v, a=a)
J_f  = aj.frame_jacobian(model, q, frame_ids, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
J_b  = aj.body_jacobian(model, q, body_ids)
com, v_com, a_com = aj.center_of_mass(model, q, v=v, a=a)
J_c  = aj.center_of_mass_jacobian(model, q)
```

## Forward mode

```python
a, da = jax.jvp(lambda q_: aj.aba(model, q_, v, tau), (q,), (dq,))
J = jax.jacfwd(lambda q_: aj.aba(model, q_, v, tau))(q)
```

- **Fused single-call JVPs:** `jax.jvp` lowers directly to Articulus's analytical JVPs across dynamics,
  kinematics, Jacobians, COM, contacts, constrained dynamics, simulation steps, and per-robot parameters,
  computing both primal and tangent in a single C++/CUDA FFI call.
- **Automatic multi-tangent `jacfwd`:** calling `jax.jacfwd` (or `jax.vmap(jax.jacfwd(...))`) automatically
  detects batched tangents with unbatched primals and lowers to Articulus's multi-tangent `TangentGroup`
  FFI kernels. The forward pass is computed once and all tangent columns are propagated together in a
  single C++/CUDA kernel call — no manual context manager needed.
- **Saved-state reverse mode:** `jax.vjp` and `jax.grad` reuse saved forward factorizations and state
  (on `aba`, `inverse_mass_matvec`, `step`, `rnea` / `nonlinear_effects` / `generalized_gravity` on CUDA,
  centroidal ops, `constrained_aba`, `impulse_dynamics`, and `constrained_step`), avoiding a redundant
  forward pass in backward.

## Different parameters per robot (domain randomization)

Unlike mutable workspaces, `articulus.jax` exposes per-robot physical parameters as **pure functional
keyword arguments** that compose directly with `jax.vmap`:

```python
step_dr = jax.jit(jax.vmap(
    lambda q, v, tau, m, g: aj.step(model, q, v, tau, dt, mass=m, gravity=g)
))
q_next, v_next = step_dr(q_batch, v_batch, tau_batch, mass_batch, gravity_batch)
```

Every dynamics op (`aba`, `rnea`, `constrained_aba`, `impulse_dynamics`, `step`, `constrained_step`)
accepts any subset of `mass`, `com`, `inertia_com`, `inertial_params`, `placements`, `gravity`, `armature`,
`damping`, `friction`, and `friction_velocity`. Omitted arguments take the zero-overhead model-default path.

## Differentiable model parameters and dense regressors

Because parameters are ordinary JAX array arguments, they are automatically differentiable with `jax.grad`,
`jax.jvp`, and `jax.jacfwd` — including across `jax.lax.scan` rollouts:

```python
# Differentiable system identification with physically consistent Log-Cholesky inertias:
def id_loss(theta, grav, damp):
    pi = aj.log_cholesky_to_inertial_params(theta)    # guaranteed 4x4 SPD pseudo-inertia
    def body(carry, u_t):
        q, v = carry
        qn, vn = aj.step(model, q, v, u_t, dt, inertial_params=pi, gravity=grav, damping=damp)
        return (qn, vn), jnp.sum(vn ** 2)
    _, costs = jax.lax.scan(body, (q0, v0), u_seq)
    return jnp.sum(costs)

grad_theta, grad_grav, grad_damp = jax.jit(jax.grad(id_loss, argnums=(0, 1, 2)))(theta0, g0, damp0)
```

Dense RNEA parameter regressors and Jacobians are also available:

```python
Y = aj.joint_torque_regressor(model, q, v, a)                                  # (..., nv, 10 * nb)
reg = aj.joint_torque_regressor(model, q, v, a, placements=True, gravity=True, joint_dynamics=True)
G = aj.rnea_gravity_jacobian(model, q)                                         # (..., nv, 3)
d_arm, d_damp, d_fric = aj.rnea_joint_dynamics_jacobian(model, v, a)
```

## CUDA

Every `articulus.jax` primitive lowers to Articulus's CPU SIMD kernels on JAX CPU devices and to
Articulus's CUDA kernels directly on XLA's CUDA stream on JAX GPU devices, with zero host round trips.
Place inputs on the GPU with `jax.device_put` (or create them on the default GPU device) and run the exact
same code.

## Compiling with `jax.jit`, `lax.scan`, and CUDA command buffers

Every `articulus.jax` operation is a first-class XLA FFI custom call, so whole control loops, rollouts,
and BPTT training steps compile into a single XLA executable with zero Python per-step overhead:

```python
@jax.jit
def rollout_loss(q0, v0, taus):
    def body(carry, tau_t):
        q, v = carry
        qn, vn = aj.step(model, q, v, tau_t, dt)
        return (qn, vn), jnp.sum(vn ** 2)
    _, costs = jax.lax.scan(body, (q0, v0), taus)
    return jnp.sum(costs)

grads = jax.jit(jax.grad(rollout_loss, argnums=2))(q0, v0, taus)
```

### What traces and compiles

All of `articulus.jax`, forward and backward, composes with `jax.jit`, `jax.vmap`, `jax.jvp`, `jax.vjp`,
`jax.grad`, `jax.jacfwd`, `jax.jacrev`, `jax.lax.scan`, and `jax.checkpoint` (`remat`):

- `SE3`, `SO3`, `SE2`, and `Configuration` PyTrees;
- core dynamics (`aba`, `rnea`, `crba`, `inverse_mass_matrix`, mass products, `rnea_derivatives`,
  `aba_derivatives`);
- kinematics, frame/body Jacobians, center of mass, and configuration operations;
- nonlinear effects, Coriolis, energies, and centroidal quantities;
- contacts, constrained solves (`constrained_aba`, `impulse_dynamics`), and simulation steps (`step`,
  `constrained_step`);
- functional per-robot parameters, Log-Cholesky inertias, and dense regressors.

### Recompilation

XLA recompiles a `jax.jit`-ted function when any static argument or array shape/dtype changes:

| Change | Recompiles |
|---|---|
| another `Model`, `ContactSet`, or `ConstraintSettings` | yes |
| a different batch size or array dtype (`float32` vs `float64`) | yes |
| new values in the same arrays (states, controls, per-robot parameters) | no |

- **Keep one `Model` / `ContactSet`:** avoid calling `model.with_gravity(...)` inside a jitted function;
  pass `gravity=` as a functional array argument instead.

### CUDA command buffers (CUDA graphs)

All GPU FFI handlers declare `XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE` and pre-allocate
workspaces, contact sets, and parameter override buffers in the XLA FFI `initialize` phase (outside stream
capture), so XLA can capture compiled rollouts and BPTT steps into CUDA command buffers automatically.

- **Pointer aliasing:** avoid passing the exact same device array twice on one call and two distinct arrays
  on the next call to the same `jit`-compiled function if XLA CUDA command buffers are enabled, as
  pointer-overlap copies can change child-graph topology during `cuGraphExecUpdate`.
- **Iterative `constrained_step` inside `lax.scan` on CUDA:** use XLA's default command-buffer flags (or
  `FUSION,CUBLAS,CUDNN,CUSTOM_CALL,CONDITIONAL` without `WHILE`) to avoid nested CUDA graph conditional
  issues in the CUDA driver.

### Checkpointing (`jax.checkpoint`)

For long BPTT horizons, wrap the `jax.lax.scan` step body with `jax.checkpoint` (`jax.remat`) to trade
recomputation for bounded activation memory.

## Cache lifecycle

Models and contact sets traced into compiled XLA executables are kept alive by an internal handle registry
so C++ pointers remain valid across cached `jit` calls. Call `aj.clear_traced_objects_cache()` (together
with `jax.clear_caches()`) if you create many distinct models in a long-running process and want to reclaim
CPU/CUDA workspace memory immediately.

**Python API reference:** [`articulus.jax`](../reference/python/).
