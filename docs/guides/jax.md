# JAX

`articulus.jax` exposes Articulus's batched CPU SIMD and CUDA rigid-body algorithms as native **XLA FFI custom calls** (`jax.ffi`), composable with `jax.jit`, `jax.vmap`, `jax.jvp`, `jax.vjp`, `jax.grad`, `jax.jacfwd`, `jax.jacrev`, `jax.lax.scan`, and `jax.checkpoint` (`remat`). Derivatives come from Articulus's analytical JVPs and VJPs rather than tracing through the algorithms.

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
    a = aj.aba(model, q, v, tau)
    return jnp.sum(a ** 2)

dq, dv, dtau = jax.grad(loss, argnums=(0, 1, 2))(q, v, tau)
```

## Installation

JAX is a strictly optional runtime dependency: `import articulus` never imports `jax`, and Articulus builds with zero build-time dependency on JAX or XLA libraries.

```bash
pip install "articulus[jax]"          # CPU (SIMD + thread pool)
pip install "articulus[cuda13,jax]"   # CUDA 13 + JAX (or cuda12)
```

- **Requirements:** `jax >= 0.4.35` (typed XLA FFI API).
- **Shapes:** Both unbatched `(dims,)` and arbitrarily batched `(*batch, dims)` arrays are accepted; `jax.vmap` flattens leading axes into a single batched C++/CUDA FFI call with zero Python loops.
- **Precision auto-conversion:** JAX defaults to `float32` (`jax_enable_x64=False`), while `articulus.load_urdf` returns a `float64` `Model`. `articulus.jax` caches both `float32` and `float64` model handles transparently and dispatches to the precision of the input arrays.
- **Device placement:** Each FFI primitive lowers to Articulus's CPU SIMD kernels on JAX CPU devices and to Articulus's CUDA kernels directly on the XLA CUDA stream on JAX GPU devices, with no host round trips.

## Differentiable Lie-group PyTrees (`SE3`, `SO3`, `SE2`, `Configuration`)

Floating bases and spherical/planar joints live on Lie groups whose storage dimension (`nq`) differs from their tangent dimension (`nv`). `articulus.jax` registers `SE3`, `SO3`, `SE2`, and `Configuration` as JAX PyTrees that separate the manifold value from an intrinsic tangent carrier, so `jax.grad`, `jax.jvp`, `jax.vmap`, and `jax.lax.scan` differentiate cleanly in the body tangent space.

```python
xi1 = jnp.ones((4, 6)) * 0.1
xi2 = jnp.ones((4, 6)) * -0.05
xi3 = jnp.zeros((4, 6))

@jax.jit
def pose_loss(x1, x2, x3):
    a, b, c = aj.SE3.exp(x1), aj.SE3.exp(x2), aj.SE3.exp(x3)
    r = aj.log6(a @ b, c)          # log(c^-1 (a @ b)), shape (4, 6)
    return jnp.sum(r ** 2)

g1, g2, g3 = jax.grad(pose_loss, argnums=(0, 1, 2))(xi1, xi2, xi3)
```

| Type | Storage `.value` | Tangent `.carrier` | Point |
|---|---|---|---|
| `SE3` | `(..., 7)`: quaternion `(w, x, y, z)`, translation | `(..., 6)`, angular first | `(..., 3)` |
| `SO3` | `(..., 4)`: quaternion `(w, x, y, z)` | `(..., 3)` | `(..., 3)` |
| `SE2` | `(..., 3)`: angle, translation | `(..., 3)`, angular first | `(..., 2)` |

- **Decoders:** `SE3.exp(xi)` (exponential coordinates), `SE3.from_gram_schmidt(z)` (`(..., 9)`), `SO3.from_gram_schmidt(z)` (`(..., 6)`), `SE2.from_gram_schmidt(z)` (`(..., 4)`), and `SE3.from_value(pose)` for constant poses.
- **Operations:** `compose` (`@`), `inverse`, `act`, `integrate`, and `log6`, `log3`, `se2_log` (with an optional second pose for the relative logarithm).

### Configurations for floating-base and manifold-joint models

For models whose joints are all Euclidean (`nq == nv`), pass a plain array `q`. For models with a floating base (`se3`) or any `so3` / `se2` joint, pass a `Configuration`:

=== "From blocks (recommended for `jit` / `scan`)"

    ```python
    base = aj.SE3.exp(xi)                           # (batch, 7) value, (batch, 6) carrier
    q = aj.Configuration.from_blocks(model, base, joints)
    a = aj.aba(model, q, v, tau)
    base_out, joints_out = q.blocks()
    ```

=== "Constant configuration from a raw `q` array"

    ```python
    q = aj.Configuration.from_q(model, q_array)     # wraps manifold segments via from_value
    a = aj.aba(model, q, v, tau)
    q_array_out, _ = q.assemble()
    ```

=== "Per body"

    ```python
    q = aj.Configuration(model)
    q["base"] = aj.SE3.exp(xi)
    q["FL_hip"] = angle
    ...
    ```

## Core dynamics, kinematics, and centroidal ops

All core Articulus algorithms are available under `articulus.jax` with full forward-mode (`jvp`, `jacfwd`) and reverse-mode (`vjp`, `grad`, `jacrev`) analytical derivatives:

```python
# Dynamics
tau = aj.rnea(model, q, v, a)                                  # inverse dynamics
a   = aj.aba(model, q, v, tau)                                 # forward dynamics
dtau_dq, dtau_dv, M_rnea = aj.rnea_derivatives(model, q, v, a) # dense RNEA Jacobians
da_dq, da_dv, Minv = aj.aba_derivatives(model, q, v, tau)      # dense ABA Jacobians
M   = aj.crba(model, q)                                        # joint-space mass matrix
y   = aj.mass_matvec(model, q, x)                              # M(q) x
z   = aj.inverse_mass_matvec(model, q, y)                      # M(q)^-1 y
qn, vn = aj.step(model, q, v, tau, dt)                         # semi-implicit Euler step
h   = aj.nonlinear_effects(model, q, v)
g   = aj.generalized_gravity(model, q)
C   = aj.coriolis_matrix(model, q, v)
Cx  = aj.coriolis_matvec(model, q, v, x)
CTx = aj.coriolis_transpose_matvec(model, q, v, x)
T   = aj.kinetic_energy(model, q, v)
V   = aj.potential_energy(model, q)

# Kinematics, Jacobians, and configuration ops
R, p = aj.frame_placement(model, q, frame_ids)                 # (..., F, 3, 3), (..., F, 3)
poses, vels, accs = aj.frame_kinematics(model, q, frame_ids, v=v, a=a)
J_f = aj.frame_jacobian(model, q, frame_ids, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
J_b = aj.body_jacobian(model, q, body_ids)
com, v_com, a_com = aj.center_of_mass(model, q, v=v, a=a)
J_c = aj.center_of_mass_jacobian(model, q)
q_next = aj.integrate(model, q, v, dt)
dq     = aj.difference(model, q1, q2)
q_mid  = aj.interpolate(model, q1, q2, alpha)

# Centroidal dynamics
hg  = aj.centroidal_momentum(model, q, v)
dhg = aj.centroidal_momentum_time_variation(model, q, v, a)
Ag  = aj.centroidal_map(model, q)
Ag, Ig, hg = aj.centroidal_map(model, q, v)
```

### Multi-tangent `jacfwd` optimization

Calling `jax.jacfwd` (or `jax.vmap(jax.jacfwd(...))`) on dynamics, kinematics, Jacobian, COM, or contact ops automatically detects batched tangents with unbatched primals and lowers to Articulus's multi-tangent `TangentGroup` FFI kernels. The forward pass is computed once and all tangent columns are propagated together in a single C++/CUDA kernel call.

## Contacts and constrained dynamics

Pass an `articulus.ContactSet` (captured statically at trace time, like `model`):

```python
contacts = arti.ContactSet(
    model,
    [
        ("FL_foot", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED),
        ("FR_foot", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED),
    ],
)
settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.RECURSIVE, Kd=20.0)

a, lam = aj.constrained_aba(model, contacts, q, v, tau, settings=settings)
qn, vn, lam = aj.constrained_step(model, contacts, q, v, tau, dt, settings=settings, lambda_guess=lam)
v_plus, impulse = aj.impulse_dynamics(model, contacts, q, v, restitution=0.2, settings=settings)
a_c = aj.contact_acceleration(model, contacts, q, v, a)
tau_c = aj.contact_jacobian_transpose_matvec(model, contacts, q, lam)

# Contact forces also plug directly into rnea / aba / step / nonlinear_effects:
tau = aj.rnea(model, q, v, a, contacts=contacts, contact_forces=lam)
```

All contact ops support `jax.jit`, `jax.vmap`, `jax.lax.scan`, `jax.jvp`, `jax.grad`, `jax.jacfwd`, and `jax.jacrev` on both CPU and CUDA.

## Functional parameter overrides, domain randomization, and system ID

Unlike mutable workspaces, `articulus.jax` exposes per-robot physical parameters as **pure functional keyword arguments** (`mass`, `com`, `inertia_com`, `inertial_params`/`inertias`, `placements`, `gravity`, `armature`, `damping`, `friction`, `friction_velocity`). Any subset can be vmapped over environments (for domain randomization) or differentiated through `jax.grad` / `jax.jacfwd` / `jax.lax.scan` (for system identification and differentiable co-design):

```python
# Domain randomization via jax.vmap over per-robot masses and gravity:
step_dr = jax.jit(jax.vmap(
    lambda q, v, tau, m, g: aj.step(model, q, v, tau, dt, mass=m, gravity=g)
))
q_next, v_next = step_dr(q_batch, v_batch, tau_batch, mass_batch, gravity_batch)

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

Dense RNEA parameter regressors are also available:

```python
Y = aj.joint_torque_regressor(model, q, v, a)                                  # (..., nv, 10 * nb)
reg = aj.joint_torque_regressor(model, q, v, a, placements=True, gravity=True, joint_dynamics=True)
G = aj.rnea_gravity_jacobian(model, q)                                         # (..., nv, 3)
d_arm, d_damp, d_fric = aj.rnea_joint_dynamics_jacobian(model, v, a)
```

## Rollouts (`lax.scan`), checkpointing (`remat`), and threads

- **`jax.lax.scan` and `jax.checkpoint`:** Wrapping `aj.step`, `aj.constrained_step`, or IK iterations inside `jax.lax.scan` fuses the entire control loop and BPTT backward pass inside XLA with zero Python per-step overhead. Pair with `jax.checkpoint` (`remat`) for long horizons to bound activation memory.
- **CPU threading (`threads=`) and `jax.shard_map`:** Every op accepts a static `threads: int = 1` keyword argument controlling Articulus's C++ SIMD thread pool on CPU. For multi-core CPU rollouts or optimization loops, you can either set `threads=N` on a single host device or shard the batch across multiple JAX CPU host devices (`XLA_FLAGS="--xla_force_host_platform_device_count=N"`) with `jax.shard_map` and `threads=1` so the entire `lax.scan` loop runs in parallel across cores without per-call barrier synchronization.
- **CUDA graph / command buffer safety:** All GPU FFI handlers declare `XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE` and pre-allocate workspaces, contact sets, and parameter override buffers in the XLA FFI `initialize` phase (outside stream capture).
  - Avoid passing the exact same device array twice on one call and two distinct arrays on the next call to the same `jit`-compiled function if XLA CUDA command buffers are enabled, as pointer-overlap copies can change child-graph topology during `cuGraphExecUpdate`.
  - When running iterative `constrained_step` inside `jax.lax.scan` on CUDA, use XLA's default command-buffer flags (or `FUSION,CUBLAS,CUDNN,CUSTOM_CALL,CONDITIONAL` without `WHILE`) to avoid nested CUDA graph conditional issues in the CUDA driver.
- **Cache lifecycle:** Models and contact sets traced into compiled XLA executables are kept alive by an internal handle registry so C++ pointers remain valid across cached `jit` calls. Call `aj.clear_traced_objects_cache()` (together with `jax.clear_caches()`) if you create many distinct models in a long-running process and want to reclaim CPU/CUDA workspace memory immediately.

## Performance snapshot (Go2)

Measured with `scripts/benchmarks/problem_benchmark.py` (all outputs verified to `0 mismatches` against Articulus's double-precision SIMD reference via `--check`):

- **CPU (`float64`, 1 thread, `go2`):**
  - `ik` (20 unrolled DLS iterations + gradient): `articulus-jax` runs in **0.59 ms** ($B=1$), **4.57 ms** ($B=16$), **29.8 ms** ($B=128$) — **1.8×–2.5× faster than `frax`** and **1.7×–4.2× faster than Python-looped `articulus.batch`**, because XLA eliminates per-iteration Python dispatch while calling Articulus's SIMD kinematics/Jacobians.
  - `bptt` (10 gradient steps × 50 rollout steps): **3.93 ms** ($B=1$), **17.9 ms** ($B=16$), **135.8 ms** ($B=128$) — **5.1×–8.8× faster than `frax`**.
  - `sim_dr` (200 steps with per-robot inertias): **0.91 ms** ($B=1$), **3.80 ms** ($B=16$), **30.9 ms** ($B=128$) — **1.9×–5.3× faster than `frax`**.
- **CUDA (`float32`, compute mode, `go2`):**
  - `ik`: **8.07 ms** ($B=16$), **8.37 ms** ($B=128$), **11.77 ms** ($B=1024$) — **1.12×–1.19× faster than `frax`**.
  - `bptt`: **79.0 ms** ($B=16$), **80.4 ms** ($B=128$), **85.7 ms** ($B=1024$) — **1.58×–3.89× faster than `frax`**.
  - `sim_dr`: **16.8 ms** ($B=16$), **18.2 ms** ($B=128$), **18.9 ms** ($B=1024$) — **1.07×–1.64× faster than `frax`**.

**Python API reference:** [`articulus.jax`](../reference/python/jax.md).
