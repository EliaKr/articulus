# PyTorch

`articulus.torch` turns the batched algorithms into differentiable PyTorch operations, on CPU and CUDA
tensors. Gradients come from the analytical JVPs and VJPs, not from tracing the algorithms.
[Tutorial 9](../tutorials/09-pytorch.md) is a gentler start.

```python
import numpy as np
import torch
import articulus as arti
import articulus.torch as at

model = arti.load_urdf("panda.urdf", constrain_mimic_joints=True)   # fixed base: q is a plain tensor
q = torch.tensor(np.stack([arti.random_configuration(model, seed=i) for i in range(4)]), requires_grad=True)
v = torch.zeros(4, model.nv, dtype=torch.float64)
tau = torch.zeros(4, model.nv, dtype=torch.float64, requires_grad=True)

a = at.aba(model, q, v, tau)      # (batch, nv), an ordinary tensor
a.square().sum().backward()       # q.grad, tau.grad
```

- **Install PyTorch separately** (`pip install torch`). It is not a dependency of `articulus`.
- **Tensors are `(batch, dims)`,** like every batch in Articulus.
- **Call the ops as often as you like.** The underlying workspace is created once and cached per model,
  batch size and threads. The cache does not keep a model alive: a model's workspaces are released once
  nothing else holds it.
- **The same code runs on the GPU** with CUDA tensors ([CUDA](#cuda)).
- **A floating base** (or any `so3`, `se2`, `se3` joint) needs `q` as an `at.Configuration`
  ([Differentiable dynamics](#differentiable-dynamics-pytorch)).
- **Examples:** [06](../examples/06_jvp_gauss_newton_contacts.md) runs constant-memory forward-mode Gauss–Newton through contacts,
  [07](../examples/07_vjp_contact_policy_friction.md) trains a contact policy with friction-cone penalties,
  [10](../examples/10_pytorch_domain_randomized_learning.md) trains on randomized robots, and
  [11](../examples/11_pytorch_compile_and_cuda_graphs.md) uses `torch.compile` and CUDA graphs.

## Differentiable SE(3) poses (PyTorch)

```python
xi1, xi2, xi3 = (torch.randn(4, 6, requires_grad=True) for _ in range(3))
a, b, c = at.SE3.exp(xi1), at.SE3.exp(xi2), at.SE3.exp(xi3)   # decode a network's output

r = at.log6(a @ b, c)          # the residual log(c^-1 (a @ b)), (4, 6)
r.square().sum().backward()    # xi1.grad, xi2.grad, xi3.grad
```

| Type | Pose | Tangent | Point |
|---|---|---|---|
| `SE3` | `(batch, 7)`: quaternion `(w, x, y, z)`, translation | `(batch, 6)`, angular first | `(batch, 3)` |
| `SO3` | `(batch, 4)`: quaternion | `(batch, 3)` | `(batch, 3)` |
| `SE2` | `(batch, 3)`: angle, translation | `(batch, 3)`, angular first | `(batch, 2)` |

- **Decoders** turn unconstrained network outputs into poses: `SE3.exp(xi)` (exponential coordinates,
  `(..., 6)`) and `SE3.from_gram_schmidt(z)` (`(..., 9)`, ill-conditioned when the two directions are nearly
  collinear, and NaN where they are parallel or the first is zero). `SO3.from_gram_schmidt` takes `(..., 6)`, `SE2.from_gram_schmidt` `(..., 4)`.
- **Operations:** `compose` (or `@`), `inverse`, `act` (on points), `integrate`, and `log6`, `log3`,
  `se2_log`. With a second pose, the log is the relative one, `log(other^-1 pose)`.
- **`p.integrate(xi)`** is `p @ SE3.exp(xi)` as one autograd node: the update of a floating base,
  `base.integrate(dt * v[:, :6])`.
- **`SE3.from_value(pose)`** wraps a constant pose.
- **The gradient is the body tangent.** `pose.value`, the `(..., 7)` storage, never carries a gradient.
  The gradient travels through a `(..., 6)` "carrier" tensor, the pose's intrinsic tangent.
- **Without autograd,** `articulus.manifold` has the same maps with their JVPs and VJPs on NumPy arrays
  (`se3_exp`, `se3_log6`, `se3_compose`, ..., and the `so3_` and `se2_` versions).

### Poses on CUDA

- **Automatic:** `exp`, `from_gram_schmidt`, `compose`, `integrate`, `inverse`, `act` and the logs run on CUDA
  when their inputs are CUDA tensors, with no host round trip. The backward pass calls the matching
  `*_vjp_cuda`.
- **One device per call:** mixing devices raises `ValueError`. `pose.to(device)` moves a pose,
  differentiably.

```python
pose = at.SE3.exp(xi.cuda())    # value and carrier on CUDA
```

## Differentiable dynamics (PyTorch)

=== "Plain tensor q"

    ```python
    a = at.aba(model, q, v, tau)                  # (batch, nv); q (batch, nq) when nq == nv
    tau = at.rnea(model, q, v, a)
    y = at.mass_matvec(model, q, x)               # M(q) x
    z = at.inverse_mass_matvec(model, q, y)       # M(q)^-1 y
    ```

=== "Configuration, per body"

    ```python
    config = at.Configuration(model)
    config["base"] = at.SE3.exp(xi)     # or config[1]: the floating base, xi (batch, 6)
    config["FL_hip"] = angle            # a revolute joint, by name: (batch, 1)
    ...                                 # every joint-owning body
    a = at.aba(model, config, v, tau)
    a.square().sum().backward()         # xi.grad, angle.grad
    ```

=== "Configuration, from blocks"

    ```python
    q = at.Configuration.from_blocks(model, base, joints)   # base an at.SE3, joints (batch, nq - 7)
    a = at.aba(model, q, v, tau)
    base, joints = q.blocks()                               # the same blocks back
    ```

- **Why a `Configuration`:** a quaternion has four numbers but only a three-dimensional tangent, so a plain
  tensor is the wrong shape for `q`'s gradient. A `Configuration` holds an `SE3`, `SO3` or `SE2` for each
  manifold joint, and plain tensors for the rest.
- **`from_blocks`** is the form for loops: one block per manifold joint, and one tensor per run of other
  joints. For G1, it concatenates 2 blocks instead of 24.
- **Checks:** every joint-owning body must be set. A wrong wrapper raises `TypeError`, a wrong count
  `ValueError`.
- **In place:** on the CPU the ops read the tensors without a copy. Changing one in place between forward
  and backward raises PyTorch's usual "modified by an inplace operation" error. The ops keep those tensors
  with `save_for_backward`, so `saved_tensors_hooks` (activation checkpointing, offloading) see them.

## PyTorch's threads

- **`threads=0` (default):** the CPU ops run on PyTorch's own OpenMP threads, as many as
  `torch.get_num_threads()`, and start none of their own. `torch.set_num_threads(1)` makes them serial.
- **`threads=N`:** a pool of `N` threads of their own.
- **No OpenMP in PyTorch:** one `RuntimeWarning`, and a pool of their own.
- **Clashes.** After a parallel operation, PyTorch's threads keep spinning for a while and compete with a
  pool of our own. `OMP_WAIT_POLICY=passive`, set before Python starts, removes most of this, but can slow
  a network in the same loop.

## Nonlinear effects, Coriolis and centroidal dynamics

```python
h = at.nonlinear_effects(model, q, v)                         # (batch, nv)
g = at.generalized_gravity(model, q)
V, T = at.potential_energy(model, q), at.kinetic_energy(model, q, v)   # (batch,)
C = at.coriolis_matrix(model, q, v)                           # (batch, nv, nv)
y = at.coriolis_matvec(model, q, v, x)                        # C x without forming C
hg = at.centroidal_momentum(model, q, v)                      # (batch, 6), angular first
Ag, Ig, hg = at.centroidal_map(model, q, v)                   # (batch, 6, nv), (batch, 6, 6), (batch, 6)
y = at.centroidal_map_transpose_matvec(model, q, f)           # (batch, nv)
```

- **Reverse and forward mode,** on CPU and CUDA, with a plain `q` or a `Configuration`.
- **Prefer the products.** `C x` and `A_G x` cost one or two passes, derivatives included. The dense
  matrices' derivatives cost one forward and one backward pass, more than a product.
- **Also:** `coriolis_transpose_matvec`, `centroidal_momentum_time_variation`, `centroidal_map_matvec`,
  `centroidal_map_time_variation` and its products.

## Contacts

```python
forces = torch.zeros(batch, contacts.force_dimension, requires_grad=True)
tau = at.rnea(model, q, v, a, contacts=contacts, contact_forces=forces)     # M a + h - Jc^T lambda
a = at.aba(model, q, v, tau, contacts=contacts, contact_forces=forces)
r = at.contact_acceleration(model, contacts, q, v, a)                       # (batch, force_dimension)
y = at.contact_jacobian_transpose_matvec(model, contacts, q, forces)         # Jc^T lambda

w = torch.zeros(batch, model.num_bodies, 6, requires_grad=True)             # body-local wrenches
a = at.aba(model, q, v, tau, external_forces=w)
```

- **Differentiable in the forces** too, in both modes, on CPU and CUDA.
- **`external_forces=`** (`(batch, num_bodies, 6)`) is taken by `aba`, `rnea`, `nonlinear_effects`,
  `constrained_aba`, `step` and `constrained_step`.
- **On CUDA,** the contact calls use a cached batch per contact set. A `workspace=` of your own gets the set
  for the call only.

## Constrained dynamics

```python
a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=settings, references=refs)   # refs (batch, 7 * contacts)
a, lam = at.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam.detach())          # warm start
v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, restitution=0.2)
```

- **Differentiable** in `q`, `v` and `tau` through the converged solve, in both modes, on CPU and CUDA.
- **Constants:** `references`, `lambda_guess` and `impulse_guess`.
- **The solve's status** is not returned. Check it with `arti.batch.constrained_aba` (CPU) or
  `Batch.download_constraint_status` (CUDA).
- **Redundant contacts:** see [Constrained dynamics](contacts.md#redundant-contacts).

## Simulation steps

```python
q, v = at.Configuration.from_blocks(model, base, joints), v0
for k in range(steps):
    q, v = at.step(model, q, v, tau[k], dt)                 # q is a Configuration again
q, v, lam = at.constrained_step(model, contacts, q, v, tau, dt, settings=settings,
                                lambda_guess=lam.detach(),
                                applied=pushes, applied_forces=w)   # tau + J_a^T w
```

- **One node per step:** $\boldsymbol{v}' = \boldsymbol{v} + \Delta t\, \boldsymbol{a}$, then $\boldsymbol{q}' = \mathrm{integrate}(\boldsymbol{q}, \boldsymbol{v}', \Delta t)$, in place
  of the `aba`, `SE3.integrate` and update nodes.
- **Differentiable** in both modes, through the given, applied and external forces too. `dt` is a constant.
- **CUDA graphs:** a loop of steps captures in `at.cuda_graph`, backward included.

## Configuration operations

```python
q_next = at.integrate(model, q, v, dt)                  # a Configuration when q is one
r = at.difference(model, q_goal, q)                     # (batch, nv)
q_mid = at.interpolate(model, q0, q1, torch.tensor(0.3, requires_grad=True))
```

- **One autograd node each,** on CPU and CUDA, in both modes and under `torch.compile`.
- **`alpha`** is a float or a 0-dim tensor, differentiable. `dt` is a constant.
- **`difference` jumps** where a joint's relative rotation reaches $\pi$. Keep residual costs away from it,
  for example by measuring from a nearby goal.

## Frames and the center of mass

```python
frames = [model.frame_index("FL_foot"), model.frame_index("FR_foot")]
rotation, position = at.frame_placement(model, q, frames)       # (batch, 2, 3, 3), (batch, 2, 3)
pose = at.frame_pose(model, q, frames)                          # an SE3, (batch, 2, 7)
velocity = at.frame_velocity(model, q, v, frames, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
pose, velocity, acceleration = at.frame_kinematics(model, q, v, a, frames)   # one pass
J = at.frame_jacobian(model, q, frame)                          # (batch, 6, nv)
J_feet = at.frame_jacobian(model, q, frames)                    # (batch, 2, 6, nv) in one pass
J_bodies = at.body_jacobian(model, q, bodies)                   # (batch, len(bodies), 6, nv)
com, vcom, acom = at.center_of_mass(model, q, v, a)             # (batch, 3) each
Jcom = at.center_of_mass_jacobian(model, q)                     # (batch, 3, nv)
```

- **One frame index** instead of a list drops the frame axis. Several frames share one pass: ask for them
  together.
- **Motions** are angular first, in the frame's axes unless `reference` says otherwise. The linear part of
  `frame_acceleration` is the spatial one: the classical acceleration adds $\boldsymbol{\omega} \times \boldsymbol{\nu}$.
- **`frame_placement`** returns plain tensors, the simplest choice for a position or orientation loss.
- **Gradients never form a Jacobian** and visit only the frames' ancestors. `frame_jacobian`'s own
  derivative uses a closed form, with no second-order tensor.
- **`body_jacobian`** defaults to the body's own axes and also accepts `reference=` (`LOCAL`,
  `LOCAL_WORLD_ALIGNED`, or `WORLD`), just like `frame_jacobian`.

## Forward mode

```python
import torch.autograd.forward_ad as fwad

with fwad.dual_level():
    a, da = fwad.unpack_dual(at.aba(model, fwad.make_dual(q, dq), v, tau))
```

- **Closed-form JVPs,** the same as C++: `aba`, `rnea`, the mass products, the frames, the Jacobians, the
  center of mass, the poses and `Configuration`.
- **Not supported:** `torch.func` transformations such as `torch.func.jvp`, and forward mode inside
  `torch.compile`.

### Multi-tangent JVPs (`tangent_group`)

When propagating $k$ tangent directions per primal state (for example, $k$ input perturbations stacked
along the batch dimension as `(B * k, ...)` with robot $b$'s $k$ identical primals in contiguous rows
`b * k .. b * k + k - 1`), use `with at.tangent_group(k):` or pass `tangent_group=k` to any op.
Primal transforms, factorizations, and per-robot parameters are computed once per primal robot (`B`)
and reused across all $k$ tangents:

```python
import torch
import torch.autograd.forward_ad as fwad
import articulus.torch as at

# B primal robots, k tangent directions each -> (B * k, ...) dual tensors.
ws = at.make_workspace(model, B, device=device)  # sized for B primals, not B * k
q_rep = q.repeat_interleave(k, dim=0)
v_rep = v.repeat_interleave(k, dim=0)
tau_rep = tau.repeat_interleave(k, dim=0)

with torch.no_grad(), fwad.dual_level(), at.tangent_group(k):
    q_d = fwad.make_dual(q_rep, dq)       # dq: (B * k, nv)
    v_d = fwad.make_dual(v_rep, dv)
    tau_d = fwad.make_dual(tau_rep, dtau)

    a = at.aba(model, q_d, v_d, tau_d, workspace=ws)
    pose = at.frame_pose(model, q_d, frame_id, workspace=ws)
    err = at.log6(pose @ target_pose, pose)  # SE3/SO3/SE2 ops (including `@`) inherit k
    a_flat = at.aba(model, q_d, v_d, tau_d, tangent_group=1)  # explicit kwarg overrides context
```

- **Context manager & overrides:** `with at.tangent_group(k):` is thread- and async-safe
  (`contextvars`), supports nesting, applies to all articulated-body ops and `SE3`/`SO3`/`SE2`
  operations (including `@`), and is overridden by any explicit `tangent_group=` keyword argument.
- **Workspaces & per-robot parameters:** Pass a workspace sized for `B` (the number of primal
  robots); uploaded per-robot parameters are shared across each robot's $k$ tangent rows.
- **Constraints:** `tangent_group > 1` is forward-mode only (must be called inside
  `forward_ad.dual_level()` with `requires_grad=False`) and requires the total batch size to be a
  multiple of `k`.

## Different parameters per robot

```python
ws = at.make_workspace(model, batch_size, device=device)
at.upload_inertias(ws, mass, com, inertia_com)     # (batch, nb), (batch, nb, 3), (batch, nb, 3, 3)
at.upload_placements(ws, link_offsets)             # (batch, nb, 3) offsets or SE3 / (batch, nb, 7) poses
at.upload_gravity(ws, gravity)                     # (batch, 3)
at.upload_damping(ws, damping)                     # also upload_armature, upload_friction

a = at.aba(model, q, v, tau, workspace=ws)         # every model-based op takes workspace=
a.sum().backward()

at.upload_gravity(ws, gravity[robots], robots=robots)   # reset some robots
ws.clear_parameter_overrides()
```

- **Constants:** uploaded workspace parameters do not carry gradients (see below for differentiable
  parameters).
- **CUDA tensors stay on the GPU:** the upload is enqueued on the current stream, with no host round trip
  and no synchronization, and captures in `at.cuda_graph`. They are not checked. Host values into a CUDA
  workspace are checked and uploaded.
- **One workspace** serves one model, batch size and backend. With `workspace=`, `threads` and
  `threads_per_block` are ignored.
- **Run `backward` before uploading.** A workspace holds only the current parameters, so a graph built
  before an upload raises `RuntimeError` in `backward` instead of returning wrong gradients.
- **Shared values** belong on the model (`model.with_damping(...)`): no workspace and no per-robot cost.

## Differentiable model parameters and dense regressors

`aba`, `rnea`, `constrained_aba`, `impulse_dynamics`, `step`, and `constrained_step` accept optional
differentiable model parameter tensors directly as keyword arguments, with a zero-overhead fast path when
omitted:

| Argument | Shape (`B` = batch, `nb` = bodies, `nv` = DoFs) | Notes |
|---|---|---|
| `mass` | `(B, nb)` or `(nb,)` | physical body masses |
| `com` | `(B, nb, 3)` or `(nb, 3)` | body-frame centers of mass |
| `inertia_com` | `(B, nb, 6)` or `(nb, 6)` (or `(..., nb, 3, 3)`) | upper triangle `[xx, xy, xz, yy, yz, zz]` about CoM |
| `inertial_params` | `(B, nb, 10)` or `(nb, 10)` | standard barycentric `[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]` (mutually exclusive with physical inertia args) |
| `placements` | `at.SE3` `(..., nb, 7)/(..., nb, 6)` or `(..., nb, 3)` | full 6D body poses or 3D translation-only link offsets |
| `gravity` | `(B, 3)` or `(3,)` | world-frame gravitational acceleration |
| `armature`, `damping`, `friction` | `(B, nv)` or `(nv,)` | pass `friction_velocity=` if the model has none |

- **Batched or shared across the batch:** an unbatched tensor (e.g., `(nb, 10)` or `(3,)`) is broadcast
  across all `B` robots and its gradients are automatically summed across the batch in `backward()`.
- **Both AD modes and compilation:** reverse-mode (`backward()`), forward-mode (`forward_ad`),
  multi-tangent (`tangent_group=k`), `torch.compile(fullgraph=True)`, and `at.cuda_graph` are all
  supported on CPU and CUDA.
- **Physically-consistent SysID & morphology co-design:** parameterize each body's $4\times 4$ SPD
  pseudo-inertia $\mathbf{J}_i = L_i L_i^T \in \mathcal{S}_{++}^4$ via unconstrained Log-Cholesky
  parameters, read off the linear barycentric vector $\boldsymbol{\pi}_i$ (`inertial_params`), and
  jointly optimize inertias and 3D link offsets (`placements`) with standard PyTorch optimizers:

```python
# Unconstrained Log-Cholesky -> SPD 4x4 pseudo-inertia J -> standard barycentric pi (nb, 10)
# Jointly differentiate through inverse/forward dynamics and 3D link lengths:
tau = at.rnea(model, q, v, a, inertial_params=pi, placements=link_offsets, gravity=gravity)
acc = at.aba(model, q, v, tau_meas, inertial_params=pi, placements=link_offsets, gravity=gravity)
loss = (tau - tau_meas).square().mean() + (acc - a_meas).square().mean()
loss.backward()                                    # gradients flow to Log-Cholesky params and link_offsets
```

- **Dense RNEA regressors & Jacobians (CPU & CUDA, `torch.compile`-ready):**

```python
Y = at.joint_torque_regressor(model, q, v, a)                                  # (B, nv, 10 * nb)
reg = at.joint_torque_regressor(model, q, v, a, placements=True, gravity=True, joint_dynamics=True)
Jg = at.rnea_gravity_jacobian(model, q)                                        # (B, nv, 3)
d_arm, d_damp, d_fric = at.rnea_joint_dynamics_jacobian(model, v, a)           # each (B, nv)
```

## CUDA

```python
a = at.aba(model, q.cuda(), v.cuda(), tau.cuda())   # the same call, on the GPU
```

- **All arguments on one device,** CPU or the same GPU. Mixing raises `ValueError`; nothing moves between
  devices implicitly. `Configuration.to("cuda")` moves a configuration, differentiably.
- **PyTorch's current stream:** every call is enqueued on it, so work on that stream is ordered. Mixing
  streams needs the usual `wait_stream` or `synchronize`.
- **Streams and threads:** each stream gets its own cached batch, so calls on several streams can run
  at once. Threads share a stream's batch and take turns while each call is enqueued; the GPU work itself
  overlaps as usual. A `workspace=` of your own is one call at a time: give each stream and thread its own.
- **No host round trip:** `python/tests/test_device_residency.py` checks every op with the CUDA profiler.
- **`threads_per_block=`** (default `0`, by occupancy) is the CUDA counterpart of `threads=`.
- **Copies:** see the next section.

## Copies

`articulus.torch` never moves data between the CPU and the GPU on its own. Within a device, here is what each
call copies.

**On the CPU:**

| Data | Copied? |
|---|---|
| contiguous inputs of the model's dtype | no: read in place, through a NumPy view of the tensor's memory |
| non-contiguous inputs (`x[:, :nv]`, `x.T`) | yes: `.contiguous()` first |
| inputs of the other dtype (`float32` for a `Model`) | yes: converted, and computed in the model's precision |
| outputs | new tensors over the native result's memory: allocated, not copied again |
| `out=` | the result is computed, then copied into `out` |
| saved inputs read by `backward` | no: the same views |

**On CUDA:**

| Op | Inputs | Outputs |
|---|---|---|
| `aba`, `rnea` and their JVPs and VJPs, without contacts or external forces | read in place (bound to the cached batch for the call) | written in place into new tensors, or into `out=` |
| the same with `contacts=` or `external_forces=` | copied device to device into a cached batch, forces included | new tensors |
| every other op | copied device to device into a cached batch | new tensors, or into `out=` |
| `constrained_aba`, `impulse_dynamics`, the steps | references and guesses are read in place; the state and the body wrenches are copied | new tensors |
| per-robot parameter uploads (`at.upload_*`) | a device-to-device scatter into the workspace | none |

- **Non-contiguous inputs and inputs that share memory** are copied first on CUDA too.
- **Dtype:** CUDA tensors must have the model's dtype; there is no conversion.
- **`Configuration`** assembles `q` from its blocks on every call: one concatenation, with
  `Configuration.from_blocks` and few blocks, against one per body otherwise.
- **`at.cuda_graph`** copies its arguments into the graph's own input tensors on every replay, then runs
  every kernel with no Python, autograd or launch overhead.
- **A device-to-device copy** is one kernel launch plus the array's bandwidth: cheap at large batches,
  dominated by the launch at small ones, and captured in a CUDA graph like the rest.
- **Measured:** [example 04](../examples/04_zero_copy_batched_rollouts.md) checks with PyTorch's allocator that
  contiguous inputs and `out=` allocate nothing on CUDA, and what slices cost.

## `out=`

```python
a = torch.empty(batch, model.nv, dtype=torch.float64, device="cuda")
with torch.no_grad():
    for _ in range(steps):
        at.aba(model, q, v, tau, out=a)        # the same tensor every step
        v += dt * a
```

- **Not differentiated:** an op given `out=` refuses arguments that require grad while grad mode is on.
- **No allocation** on CUDA for `aba`, `rnea`, `mass_matvec`, `inverse_mass_matvec` and the single-output
  products, with a plain-tensor `q`. The other ops, and the CPU path, copy the result into `out`.
- **`out=` only writes tensor outputs:** `SE3`/`SO3`/`SE2` and `Configuration` outputs (such as `frame_pose`,
  the pose element of `frame_kinematics`, or the next `Configuration` of `step`/`integrate`/`interpolate`)
  cannot take an `out=` tensor (pass `None` in their tuple slot).
- **For a differentiated loop,** use `at.cuda_graph` instead.

## CUDA graphs

```python
def rollout(base, joints, v):                 # CUDA tensors and poses
    for _ in range(100):
        q = at.Configuration.from_blocks(model, base, joints)
        v = v + dt * at.aba(model, q, v, tau)
        base = base.integrate(dt * v[:, :6])
        joints = joints + dt * v[:, 6:]
    return base, joints, v

graphed = at.cuda_graph(rollout, base, joints, v)   # warm up and capture, once
base_T, joints_T, v_T = graphed(base, joints, v)    # replay, with any arguments of the same shapes
```

- **Why:** at small batches a loop costs what launching its kernels costs. A graph replays every kernel
  without Python, autograd or launch overhead.
- **Arguments:** tensors, poses, `Configuration`s, and tuples, lists and dicts of these, all on one CUDA
  device. Anything else is fixed at capture.
- **Everything is captured,** a `torch.autograd.grad` inside included, so a whole training step can be one
  graph. The graph's inputs require grad where the example arguments do, so the function can
  differentiate with respect to them. The graph has no autograd connection to its arguments.
- **Outputs** are the graph's own tensors, overwritten by the next call: `.clone()` what must outlive it.
- **Rules:** the same kernels on every call. No data-dependent Python control flow, no host transfers or
  synchronizations (`.item()`, `.cpu()`, CPU tensors, `torch.linalg.solve`; use `torch.linalg.solve_ex`).
  A failed capture can leave the CUDA context unusable: fix it and restart the process.
- **Gain:** on an RTX 3080 in float32, a 100-step G1 rollout of one robot takes 31 ms eagerly and 11 ms as a
  graph; 20 iterations of differentiable IK with backward, 80 ms and 13 ms. At 4,096 robots the kernels
  dominate, and the two are within a few percent.

## Compiling with `torch.compile`

Every `articulus.torch` operation traces into `torch.compile(..., fullgraph=True)` with no graph break, on
the CPU and on CUDA, and the compiled function gives the eager values and gradients.
[Tutorial 14](../tutorials/09-pytorch.md#compiling-with-torchcompile) is a gentler start.

```python
@torch.compile(fullgraph=True)
def loss(xi, joints, v, taus):
    q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
    for k in range(taus.shape[0]):
        v = v + dt * at.aba(model, q, v, taus[k])     # native calls...
        q = at.integrate(model, q, v, dt)             # ...and PyTorch code between them
    base, joints = q.blocks()
    return at.log6(base).square().sum() + v.square().sum()

loss(xi, joints, v, taus).backward()      # the backward pass is compiled too
```

!!! tip "In eager mode, `at.step` gets most of the gain"

    `at.step` does ABA, the velocity update and the integration as one native call and one autograd node.
    In eager mode that removes most of what compiling removes, and then there is little left for
    `torch.compile` to do. Compile when the loop has PyTorch code of its own between the Articulus calls: a
    custom integrator, a policy network, a loss on every step.

### What traces

All of `articulus.torch`, forward and backward:

- the SE(3), SO(3) and SE(2) maps and `Configuration`;
- the dynamics (`aba`, `rnea`, the mass products), with contacts and external forces;
- frames, Jacobians and the center of mass;
- the nonlinear effects, Coriolis and centroidal quantities;
- the constrained solves (`constrained_aba`, `impulse_dynamics`) and the steps (`step`, `constrained_step`);
- the configuration operations (`integrate`, `difference`, `interpolate`);
- the per-robot parameters of a `workspace=`, differentiable parameter kwargs, dense regressors, and `out=`.

`torch._dynamo.explain(function)(*arguments)` shows it: one graph, no break.

### How it works

- **Custom ops.** While compiling, each native call is an op of the `articulus` library
  (`torch.ops.articulus.aba`, `torch.ops.articulus.step`, ...), registered with its output shape, so PyTorch
  can trace through it without running it. Its backward pass is another op.
- **Eager mode is unchanged.** Outside `torch.compile`, the same functions call the native code directly,
  with no op dispatch.
- **What gets faster** is the PyTorch code around the native calls (integration, losses, a policy network)
  and the autograd bookkeeping between them. The native calls run the same kernels either way.
- **`torch.library.opcheck`** passes for every op (`python/tests/test_torch_compile.py`).

### Backends

| Backend | CPU | CUDA |
|---|---|---|
| `"inductor"` (default) | generates C++ for the PyTorch code around the native calls | needs Triton |
| `"aot_eager"` | traces forward and backward, generates no code | works without Triton |
| `"cudagraphs"` | | traces, then replays forward and backward as CUDA graphs |

- **Triton** comes with PyTorch's CUDA wheels on Linux. Without it, Inductor fails on CUDA with
  `TritonMissing`; pick `"aot_eager"` or `"cudagraphs"`.
- **`at.cuda_graph`** is Articulus's own CUDA-graph capture, without `torch.compile`
  ([CUDA graphs](#cuda-graphs)). Use one or the other, not both on the same function.

### Recompilation

PyTorch guards a compiled function on what it saw. With Articulus, it recompiles for:

| Change | Recompiles |
|---|---|
| another model (a different `Model` object) | yes |
| another contact set or workspace | yes |
| a second batch size | once; the batch dimension is dynamic after that |
| new values in the same tensors, new torques, new parameters in the same workspace | no |

- **`dynamic=True`** compiles a dynamic batch dimension from the first call, so there is no second
  compilation.
- **Keep one model object:** `model.with_gravity(...)` returns a new model, so calling it inside the
  compiled function, or alternating models, recompiles. For values that change, use
  [per-robot parameters](parameters.md) on a workspace.
- **Objects a trace saw stay alive.** A compiled graph refers to the models, contact sets and settings it
  traced, so `articulus.torch` keeps those objects (not their workspaces) alive until you call
  `at.clear_traced_objects_cache()` (after `torch._dynamo.reset()`). A new temporary contact set on each call
  then recompiles rather than running with a stale one: create it once.
- **`TORCH_LOGS=recompiles`** prints every recompilation and the guard that failed.

### Debugging and limitations

- **`fullgraph=True`** turns a graph break into an error, with the line that caused it;
  `TORCH_LOGS=graph_breaks` lists breaks without failing, and `torch._dynamo.explain(fn)(*args)` shows
  the graph count and reasons. Articulus ops do not break the graph.
- **Forward mode:** `torch.autograd.forward_ad` inside a compiled function raises "Attempted to wrap a dual
  tensor input". Use it eagerly; [forward mode](#forward-mode) works there.
- **Uploading parameters between forward and backward:** as in eager mode, the backward pass raises
  `RuntimeError` rather than return wrong gradients.
- **`out=` does not save the copy:** a compiled call with `out=` computes the result, then copies it into
  `out`.

## Cost of `articulus.torch`

On the CPU at small batches, a differentiated loop costs what PyTorch's autograd costs per node, not the
dynamics. On the i7-10700K (one G1 robot, float64, one thread):

| | Native | Through `articulus.torch` |
|---|---|---|
| `aba` forward | 9 µs | about 45 µs |
| `aba` forward and backward | 26 µs | about 170 µs, of which 31-40 µs is `torch.autograd.grad` itself |
| an SE(3) map | below 1 µs | 13-17 µs |

So, in a loop:

- **build `q` with `Configuration.from_blocks`,** not per body;
- **integrate a floating base with `base.integrate(dt * v[:, :6])`,** one node, or take the whole step with
  `at.step`;
- **differentiate the whole loop at once,** one `torch.autograd.grad` over the rollout.

Together these take a BPTT step on G1 from 640 µs to about 210 µs, against about 50 µs for the same loop
on `articulus.batch` with the VJPs called by hand. At large batches, or on CUDA with `at.cuda_graph`, the
per-node cost no longer dominates.

## Leak messages at exit

`nanobind: leaked ... instances!` at exit, after creating a `Model`, `Workspace` or `Batch` at a script's top
level, is not a real leak: CPython tears modules down in no guaranteed order. Put the script's body in a
function:

```python
def main():
    model = arti.load_urdf(...)
    ...                          # everything in here
    return exit_code

status = main()
gc.collect()
sys.exit(status)
```

**Python API reference:** [`articulus.torch`](../reference/python/torch.md).
