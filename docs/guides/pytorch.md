# PyTorch

`articulus.torch` (`import articulus.torch as at`) needs PyTorch installed separately
(`pip install torch`) -- it is not a dependency of `articulus` itself, and the rest of the
package works without it. The fastest path from zero to a gradient, for a fixed-base robot (no
`so3`/`se2`/`se3` joint, so `q` is a plain tensor -- see "Differentiable dynamics" below for a
floating base):

```python
import numpy as np
import torch
import articulus as arti
import articulus.torch as at

model = arti.load_urdf("panda.urdf")                             # nq == nv == 8, fixed base
nv = model.nv
batch = 4

q = torch.tensor(np.tile(arti.random_configuration(model, seed=0), (batch, 1)),
                 dtype=torch.float64, requires_grad=True)
v = torch.zeros(batch, nv, dtype=torch.float64)
tau = torch.zeros(batch, nv, dtype=torch.float64, requires_grad=True)

a = at.aba(model, q, v, tau)      # forward dynamics, (batch, nv), differentiable in q/v/tau
loss = a.square().sum()
loss.backward()                   # q.grad, tau.grad: ordinary PyTorch
```

What to expect: `a` is a plain `torch.Tensor`, indistinguishable from any other PyTorch op's
output, so it composes with `torch.optim`, `nn.Module`, an unrolled rollout, etc. like anything
else (example 16 trains a small policy this way). Calling `at.aba`/`at.rnea`/etc. repeatedly
(e.g. once per training step) is the expected usage, not an anti-pattern -- the underlying
`BatchWorkspace` is created once and cached per `(model, batch size, threads)`, not rebuilt on
every call. The cache does not keep a model alive: once nothing else holds a model, its cached
workspaces (CPU and CUDA, and the CUDA batches of its contact sets) are released at the next call
that needs a new one, so a process that loads one model after another, one per experiment, does
not accumulate them.

With a CUDA build and a CUDA-enabled PyTorch, the exact same code runs on the GPU by passing
CUDA tensors instead of CPU ones -- same function, same shapes, nothing else changes:

```python
a = at.aba(model, q.cuda(), v.cuda(), tau.cuda())    # identical call, now GPU-resident end to end
```

If `model` has a floating base or any `so3`/`se2`/`se3` joint, a plain tensor is the wrong
*shape* for `q`'s own gradient (a quaternion has four numbers but only a three-dimensional
angular tangent) -- `at.Configuration` is the wrapper that supplies the right one; see
"Differentiable dynamics" below. If a script creates a `Model`/`Workspace`/`Batch` at module
scope and prints `nanobind: leaked ... instances!` on exit, that is not a real leak -- see the
note under "Differentiable dynamics" below.

See `examples/python/15_pytorch_se3.py`, `16_pytorch_policy_training.py` and
`17_pytorch_cuda_dynamics.py` for complete, self-checking programs built on this: fitting two
unknown SE(3) poses, training a small policy through `aba`, and the CUDA path's own
correctness/gradient/speed checks ([Examples](../examples/index.md) has the full index).

## Differentiable SE(3) poses (PyTorch)

`arti.manifold` is a model-free submodule of batched pose algebra for `SE3` (`se3_exp`,
`se3_gram_schmidt`, `se3_log6`, `se3_compose`, `se3_inverse`, `se3_act`, `se3_adjoint`), `SO3`
(the same set, prefixed `so3_`, with `so3_log3` in place of `se3_log6`) and `SE2` (prefixed
`se2_`, with `se2_log`) -- each the primal operation plus its analytic, matrix-free JVP/VJP
(`*_jvp`/`*_vjp`, and `*_adjoint_transpose`), over a `(batch, dims)` array per the table below
(float32 and float64; no `Model` is involved). All of them also have a raw CUDA counterpart on `arti.cuda`, with the
same names plus `_cuda`, on `(batch, dims)` CUDA tensors:

| | pose | tangent/cotangent | point |
| --- | --- | --- | --- |
| `SE3` | `(batch, 7)` = `(quaternion[w,x,y,z], translation[3])` | `(batch, 6)` angular-first | `(batch, 3)` |
| `SO3` | `(batch, 4)` = `quaternion[w,x,y,z]` | `(batch, 3)` | `(batch, 3)` |
| `SE2` | `(batch, 3)` = `(angle, translation[2])` | `(batch, 3)` angular-first | `(batch, 2)` |

`se3_log6(pose)`/`so3_log3(pose)`/`se2_log(pose)` is the plain logarithm; with a second pose
`other`, the relative logarithm `log(other^-1 pose)` instead (`log6(p) == log6(p, identity)`,
and likewise for the other two) -- in C++, all three are the same overloaded `log()` per type,
named `log6`/`log3`/`log` only at this outer boundary, where overloading on argument count isn't
available (see the naming note in [Configurations and manifolds](../concepts/configurations.md), and "Differentiating geometric operations" in
`articulus_math.pdf`). `SO3`'s is `log3`, not
`log`, because that name is reserved for the rotation-only case (Pinocchio's own `log3`/`log6`
convention); `SE2`'s has no reserved name of its own, so it is just `log`.

`articulus.torch` (imported separately; requires PyTorch, which is not a dependency of the rest
of the package) builds a differentiable `SE3` type on top of it:

```python
import torch
import articulus.torch as at

xi1, xi2, xi3 = torch.randn(4, 6, requires_grad=True), torch.randn(4, 6, requires_grad=True), \
    torch.randn(4, 6, requires_grad=True)
a, b, c = at.SE3.exp(xi1), at.SE3.exp(xi2), at.SE3.exp(xi3)   # exponential-coordinate decoder

r = at.log6(a @ b, c)          # six-dimensional residual log(c^-1 (a @ b))
loss = r.square().sum()
loss.backward()                # xi1.grad, xi2.grad, xi3.grad: ordinary PyTorch
```

`SE3.value` (the `(..., 7)` pose storage) never gets a PyTorch gradient -- the mathematical
object differentiated is always the pose's intrinsic six-dimensional body tangent, carried
through `.backward()` by a same-shaped `(..., 6)` "carrier" tensor whose own forward numerical
contents are irrelevant (see the module docstring in `python/articulus/torch.py`, and the
"Derivation of the SE(3) exponential and its Jacobians" and "Differentiating geometric operations"
sections of `articulus_math.pdf`). `SE3.exp(xi)`
(exponential coordinates, `(..., 6)`) and `SE3.from_gram_schmidt(z)` (`(..., 9)` raw Gram-Schmidt coordinates `(a,b,t)`,
degenerate when `a` is near zero or `a`,`b` are nearly collinear) each decode an unconstrained NN
output into an `SE3`; `.compose()`/`@`, `.inverse()` and `.act()` operate on `SE3`s;
`SE3.from_value(pose)` wraps a constant (non-differentiable) pose. `p.integrate(xi)` is
`p @ SE3.exp(xi)` -- the semi-implicit Euler update of a floating base, `base.integrate(dt * v[:, :6])` --
with the same values and gradients, as one autograd node instead of two (see "Cost of
`articulus.torch`" below).

## CUDA

`.exp()` and `.from_gram_schmidt()` dispatch to CUDA automatically when their input is a CUDA
tensor, for `SE3`, `SO3` and `SE2` alike -- the value and carrier they return are then CUDA
tensors too, with no host round trip:

```python
pose = at.SE3.exp(xi.cuda())    # value, carrier: both CUDA, computed by cu.se3_exp_cuda
```

This is `arti.cuda`'s raw `se3_exp_cuda`/`se3_gram_schmidt_cuda` (and `so3_`/`se2_`) functions
underneath (see "CUDA batches" above) -- `.backward()` likewise calls the matching `*_vjp_cuda`.
`.compose()`/`@`, `.integrate()`, `.inverse()`, `.act()` and `log6()`/`log3()`/`se2_log()` run the same way on CUDA poses, with no host
round trip, and forward mode (`torch.autograd.forward_ad`) reaches the closed-form JVPs on both devices. All of a call's
poses and points must be on one device (`ValueError` otherwise); `pose.to(device)` moves a pose, differentiably.

## Differentiable dynamics (PyTorch)

`at.aba`/`at.rnea`/`at.mass_matvec`/`at.inverse_mass_matvec` are `articulus.batch`'s dynamics
(forward, inverse, `M(q) @ x`, `M(q)^-1 @ x`), each `(batch, nv) -> (batch, nv)` and
differentiable in every argument, built the same carrier way as `SE3`: a plain tensor is the
wrong *shape* for `q`'s gradient whenever a joint's ambient and tangent dimensions differ (a
floating base's quaternion has four numbers but only a three-dimensional angular-velocity
cotangent). `at.Configuration` removes the bookkeeping this would otherwise force on the caller:

```python
config = at.Configuration(model)
config[0] = at.SE3.exp(xi)      # body 0: an se3 (floating) base, xi (batch, 6)
config[1] = angle               # body 1: a revolute joint, angle (batch, 1)
a = at.aba(model, config, v, tau)
a.square().sum().backward()     # xi.grad, angle.grad: ordinary PyTorch
```

`Configuration(model)` reads `model.joint_kinds` once and, per body, automatically treats an
`se3`/`so3`/`se2` joint's block as an `SE3`/`SO3`/`SE2` (so its carrier threads straight back
into whatever `.exp`/`.from_gram_schmidt`/`.compose` produced it) and every other kind as a
plain tensor (ambient and tangent coincide 1:1 for all of them). Bodies are set by index or name
(`config["base"] = ...`); every joint-owning body must be set before `aba`/etc. read it, and
assigning the wrong wrapper for a body's kind (or a plain tensor for a manifold one) raises
`TypeError`. For a model with no `so3`/`se2`/`se3` joint at all, a plain `(batch, nv)` tensor
works directly in place of a `Configuration`.

`Configuration.from_blocks(model, *blocks)` builds the same `q` from whole blocks in coordinate
order instead: each `se3`/`so3`/`se2` joint is an `SE3`/`SO3`/`SE2` of its own, and each run of
consecutive other joints is one plain tensor of their coordinates. For a floating-base robot whose
other joints all have one coordinate, that is the base and one `(batch, nq - 7)` tensor:

```python
q = at.Configuration.from_blocks(model, base, joints)   # base an at.SE3, joints (batch, nq - 7)
a = at.aba(model, q, v, tau)
base, joints = q.blocks()                               # the same blocks back
```

Gradients reach the blocks exactly as through the per-body form, and the blocks are checked once,
when it is built (a wrong count raises `ValueError`, a wrong wrapper `TypeError`). It is the form
to use in a loop: per body, a G1 `q` is 24 blocks, so assembling it costs a concatenation of 24
tensors and 23 slices in the backward pass; from blocks it is a concatenation of two. `blocks()`
also works on a `Configuration` filled per body, slicing its blocks out of the assembled `q`.

`SO3` (a `(..., 4)` quaternion value plus a `(..., 3)` carrier) and `SE2` (a `(..., 3)`
`(angle, translation[2])` value plus a `(..., 3)` carrier) work exactly like `SE3`, scaled down:
`.exp`, `.from_gram_schmidt`, `.compose`/`@`, `.integrate()`, `.inverse()`, `.act()`, and `log3()`/`se2_log()` (the
SE(3)-style `log(p, other=None)` -- `so3`'s own two-rotation residual is named `log3`, not `log`,
since that name is reserved: see the naming note in [Configurations and manifolds](../concepts/configurations.md)). `SO3.from_gram_schmidt(z)` takes
`(..., 6)` raw coordinates `(a,b)` (SE(3)'s decoder with the translation trimmed off);
`SE2.from_gram_schmidt(z)` takes `(..., 4)` raw coordinates `(a,t)` (no second direction vector or
Q-correction is needed in 2D, since SO(2) is abelian).

`threads=` (default `0`, PyTorch's own threads; see "PyTorch's threads" below) selects the underlying `BatchWorkspace`,
cached per `(model, batch size, threads)` the same way the C++/plain-batch API caches its own workspaces.

On the CPU, the dynamics ops read `(batch, dim)` tensors in place, the SIMD algorithms' own layout, with no
transpose or whole-array copy. The backward pass reads the same
tensors, so changing one in place between forward and backward raises PyTorch's usual
"modified by an inplace operation" error.

## PyTorch's threads

By default (`threads=0`), the CPU dynamics ops attach to PyTorch's own OpenMP threads, at the count
`torch.get_num_threads()` gives when the call is made, and start no threads of their own. `torch.set_num_threads(1)`
therefore makes them serial as well.

If they cannot attach, for example because PyTorch was built without OpenMP, they raise one `RuntimeWarning` per process
and use a thread pool of their own. `threads=N` always uses a pool of `N` threads of their own.

**Beware of clashes with a pool of our own.** After a parallel operation, such as summing a loss, PyTorch's threads keep
spinning for a while and compete with the pool, which can slow both down considerably. Setting `OMP_WAIT_POLICY=passive`
before Python starts removes most of this, but it can slow a network in the same loop.

## Nonlinear effects, Coriolis and centroidal dynamics

These are differentiable in reverse and forward mode through the closed forms, on CPU and CUDA tensors, for a plain
tensor `q` or a `Configuration`, using each robot's own parameters with a `workspace` that has them:

```python
h = at.nonlinear_effects(model, q, v)                         # (batch, nv), rnea at a = 0
g = at.generalized_gravity(model, q)                          # (batch, nv), rnea at v = a = 0
V = at.potential_energy(model, q)                             # (batch,)
T = at.kinetic_energy(model, q, v)                            # (batch,), 1/2 v^T M v
C = at.coriolis_matrix(model, q, v)                           # (batch, nv, nv)
y = at.coriolis_matvec(model, q, v, x)                        # (batch, nv), C x without forming C
y = at.coriolis_transpose_matvec(model, q, v, x)              # C^T x
hg = at.centroidal_momentum(model, q, v)                      # (batch, 6), angular first
dhg = at.centroidal_momentum_time_variation(model, q, v, a)   # (batch, 6), no gravity
Ag = at.centroidal_map(model, q)                              # (batch, 6, nv)
Ag, Ig, hg = at.centroidal_map(model, q, v)                   # with the (batch, 6, 6) inertia at the COM, one node
hx = at.centroidal_map_matvec(model, q, x)                    # (batch, 6)
y = at.centroidal_map_transpose_matvec(model, q, f)           # (batch, nv)
dAg = at.centroidal_map_time_variation(model, q, v)           # (batch, 6, nv)
hx = at.centroidal_map_time_variation_matvec(model, q, v, x)  # (batch, 6)
y = at.centroidal_map_time_variation_transpose_matvec(model, q, v, f)  # (batch, nv)
```

The products cost one or two passes over the tree, derivatives included. The derivatives of the dense
`coriolis_matrix`, `centroidal_map` and `centroidal_map_time_variation` cost one forward and one backward pass in either
mode, more than a product's but not one per column, so a loss that only needs `C x` or `A_G x` is still cheaper through
the product.

## Contacts

`at.rnea` and `at.aba` take `contacts=` (an `articulus.ContactSet`) and `contact_forces=`, a `(batch, force_dimension)`
tensor, and are differentiable in the forces as in `q`, `v` and `a` or `tau`, in reverse and forward mode, on CPU and
CUDA:

```python
forces = torch.zeros(batch, contacts.force_dimension, requires_grad=True)
tau = at.rnea(model, q, v, a, contacts=contacts, contact_forces=forces)       # M a + h - Jc^T lambda
a = at.aba(model, q, v, tau, contacts=contacts, contact_forces=forces)
r = at.contact_acceleration(model, contacts, q, v, a)                         # (batch, force_dimension)
y = at.contact_jacobian_transpose_matvec(model, contacts, q, forces)           # (batch, nv), Jc^T lambda
w = torch.zeros(batch, model.num_bodies, 6, requires_grad=True)               # body-local wrenches
a = at.aba(model, q, v, tau, external_forces=w)                               # tau + sum J_i^T w_i
```

`external_forces=` (`(batch, num_bodies, 6)`, moment then force in each body's frame) is taken by `at.aba`, `at.rnea`,
`at.nonlinear_effects`, `at.constrained_aba`, `at.step` and `at.constrained_step`, alone or with contacts, and is
differentiable in both modes on CPU and CUDA (one node; its cotangent is one pass over the tree).

On CUDA the contact calls run on cached batches of their own, one per set; a `workspace=` of your own gets the set for
the call only.

## Constrained dynamics

`at.constrained_aba` returns `(a, lambda)` and `at.impulse_dynamics` returns `(v_plus, impulse)`, differentiable in
`q`, `v` and `tau` through the converged solve, in reverse and forward mode, on CPU and CUDA (with `Configuration`
inputs as the other dynamics); the references are constants. Redundant contacts behave as described under
"Constrained dynamics" above.

```python
a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=settings, references=refs)   # refs (batch, 7 * contacts)
a, lam = at.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam.detach())          # warm start: a constant
v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, restitution=0.2)
```

`lambda_guess` (`impulse_guess`) is a constant: the values and gradients are those of the converged solve. The backward
and forward-mode passes start from the forward's own forces, so their primal needs no refinements.

The solve's status is not returned: use `arti.batch.constrained_aba` (CPU) or `Batch.download_constraint_status` (CUDA)
to check it.

## Simulation steps

`at.step` and `at.constrained_step` are one semi-implicit Euler step each, `v_next = v + dt a` and
`q_next = integrate(q, v_next, dt)`, as one autograd node, on CPU and CUDA, differentiable in reverse and forward mode:

```python
q, v = at.Configuration.from_blocks(model, base, joints), v0
for k in range(steps):
    q, v = at.step(model, q, v, tau[k], dt)                        # q a Configuration again
    base_k, joints_k = q.blocks()
    q, v = at.step(model, q, v, tau[k], dt, external_forces=w[k], contacts=feet, contact_forces=f[k])  # optional
q, v, lam = at.constrained_step(model, contacts, q, v, tau, dt, settings=settings, lambda_guess=lam.detach(),
                                applied=wrenches, applied_forces=w)               # solved contacts, plus tau + J_a^T w
```

`q_next` is a `Configuration` when `q` is one (a `(batch, nv)` tensor for a model without `so3`/`se2`/`se3` joints),
ready for the next step or any other op; `blocks()` gives its blocks. `dt` is a constant; the given, applied and
external forces are differentiable, and `constrained_step` is differentiable through the converged solve as `constrained_aba`.
On the CPU a step costs one node instead of the `aba`, `SE3.integrate` and update nodes it replaces (see "Cost of
`articulus.torch`" below); a loop of `at.step` or `at.constrained_step` captures in `at.cuda_graph`, backward passes included.

## Configuration operations

`at.integrate(model, q, v, dt)`, `at.difference(model, q0, q1)` and `at.interpolate(model, q0, q1, alpha)` are the
configuration operations as single autograd nodes, on CPU and CUDA tensors, differentiable in reverse and forward
mode and under `torch.compile`: the update of a custom integrator, and the residual of an IK or trajectory cost.

```python
q_next = at.integrate(model, q, v, dt)                  # q Exp(v dt), a Configuration when q is one
r = at.difference(model, q_goal, q)                     # (batch, nv), integrate(q_goal, r, 1) = q
loss = (r ** 2).sum()                                   # gradients reach q (or its blocks)
q_mid = at.interpolate(model, q0, q1, torch.tensor(0.3, requires_grad=True))
```

`q`, `q0` and `q1` are `Configuration`s (or `(batch, nq)` tensors for a model without `so3`/`se2`/`se3` joints) and
the configurations returned are of the same kind, as for `at.step`. `dt` is a constant; `alpha` is a float or a 0-dim
tensor, differentiable. `difference` jumps where a joint's relative rotation reaches $\pi$ (a squared-norm cost
is continuous there, not differentiable), so keep residual costs away from it, for example by measuring from a nearby
goal.

## Frames and the center of mass

`at.frame_pose`, `at.frame_placement`, `at.frame_velocity`, `at.frame_acceleration`, `at.frame_kinematics`,
`at.frame_jacobian`, `at.body_jacobian`, `at.center_of_mass` and `at.center_of_mass_jacobian` make kinematics differentiable, on CPU and CUDA tensors, for a plain tensor `q` or a `Configuration`:

```python
frames = [model.frame_index("FL_foot"), model.frame_index("FR_foot")]

rotation, position = at.frame_placement(model, q, frames)     # (batch, 2, 3, 3), (batch, 2, 3)
pose = at.frame_pose(model, q, frames)                        # an SE3, (batch, 2, 7)
velocity = at.frame_velocity(model, q, v, frames, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)  # (batch, 2, 6)
acceleration = at.frame_acceleration(model, q, v, a, frames)  # (batch, 2, 6), without gravity
pose, velocity, acceleration = at.frame_kinematics(model, q, v, a, frames, reference=arti.ReferenceFrame.WORLD)  # one pass; reference= sets velocity and acceleration
jacobian = at.frame_jacobian(model, q, frame)                 # (batch, 6, nv), one frame
com = at.center_of_mass(model, q)                             # (batch, 3)
com, vcom, acom = at.center_of_mass(model, q, v, a)           # with its velocity and acceleration, one node
body = at.body_jacobian(model, q, body_index)                 # (batch, 6, nv), in the body's axes
jacobian_com = at.center_of_mass_jacobian(model, q)           # (batch, 3, nv)
```

One frame index instead of a list drops the frame axis. Several frames in one call share one pass over the tree, so ask
for them together. Motions are angular first, in the frame's own axes unless `reference` says otherwise (`arti.ReferenceFrame`); the
linear part of `frame_acceleration` is the spatial one, so the classical acceleration of the frame's origin adds
`angular velocity x linear velocity`. `frame_placement` returns plain tensors, which is the simplest choice for a
position or orientation loss. `threads=`,
`threads_per_block=` and `workspace=` are as for the dynamics.

Gradients are analytical and never assemble a Jacobian, and only the frames' ancestors are visited. A pose's cotangent is
a local twist, so `q_bar = J^T w` is one pass from the frames to the root. `frame_jacobian` itself differentiates through
the closed form `dJ_k = -[xi, J_k]`, with `xi` the twist of the frame relative to the joint of column `k`, which needs no
second-order tensor. With `reference=LOCAL_WORLD_ALIGNED` or `WORLD` it is still one autograd node: the forward is the
native Jacobian in that frame, and its derivatives add the placement's (whose tangent is the frame's twist `J dq`) to
the local Jacobian's. Frame velocities and accelerations in a reference work the same way: the native call returns
them expressed, and their derivatives combine the local motions' with the placement's. `body_jacobian` is the same with the body as the target; it is in the body's own axes, so for another
`reference` add a frame on the body and use `frame_jacobian`. `center_of_mass_jacobian` also needs no such tensor: its tangent is the Jacobian's time derivative at `v = dq`, and
its gradient is one pass from the root and one back.

## Forward mode

`aba`, `rnea`, `mass_matvec`, `inverse_mass_matvec`, the frame operations, `body_jacobian`, `center_of_mass` and `center_of_mass_jacobian` also run through `torch.autograd.forward_ad`, which calls the same closed-form JVPs as C++, not automatic differentiation of the
computation:

```python
import torch.autograd.forward_ad as fwad
with fwad.dual_level():
    a, da = fwad.unpack_dual(at.aba(model, fwad.make_dual(q, dq), v, tau))
```

The `SE3`, `SO3` and `SE2` operations and `Configuration` work too. `torch.func` transformations such as
`torch.func.jvp` are not supported, and neither is forward mode inside `torch.compile` (see "`torch.compile`" below).

## Different parameters per robot

For domain randomization, make a workspace of your own, upload to it, and pass it to the dynamics ops. These uploads
take the batch first, like the rest of this module:

```python
ws = at.make_workspace(model, batch_size, device=device)   # threads=, threads_per_block= as for the ops
                                                           # (threads=0 fixes today's PyTorch thread count)

at.upload_inertias(ws, mass, com, inertia_com)             # (batch, num_bodies), (batch, num_bodies, 3),
                                                           # (batch, num_bodies, 3, 3)
at.upload_gravity(ws, gravity)                             # (batch, 3)
at.upload_armature(ws, armature)                           # (batch, nv)
at.upload_damping(ws, damping)                             # (batch, nv)
at.upload_friction(ws, friction, velocity_scale)           # (batch, nv), (batch, nv)

a = at.aba(model, q, v, tau, workspace=ws)                 # rnea, mass_matvec, inverse_mass_matvec too
a.sum().backward()

at.upload_gravity(ws, gravity[robots], robots=robots)      # reset some robots; the others keep their values
ws.clear_parameter_overrides()
```

The parameters are constants: no gradient flows to them. On a CUDA workspace, CUDA tensors stay on the device: the
upload is enqueued on the current stream with no host round trip and no synchronization (it captures in
`at.cuda_graph`, and `robots` may be a CUDA tensor too), so domain randomization can redraw the parameters on the GPU
at every reset, or every step. Those values are not checked, like any other CUDA input. Host values (NumPy arrays,
CPU tensors) into a CUDA workspace are checked and uploaded, the explicit transfer; a CPU workspace takes host values
only, and CUDA ones raise `ValueError` rather than being copied back. A workspace serves one model, batch size and backend, and any other use raises an error; with `workspace=`, the call's
`threads` and `threads_per_block` are ignored. Calls without `workspace=` keep using the model's own values.

**Run `backward` before uploading.** A workspace holds only the current parameters, so a graph built before an upload
can no longer be differentiated with the values it used. Its `backward` raises `RuntimeError` instead of returning
wrong gradients. In backpropagation through time, that means keeping a rollout's parameters fixed until its `backward`:
a robot that finishes early gets its new parameters with the next rollout.

Values that are the same for all robots belong on the model (`model.with_damping(...)` and so on), which needs no
workspace of your own and has no per-robot cost.

## CUDA

Each of the four dynamics ops also has a CUDA path: pass CUDA tensors for every argument and the
call stays entirely device-resident -- uploaded, computed and downloaded without ever leaving
device memory -- instead of `articulus.torch`'s CPU path, which round-trips every call through
numpy. The dispatch is automatic and the call signature is identical:

```python
a_cpu = at.aba(model, q, v, tau)                          # CPU tensors -> the CPU path
a_cuda = at.aba(model, q.cuda(), v.cuda(), tau.cuda())     # CUDA tensors -> the CUDA path
```

Every argument must be on the same device (all CPU, or all CUDA on the same device index) --
mixing raises `ValueError`. `threads_per_block=` (default `0`, occupancy-based, matching
`cu.Batch`'s own constructor default) is the CUDA counterpart of `threads=`; each only affects
its own backend.

The CUDA path's correctness contract is the same one any custom CUDA PyTorch op follows: every
call is enqueued on PyTorch's own *current* CUDA stream (`torch.cuda.current_stream()`) at the
time it is made, so it is only guaranteed correctly ordered against other work on *that* stream.
Mixing streams without synchronizing first (e.g. consuming a result on a different stream than
the one that produced it, with no `wait_stream`/`synchronize()` in between) is a general CUDA
hazard, not something this layer -- or any CUDA code -- papers over. The ordinary pattern of
always working through PyTorch's own ambient current stream (never switching streams mid
computation) never hits this.

Every op runs on the device of its arguments, which must all be on one device: a `Configuration` built from
CUDA blocks (`at.SE3.exp` of a CUDA tensor, CUDA joint tensors) runs on CUDA with CUDA `v`/`tau`/`x`, one built
on the CPU runs on the CPU. Nothing is moved between the CPU and CUDA implicitly -- a call with arguments on
several devices, or a `Configuration` with blocks on several, raises `ValueError` -- so every transfer is one
you wrote. `.to(...)` (`Tensor.to`'s arguments: a device, a dtype, or both) moves a `Configuration` or an
`SE3`/`SO3`/`SE2`, differentiably, and `.device` reads where one is:

```python
config = at.Configuration(model)
config[0] = at.SE3.exp(xi.cuda())    # SE3.exp has a CUDA path too -- see "SE3"/"SO3"/"SE2" above
config[1] = angle.cuda()
a = at.aba(model, config, v.cuda(), tau.cuda())    # all on CUDA: nothing goes through the host
a.square().sum().backward()                        # xi.grad, angle.grad: ordinary PyTorch, on CUDA

cpu_config = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)   # CPU blocks
at.aba(model, cpu_config, v.cuda(), tau.cuda())    # ValueError: q on cpu, v and tau on cuda:0
at.aba(model, cpu_config.to("cuda"), v.cuda(), tau.cuda())   # an explicit copy; gradients reach xi
```

A plain tensor `q` for a model that needs a `Configuration` raises `TypeError` on any device. The CUDA
calls themselves never go through the host (`python/tests/test_device_residency.py` checks every op and
every tensor binding with the CUDA profiler), and neither do the per-robot parameter uploads of CUDA tensors
(`at.upload_inertias` and the others, below).

## `out=`

Every op that returns tensors takes `out=`, PyTorch's convention: a tensor of the result's shape, dtype and device, or
a tuple with an entry per output (`None` for one to allocate), which the op writes into and returns:

```python
a = torch.empty(batch, model.nv, dtype=torch.float64, device="cuda")
with torch.no_grad():
    for _ in range(steps):
        at.aba(model, q, v, tau, out=a)        # the same tensor every step
        v += dt * a
```

As in PyTorch, an op given `out=` is not differentiated: it refuses arguments that require grad while grad mode is on
(call it under `torch.no_grad()`, or on detached tensors), since autograd may still need an earlier result the next
call would overwrite. On CUDA, `aba`, `rnea`, `mass_matvec`, `inverse_mass_matvec` and the single-output products
(`nonlinear_effects`, `generalized_gravity`, `coriolis_matvec`, `coriolis_transpose_matvec`, `centroidal_momentum`,
`centroidal_map_matvec` and the other matrix-vector products) write straight into
`out`, with no allocation at all, for a plain-tensor `q`; with an `at.Configuration`, assembling `q` from its blocks
still allocates `q`'s value and carrier. The other ops, and the CPU path, compute the result and copy it into `out`.
`frame_pose` and `frame_kinematics`, which return poses, take no `out=`. For a differentiated loop, the tool is the
next section's `at.cuda_graph`, not `out=`.

## CUDA graphs

On the GPU, a loop of small calls -- a rollout of a few hundred robots, a BPTT step, an IK solve
-- costs what launching its kernels costs, not what running them does: each call's Python,
autograd and launch overhead is paid on the host, step after step. `at.cuda_graph` captures such
a function once as a CUDA graph; each later call copies its arguments into the graph's own inputs
and replays every kernel with none of that overhead:

```python
def rollout(base, joints, v):                 # base an at.SE3, joints and v CUDA tensors
    for _ in range(100):
        config = at.Configuration.from_blocks(model, base, joints)
        v = v + dt * at.aba(model, config, v, tau)
        base = base.integrate(dt * v[:, :6])
        joints = joints + dt * v[:, 6:]
    return base, joints, v

graphed = at.cuda_graph(rollout, base, joints, v)   # warm-up and capture, once
base_T, joints_T, v_T = graphed(base, joints, v)    # replay; any new arguments of the same shapes
```

The arguments may be tensors, `SE3`/`SO3`/`SE2` poses, and tuples, lists and dicts of these, all
on CUDA; anything else is a constant fixed at capture. Everything the function does is captured,
a `torch.autograd.grad` inside it included, so a whole training step can be one graph; the graph
has no autograd connection to its arguments, and its outputs are the graph's own tensors,
overwritten by the next call (`.clone()` what must outlive it). The function must launch the same
kernels on every call: no data-dependent Python control flow and no host transfers or
synchronizations inside it (`.item()`, `.cpu()`, CPU tensors; `torch.linalg.solve` synchronizes to
check for singular matrices -- use `torch.linalg.solve_ex` -- and cannot be captured at all for
1-3 matrices). The dynamics, frame kinematics and Jacobians, `Configuration`, the SE3/SO3/SE2
maps, `constrained_aba`, `impulse_dynamics` and the steps capture, backward passes included. A
failed capture can leave the CUDA context unusable, so fix it and restart the process.

The gain is largest at small batches, where the kernels are short: on an RTX 3080 in float32, a
100-step G1 rollout of one robot takes 31 ms eagerly and 11 ms as a graph, and 20 iterations of
differentiable IK with their backward pass 80 ms and 13 ms; at 4096 robots the kernels dominate
and the two are within a few percent. `examples/python/19_pytorch_cuda_graphs.py` checks a rollout,
a BPTT step and inverse dynamics against their eager runs (bit-identical) and times both.

## `torch.compile`

Every op of `articulus.torch` -- the SE3/SO3/SE2 maps, `Configuration`, the dynamics, frames and Jacobians, the
centroidal quantities, contacts, the constrained solves and the steps -- traces into `torch.compile(fn, fullgraph=True)`
with no graph break, on the CPU and on CUDA, and gives the eager values and gradients:

```python
@torch.compile(fullgraph=True)
def loss(xi, joints, v, taus):
    base = at.SE3.exp(xi)
    for k in range(taus.shape[0]):
        q, v = at.step(model, at.Configuration.from_blocks(model, base, joints), v, taus[k], dt)
        base, joints = q.blocks()
    return at.log6(base).square().sum() + v.square().sum()

loss(xi, joints, v, taus).backward()      # the backward pass is compiled too
```

While compiling, each native call is an op of the `articulus` library (`torch.ops.articulus.*`) with a declared output
shape; eager calls run the same code directly, so eager mode keeps its own speed. Notes:

- Reverse mode only: forward mode (`torch.autograd.forward_ad`) inside a compiled function raises PyTorch's "Attempted to
  wrap a dual tensor input"; use it eagerly.
- `out=` works; the result is copied into it.
- A compiled function recompiles for each model, contact set and workspace it is called with (Dynamo guards on them),
  and once more for a second batch size, after which the batch dimension is dynamic.
- Parameters uploaded to a workspace between a compiled forward pass and its backward raise, as in eager mode.
- Inductor on CUDA needs Triton; without it, `backend="aot_eager"` and `backend="cudagraphs"` compile the same graphs.

A 20-step BPTT rollout with `at.step` (Go2 with a floating base, float64), forward and backward: on the CPU, one thread,
3.95 ms eagerly and 2.08 ms compiled with Inductor for one robot, 9.3 ms and 6.7 ms for 64. On CUDA (an RTX 3080) the
kernels dominate the same loop in float64: eager, `at.cuda_graph` and `torch.compile` (`aot_eager` and `cudagraphs`) are
within a few percent of each other, about 20 ms for one robot and 27 ms for 1024.

See `examples/python/18_pytorch_randomized_reaching.py` for backpropagation through time on randomized robots, with
frames, forward mode and a floating base, and `examples/python/17_pytorch_cuda_dynamics.py` for a worked example (correctness against the
CPU path, `torch.autograd.gradcheck` on CUDA tensors, and a CPU-vs-CUDA timing comparison at a
large batch size).

**If a script prints `nanobind: leaked ... instances!` on exit** after using `articulus.torch`
(or `articulus.batch`/`articulus.cuda` directly) at module/script scope, it is not a real memory
leak: a `Model`/`Workspace`/`Batch` kept alive only by a script's top-level globals (e.g.
`model = arti.Model()` written directly in the script body) survives until CPython's interpreter
shutdown, whose module-teardown order is not guaranteed -- nanobind's own per-module leak check
can then see live objects it expected to already be gone. Wrapping the script body in a function
fixes it, because every local then drops to zero refcount the moment the function returns, while
the extension modules are still fully alive to process destruction normally; follow with a
`gc.collect()` to also sweep up anything held only via a reference cycle (an autograd graph
referencing its own saved context, for instance):

```python
def main():
    model = arti.Model()
    ...                      # build/run everything in here, not at module scope
    return exit_code

status = main()
gc.collect()
sys.exit(status)
```

This is why every example under `examples/python/` that uses the dynamics (e.g.
`16_pytorch_policy_training.py`) is structured this way. It never comes up inside `pytest` (or
any caller that already keeps these objects as function locals), since each test function's
locals go out of scope the same way at the end of the function.

## Cost of `articulus.torch`

Each `articulus.torch` op is a custom `torch.autograd.Function`, and on the CPU at small batches
the cost of a differentiated loop is PyTorch's per node, not the dynamics. Measured on the
i7-10700K (PyTorch 2.14, one G1 robot, float64, one thread): `aba` itself takes 9 µs forward and
17 µs for its VJP, while `at.aba` costs about 45 µs forward and 170 µs forward plus backward,
including the 31-40 µs that `torch.autograd.grad` costs on any graph, a single `x * 2` included.
The SE(3) maps are below a microsecond natively and 13-17 µs forward each through autograd.
So, in a loop:

- build `q` with `Configuration.from_blocks` (above), not per body: one concatenation of two
  tensors instead of 24, and no slices in the backward pass;
- integrate a floating base with `base.integrate(dt * v[:, :6])`, one node, rather than
  `base @ SE3.exp(dt * v[:, :6])`, two; or take the whole step with `at.step`, one node for the
  dynamics, the velocity update and the integration;
- differentiate the whole loop at once (one `torch.autograd.grad` over the rollout), so its fixed
  cost is paid once.

Together these halve a BPTT step on G1 (forward dynamics, semi-implicit Euler and a tracking
loss: 640 µs per step per-body with `@`, about 320 µs with both), and `at.step` takes it to about
210 µs, against about 50 µs for the same loop written on `articulus.batch` with the VJPs called by
hand. What remains is about 130 µs for the step's own node (forward and backward) and the loop's
glue: each small op of the loss and the torques costs 5-15 µs through autograd. At large batches, or on
CUDA (with `at.cuda_graph`, above), the per-node cost no longer dominates.
