# ML pipelines

Articulus is built for the inner loop of learning and optimization: many robots, differentiated with
respect to their state, controls, and physical parameters, on the CPU or the GPU, inside **PyTorch**
(`articulus.torch`) or **JAX** (`articulus.jax`). This page puts together the pieces that matter for
that use; the [PyTorch guide](../guides/pytorch.md) and [JAX guide](../guides/jax.md) have the details.
The [simulation and learning chapter](../mathematics/simulation-and-learning.md) derives the
step products, rollout sensitivities, backward adjoints, and policy chain rule.

## Differentiable operations

`articulus.torch` wraps the batched algorithms as PyTorch operations on `(batch, dims)` tensors:

```python
import articulus.torch as at

a = at.aba(model, q, v, tau)                     # forward dynamics, CPU or CUDA tensors
q_next, v_next = at.step(model, q, v, tau, dt)   # a whole semi-implicit Euler step, one node
loss(a, q_next).backward()                       # gradients from the analytical VJPs
```

- **The backward pass is a VJP**, not a traced graph of the algorithm: `at.aba`'s backward is one call of
  `aba_vjp`, about twice the forward cost, whatever the robot.
- **Floating bases** take `q` as an `at.Configuration`, which gives the quaternion's gradient the right
  shape (a 3-vector in the tangent space), and SE(3) poses as `at.SE3`, with their own differentiable
  operations ([PyTorch: differentiable dynamics](../guides/pytorch.md#differentiable-dynamics-pytorch)).
- **On the GPU** the same calls take CUDA tensors, stay on the device and run on PyTorch's current
  stream.

Every function in the [coverage table](coverage.md) with a PyTorch mark is available this way: dynamics,
frames, Jacobians, the center of mass, centroidal quantities, contacts, constrained dynamics and the
simulation steps.

## Shared and per-robot parameters

Both are fast, and they combine:

- **Shared** values (one robot description for the whole batch) live on the model:
  `model.with_gravity(...)`, `with_armature`, `with_damping`, `with_friction`, `with_inertia`,
  `with_placement`. They cost nothing per robot.
- **Per-robot** values (domain randomization) are uploaded to a workspace: masses, centers of mass and
  inertias, body placements (6D poses or 3D link offsets), gravity, armature, damping and friction, for
  every robot or for a subset being reset. On CUDA the upload stays on the device and can be captured in
  a CUDA graph, so the parameters can be redrawn on the GPU at every reset:

```python
ws = at.make_workspace(model, batch_size, device="cuda")
at.upload_inertias(ws, mass, com, inertia_com)       # (batch, bodies), (batch, bodies, 3), (batch, bodies, 3, 3)
at.upload_placements(ws, link_offsets)               # (batch, bodies, 3) or (batch, bodies, 7) / SE3
at.upload_gravity(ws, gravity)                       # (batch, 3)
a = at.aba(model, q, v, tau, workspace=ws)
```

Workspace-uploaded parameters are treated as constants (gradients flow to state and controls). To
**differentiate through the parameters themselves** (for system identification or hardware co-design),
pass them directly as keyword arguments (`mass`/`com`/`inertia_com` or `inertial_params`, `placements`,
`gravity`, `armature`, `damping`, `friction`) to `at.rnea`, `at.aba`, `at.constrained_aba`,
`at.impulse_dynamics`, `at.step`, or `at.constrained_step` — optionally parameterizing full 10-DoF
inertias through `at.log_cholesky_to_inertial_params` ([Log-Cholesky](../concepts/log-cholesky.md),
[Per-robot parameters](../guides/parameters.md#parameter-differentiation-jvp-vjp)).
[Per-robot parameters](../benchmarks/parameters.md) measures what uploads cost on each backend.

## Removing the overhead

At small batches, a training step is dominated by PyTorch's and CUDA's per-call costs, not by the
dynamics. Three tools remove them:

- **`at.step`** takes a whole simulation step (dynamics, velocity update, integration) as one autograd
  node instead of several.
- **`at.cuda_graph`** captures a function (a rollout, a whole BPTT step with `torch.autograd.grad`
  inside) once and replays it without Python, autograd or launch overhead
  ([CUDA graphs](../guides/pytorch.md#cuda-graphs)).
- **`torch.compile`** traces every operation with `fullgraph=True`, without graph breaks, the backward
  pass included ([PyTorch: `torch.compile`](../guides/pytorch.md#compiling-with-torchcompile)).

[Cost of `articulus.torch`](../guides/pytorch.md#cost-of-articulustorch) has the measurements.

## JAX (`articulus.jax`)

`articulus.jax` exposes the same batched CPU SIMD and CUDA algorithms as native **XLA FFI custom calls**
(`jax.ffi`), composable with `jax.jit`, `jax.vmap`, `jax.jvp`, `jax.vjp`, `jax.grad`, `jax.jacfwd`,
`jax.jacrev`, `jax.lax.scan`, and `jax.checkpoint`:

```python
import jax
import articulus.jax as aj

@jax.jit
def rollout_loss(q0, v0, u_seq, mass):
    def body(carry, u_t):
        q, v = carry
        qn, vn = aj.step(model, q, v, u_t, dt, mass=mass)
        return (qn, vn), (vn ** 2).sum()
    _, costs = jax.lax.scan(body, (q0, v0), u_seq)
    return costs.sum()

grads = jax.grad(rollout_loss, argnums=(2, 3))(q0, v0, u_seq, mass)
```

- **Zero Python loop overhead:** `jax.lax.scan` fuses the rollout and BPTT backward pass inside XLA,
  dispatching directly to Articulus's CPU SIMD kernels or CUDA kernels on XLA's CUDA stream.
- **Multi-tangent `jacfwd`:** `jax.jacfwd` automatically lowers to Articulus's multi-tangent
  `TangentGroup` kernels, computing the forward pass once for all tangent columns.
- **Pure functional parameters:** per-robot masses, inertias, placements, gravity, armature, damping,
  and friction are passed as keyword arguments (e.g. `mass=`, `inertial_params=`, `gravity=`) — vmappable
  for domain randomization and differentiable for system identification.
- **Floating bases & Lie groups:** `aj.Configuration`, `aj.SE3`, `aj.SO3`, and `aj.SE2` are registered
  JAX PyTrees carrying intrinsic tangent carriers.

See the [JAX guide](../guides/jax.md) for the full API, threading/sharding, and CUDA command-buffer notes.

## Without PyTorch or JAX

The same VJPs are callable directly, from C++ or NumPy, for custom optimizers or frameworks that bring
their own autodiff: compute the forward pass, then call the `_vjp` function with the cotangent your
framework hands you. On batches, `articulus.batch` (CPU) and `articulus.cuda` (GPU) take `(batch, dims)`
arrays, and support `keep_factors=True` / `factors=` (and `AbaFactors` / `ConstrainedAbaFactors` in C++)
to reuse the forward ABA factorization in the reverse pass.

## Examples

- [06: JVP Gauss–Newton through contacts](../examples/06_jvp_gauss_newton_contacts.md): constant-memory forward-mode LM controller tuning.
- [07: VJP contact policy + friction cones](../examples/07_vjp_contact_policy_friction.md): BPTT through rigid contacts with exact $\bar{\boldsymbol{\lambda}}_t$.
- [10: domain-randomized learning](../examples/10_pytorch_domain_randomized_learning.md): backpropagation through time with per-robot parameters and manifold configurations.
- [11: `torch.compile` & `at.cuda_graph`](../examples/11_pytorch_compile_and_cuda_graphs.md): rollouts and training steps captured as CUDA graphs or compiled with zero graph breaks.
