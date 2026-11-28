# ML pipelines

Articulus is built for the inner loop of learning and optimization: many robots, differentiated with
respect to their state and controls, on the CPU or the GPU, inside PyTorch. This page puts together the
pieces that matter for that use; the [PyTorch guide](../guides/pytorch.md) has the details.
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
  `model.with_gravity(...)`, `with_armature`, `with_damping`, `with_friction`, `with_inertia`. They
  cost nothing per robot.
- **Per-robot** values (domain randomization) are uploaded to a workspace: masses, centers of mass and
  inertias, gravity, armature, damping and friction, for every robot or for a subset being reset. On
  CUDA the upload stays on the device and can be captured in a CUDA graph, so the parameters can be
  redrawn on the GPU at every reset:

```python
ws = at.make_workspace(model, batch_size, device="cuda")
at.upload_inertias(ws, mass, com, inertia_com)       # (batch, bodies), (batch, bodies, 3), (batch, bodies, 3, 3)
at.upload_gravity(ws, gravity)                       # (batch, 3)
a = at.aba(model, q, v, tau, workspace=ws)
```

The parameters are constants: gradients flow to the state and the controls, not to the parameters.
[Per-robot parameters](../benchmarks/parameters.md) measures what they cost on each backend.

## Removing the overhead

At small batches, a training step is dominated by PyTorch's and CUDA's per-call costs, not by the
dynamics. Three tools remove them:

- **`at.step`** takes a whole simulation step (dynamics, velocity update, integration) as one autograd
  node instead of several.
- **`at.cuda_graph`** captures a function (a rollout, a whole BPTT step with `torch.autograd.grad`
  inside) once and replays it without Python, autograd or launch overhead
  ([CUDA graphs](../guides/pytorch.md#cuda-graphs)).
- **`torch.compile`** traces every operation with `fullgraph=True`, without graph breaks, the backward
  pass included ([torch.compile](../guides/torch-compile.md)).

[Cost of `articulus.torch`](../guides/pytorch.md#cost-of-articulustorch) has the measurements.

## Without PyTorch

The same VJPs are callable directly, from C++ or NumPy, for frameworks that bring their own autodiff
(JAX, a custom optimizer, a C++ trajectory optimizer): compute the forward pass, then call the `_vjp`
function with the cotangent your framework hands you. On batches, `articulus.batch` (CPU) and
`articulus.cuda` (GPU) take `(batch, dims)` arrays.

## Examples

- [15: SE(3) poses](../examples/15_pytorch_se3.md): fit poses with Adam on manifold residuals.
- [16: policy training](../examples/16_pytorch_policy_training.md): train a policy through an unrolled
  rollout.
- [17: CUDA dynamics](../examples/17_pytorch_cuda_dynamics.md): the same ops on CUDA tensors.
- [18: randomized reaching](../examples/18_pytorch_randomized_reaching.md): backpropagation through
  time with per-robot parameters.
- [19: CUDA graphs](../examples/19_pytorch_cuda_graphs.md): rollouts and training steps captured as
  graphs.
