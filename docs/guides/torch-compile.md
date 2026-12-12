# Compiling with `torch.compile`

Every `articulus.torch` operation traces into `torch.compile(..., fullgraph=True)` with no graph break, on
the CPU and on CUDA, and the compiled function gives the eager values and gradients.
[Tutorial 13](../tutorials/13-compile.md) is a gentler start.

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

## What traces

All of `articulus.torch`, forward and backward:

- the SE(3), SO(3) and SE(2) maps and `Configuration`;
- the dynamics (`aba`, `rnea`, the mass products), with contacts and external forces;
- frames, Jacobians and the center of mass;
- the nonlinear effects, Coriolis and centroidal quantities;
- the constrained solves (`constrained_aba`, `impulse_dynamics`) and the steps (`step`, `constrained_step`);
- the configuration operations (`integrate`, `difference`, `interpolate`);
- the per-robot parameters of a `workspace=`, and `out=`.

`torch._dynamo.explain(function)(*arguments)` shows it: one graph, no break.

## How it works

- **Custom ops.** While compiling, each native call is an op of the `articulus` library
  (`torch.ops.articulus.aba`, `torch.ops.articulus.step`, ...), registered with its output shape, so PyTorch
  can trace through it without running it. Its backward pass is another op.
- **Eager mode is unchanged.** Outside `torch.compile`, the same functions call the native code directly,
  with no op dispatch.
- **What gets faster** is the PyTorch code around the native calls (integration, losses, a policy network)
  and the autograd bookkeeping between them. The native calls run the same kernels either way.
- **`torch.library.opcheck`** passes for every op (`python/tests/test_torch_compile.py`).

## Backends

| Backend | CPU | CUDA |
|---|---|---|
| `"inductor"` (default) | generates C++ for the PyTorch code around the native calls | needs Triton |
| `"aot_eager"` | traces forward and backward, generates no code | works without Triton |
| `"cudagraphs"` | | traces, then replays forward and backward as CUDA graphs |

- **Triton** comes with PyTorch's CUDA wheels on Linux. Without it, Inductor fails on CUDA with
  `TritonMissing`; pick `"aot_eager"` or `"cudagraphs"`.
- **`at.cuda_graph`** is Articulus's own CUDA-graph capture, without `torch.compile`
  ([PyTorch: CUDA graphs](pytorch.md#cuda-graphs)). Use one or the other, not both on the same function.

## Recompilation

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

## Debugging

- **`fullgraph=True`** turns a graph break into an error, with the line that caused it.
- **`TORCH_LOGS=graph_breaks`** lists graph breaks without failing.
- **`torch._dynamo.explain(function)(*arguments)`** gives the number of graphs and breaks, and why.
- **A break in your own code** (a `.item()`, a NumPy call, Python control flow on a tensor's value) is the
  usual cause. Articulus ops do not break the graph.

## What is not supported

- **Forward mode.** `torch.autograd.forward_ad` inside a compiled function raises "Attempted to wrap a dual
  tensor input". Use it eagerly; [forward mode](pytorch.md#forward-mode) works there.
- **Uploading parameters between forward and backward.** As in eager mode, the backward pass raises
  `RuntimeError` rather than return wrong gradients.
- **`out=` does not save the copy.** A compiled call with `out=` computes the result, then copies it into
  `out`.

## How much faster

A 20-step BPTT rollout of Go2 (floating base, float64), forward and backward, on the CPU of the benchmark
machine with PyTorch's default threads ([example 11](../examples/11_pytorch_compile_and_cuda_graphs.md)):

| | 1 robot | 64 robots |
|---|---|---|
| eager, `at.aba` and `at.integrate` | 4.27 ms | 5.29 ms |
| eager, `at.step` | 2.79 ms | 3.65 ms |
| compiled (Inductor), `at.aba` and `at.integrate` | 2.31 ms | 3.28 ms |

- **On the CPU,** compiling removes most of the Python and autograd overhead between the native calls: 1.6
  to 1.9 times faster here, more for smaller batches and longer loops. Writing the loop with `at.step`
  removes most of it too, without compiling.
- **On CUDA,** in float64 the kernels dominate the same loop: eager, `"aot_eager"`, `"cudagraphs"` and
  `at.cuda_graph` are within a few percent of each other. Compiling pays off on CUDA at small batches in
  float32, where the launches dominate.
- **Compiling takes seconds** (about 5 s for this rollout), once per shape and model.

[Example 11](../examples/11_pytorch_compile_and_cuda_graphs.md) measures this on your machine, and checks the compiled values
and gradients against eager mode.
