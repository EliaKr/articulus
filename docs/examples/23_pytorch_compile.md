# 23. PyTorch: `torch.compile`

[:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/23_pytorch_compile.py){ .md-button }

Python only: PyTorch is a Python library. The example prints a message and exits successfully without it.

## The big picture

Backpropagation through time of a Go2 whose base is an SE(3) pose: 20 steps of forward dynamics, a velocity
update and the integration on the configuration manifold, through an `at.Configuration`, with a loss on
the final base pose and velocity. The example compiles that function, forward and backward, and checks:

- it traces into **one graph with no graph break**;
- the compiled values and gradients are the **eager ones**, on the CPU and on CUDA;
- a second batch size **compiles once more**, and a third reuses the dynamic graph;
- **eager `at.step`** gives the same values and gradients as `at.aba` and `at.integrate`.

It then times eager mode, eager `at.step`, and the compiled function on the CPU, and the CUDA backends.

## Walkthrough

The function mixes native calls with PyTorch code between them, which is what compiling speeds up:

```python
def rollout_loss(xi, joints, v, taus):
    q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
    for k in range(taus.shape[0]):
        a = at.aba(model, q, v, taus[k])
        v = v + dt * a                                       # semi-implicit Euler: the velocity first,
        q = at.integrate(model, q, v, dt)                    # then the configuration, on SE(3) for the base
    base, joints = q.blocks()
    return at.log6(base).square().sum() + v.square().sum()

compiled = torch.compile(rollout_loss, fullgraph=True)
```

`torch._dynamo.explain` counts the graphs and breaks, and PyTorch's `unique_graphs` counter shows the
recompilation for the second batch size.

On CUDA, Inductor needs Triton. Without it, the example compiles with `"aot_eager"` (the same graph, no
generated code) and `"cudagraphs"` (the graph replayed as CUDA graphs).

## What to keep in mind

- **`at.step` is the fast way in eager mode.** It does ABA, the velocity update and the integration as one
  native call and one autograd node, which removes most of what compiling removes:

    ```text
    1 robot: eager 4.27 ms, eager at.step 2.79 ms, compiled (Inductor) 2.31 ms
    ```

    Compile when the loop has PyTorch code of its own between the Articulus calls.
- **Compiling takes seconds,** once per batch-size class and model. It pays off in a training loop.
- **On CUDA in float64,** the kernels dominate this loop, and every backend is within a few percent of eager.
- **Forward mode does not compile;** use it eagerly.

See [Compiling with `torch.compile`](../guides/torch-compile.md).

## Options

`--robot go2|a1`, `--robots N` (default 64), `--steps N` (rollout length, default 20), `--repetitions N`.

## Try it

```sh
python 23_pytorch_compile.py --robots 1
python 23_pytorch_compile.py --steps 100
```
