# 11. PyTorch: `torch.compile` & `at.cuda_graph`

[:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/11_pytorch_compile_and_cuda_graphs.py){ .md-button }

PyTorch only: prints a message and exits 0 if PyTorch is not installed, or if there is no CUDA build or device
for either Articulus or PyTorch. Demonstrates both `at.cuda_graph` (rollout + BPTT capture) and
`torch.compile(..., fullgraph=True)` (zero graph breaks).

## The big picture

Example 17 showed that `articulus.torch`'s CUDA path keeps every call on the device. That does
not make a loop of calls cheap: on the GPU, a rollout of a few robots costs what *launching* its
kernels costs, not what running them does. Every step pays PyTorch's dispatch, the autograd
bookkeeping and one launch per small kernel (the PD law, the SE(3) exponential and product, the
dynamics) on the host, while the GPU waits. `at.cuda_graph` records the whole loop once as a CUDA
graph; replaying it launches every kernel again with none of that host work.

The example builds a floating-base Go2 batch in float32 (what learning pipelines run), captures
three functions, checks each against the same code run eagerly, and times the first both ways.

## Walkthrough

**A rollout.** A PD-controlled, semi-implicit-Euler rollout through `at.Configuration`, the base
integrated on SE(3) with `base @ at.SE3.exp(dt * v[:, :6])`. `at.cuda_graph` takes the function
and example arguments of the shapes it will be called with -- here an `at.SE3` and three tensors:

```python
graphed = at.cuda_graph(rollout, base, joints, v, target)
graph_base, graph_joints, graph_v = graphed(base, joints, v, target)
```

The capture runs the function three times first (a warm-up, on a side stream, which also builds
every workspace and cuBLAS handle the calls need), then records one run. A call copies its
arguments into the graph's own input tensors and replays the recording, so a call with *new*
arguments -- the second check, with a shifted target -- computes with those, not with the
capture's.

**A whole BPTT step.** The loss of an open-loop torque sequence over a 20-step rollout and its
gradient, `torch.autograd.grad` inside the captured function: the backward pass is captured
along with the forward one, so a whole training step is one graph.

```python
def bptt_step(base, joints, v, u):
    u = u.detach().requires_grad_(True)
    ...                                   # the rollout, accumulating the loss
    (grad,) = torch.autograd.grad(loss, u)
    return loss.detach(), grad
```

**RNEA and a frame Jacobian**, and the gradient of a loss on both with respect to the joints,
in one graph.

Each of the three is checked against its eager run, and is bit-identical: the graph replays the
same kernels on the same inputs.

**The timing.** The rollout, eagerly and as a graph. With 16 robots and 100 steps, on an
RTX 3080:

```text
16 robots, 100 steps: eager 50.47 ms, graph 19.39 ms (2.6x)
```

## What to keep in mind

- The outputs are the graph's own tensors, overwritten by the next call: `.clone()` what must
  outlive it. `at.cuda_graph` also accepts `at.Configuration` arguments and preserves `requires_grad` on the
  captured graph's inputs (so `torch.autograd.grad` inside the function can differentiate with respect to
  them directly), while the graph itself has no autograd connection back to the caller's arguments.
- The function must launch the same kernels on every call: no data-dependent Python control
  flow, and no host transfers or synchronizations (`.item()`, `.cpu()`, CPU tensors,
  `torch.linalg.solve`, which checks for singular matrices on the host -- use
  `torch.linalg.solve_ex`).
- A failed capture can leave the CUDA context unusable; fix the function and restart the
  process.
- The gain shrinks with the batch: at thousands of robots the kernels themselves dominate, and
  the graph and eager runs come within a few percent of each other.

## Options

`--robots` (batch size, default 16), `--steps` (rollout length, default 100), `--repetitions`.

## Try it

```sh
python examples/pytorch/11_pytorch_compile_and_cuda_graphs.py --robots 1
python examples/pytorch/11_pytorch_compile_and_cuda_graphs.py --robots 4096
```

The first shows the largest gain, the second how little is left once the GPU is busy.
