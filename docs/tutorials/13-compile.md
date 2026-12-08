# 13. Compiling with `torch.compile`

A training loop around robot dynamics mixes Articulus calls with ordinary PyTorch code: the policy, the
integration, the loss. `torch.compile` turns the whole function, forward and backward, into one compiled
graph. Every `articulus.torch` op traces into it without a graph break, so the Articulus calls stay native
while PyTorch compiles everything around them.

Like [lesson 9](09-pytorch.md), this lesson uses the Panda arm, whose configuration is a plain tensor. It
needs PyTorch 2 (`pip install torch`).

Full runnable program (run from the repository root):
[`13_compile.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/13_compile.py).
The code blocks below run continuously when copied in order.

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:setup"
    ```

## Compile a function

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:function"
    ```

- **`fullgraph=True`** makes compilation fail on a graph break instead of silently splitting the function.
  With Articulus ops it never breaks.
- **Nothing else changes:** the compiled function takes and returns the same tensors.

## Same values, same gradients

The first call compiles the forward pass, and the first `backward` the backward pass. After that, the
compiled function gives what the eager one gives:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:same"
    ```

`torch._dynamo.explain` shows how PyTorch sees the function: one graph, and no break.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:explain"
    ```

## Train with it

The compiled function is used like the eager one. Lesson 9's training loop, compiled, reaches the same
loss:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:train"
    ```

```text
loss after training: 2.61e-03
```

## How much faster

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:timing"
    ```

```text
eager 7.55 ms, compiled 4.61 ms per forward and backward
```

- **What is faster:** the PyTorch code around the Articulus calls, and the autograd bookkeeping between
  them. The Articulus kernels themselves were native already.
- **The gain is largest** when the loop has many small ops per step: small batches, long rollouts, a policy
  network. At large batches the dynamics dominate, and compiled and eager come close.
- **Compiling takes seconds.** It pays off in a loop called many times, not in a one-off call.
- **Fused steps leave less to compile.** `at.step` does ABA, the velocity update and the integration as one
  native call; in eager mode it is the fast way to write a plain simulation step. Compile when the loop has
  PyTorch code of its own between the Articulus calls, as here.

## Batch sizes and recompilation

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:shapes"
    ```

- **A second batch size** compiles the function once more, with the batch dimension dynamic. Any further
  batch size reuses that.
- **A different model, contact set or workspace** also recompiles: PyTorch guards on them.

## On the GPU

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_compile.py:cuda"
    ```

- **Inductor,** the default backend, needs Triton to generate CUDA code.
- **Without Triton,** `backend="aot_eager"` compiles the same graph without generating kernels, and
  `backend="cudagraphs"` also replays it as a CUDA graph.

## Next

- [Compiling with `torch.compile`](../guides/torch-compile.md) in the guides: how it works, backends,
  recompilation, debugging, and what is not supported.
- [Example 11](../examples/11_pytorch_compile_and_cuda_graphs.md): a compiled / CUDA-graphed rollout of a floating-base robot, timed against
  eager mode, `at.step` and CUDA backends.

## Where to go from here

You have seen the whole library at a glance. From here:

- [Guides](../guides/index.md): each topic, with C++ and Python side by side.
- [Differentiation](../differentiation/index.md): every derivative, and how to use them in learning and
  optimization.
- [Examples](../examples/index.md): twenty-three complete programs, from inverse kinematics to whole-body
  control and policy training. [Example 10](../examples/10_pytorch_domain_randomized_learning.md) trains with
  per-robot parameters.
- [FAQ](../faq.md).
