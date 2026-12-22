# 9. Train with PyTorch

`articulus.torch` turns the batched algorithms into ordinary differentiable PyTorch operations, on CPU
and CUDA tensors. Their gradients come from the analytical VJPs of [tutorial 6](06-jvp-vjp.md), not from
tracing the algorithm in PyTorch, so a backward pass costs about as much as the forward one.

PyTorch is not a dependency of Articulus: install it separately (`pip install torch`).

Full runnable program (run from the repository root):
[`09_pytorch.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/09_pytorch.py).

## Dynamics as a tensor operation

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/09_pytorch.py:aba"
    ```

The tensors are `(batch, dims)`, like every batch in Articulus. This tutorial uses the Panda arm because
its configuration is a plain vector; for a floating base, the quaternion needs a wrapper,
`at.Configuration`, that gives its gradient the right shape ([PyTorch guide](../guides/pytorch.md)).

## Training through a rollout

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/10_dr_learning.mp4" type="video/mp4">
</video>

*From [Example 10 — Domain-randomized learning](../examples/10_pytorch_domain_randomized_learning.md): batched BPTT reaching on Panda in PyTorch.*

Because `at.aba` is differentiable, a whole simulated rollout is too. Here Adam learns, for 64 arms at
once, the constant torques that bring each arm to its own target in half a second:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/09_pytorch.py:rollout"
    ```

```text
loss after training: 2.61e-03
```

The same pattern trains a neural-network policy: replace the constant `tau` by the output of an
`nn.Module` evaluated at each step ([example 07](../examples/07_vjp_contact_policy_friction.md)).

## On the GPU

The same functions take CUDA tensors and stay on the device, on PyTorch's current stream:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/09_pytorch.py:cuda"
    ```

### Avoiding copies

On the GPU the data should cross between host and device as rarely as possible, and should not be copied
between GPU buffers either.

**Host and device.**

- `articulus.torch` never moves data between the CPU and the GPU on its own. All the arguments of a call
  must be on one device; CPU tensors run the CPU path, and mixing devices raises `ValueError`.
- Create tensors on the device (`torch.zeros(..., device="cuda")`), or move them once, before the loop.
- `.cpu()`, `.item()`, `float(...)` and `print` of a CUDA tensor copy to the host and wait for the GPU.
  Keep them out of the loop.
- Per-robot parameters from CUDA tensors (`at.upload_inertias` and the others) are uploaded without the
  host too.

**Device to device.**

- `at.aba`, `at.rnea` and their JVPs and VJPs read their input tensors in place and write their outputs
  straight into the result tensors.
- The other ops copy their inputs into a batch cached per model and batch size, which is a device-to-device
  copy.
- A non-contiguous input, such as a column slice `x[:, :nv]` or a transpose, is copied with
  `.contiguous()` first. So are two inputs that share memory.
- Tensors must have the model's dtype: `float64` for a `Model`, `float32` for a `Model32`.

**Allocations.**

- Every call returns new tensors, as any PyTorch op does.
- In a loop that is not differentiated, `out=` writes into your tensor instead. `aba` and `rnea` then
  allocate nothing at all.
- At small batches, the cost is launching the kernels. `at.cuda_graph` captures a loop once and
  replays it ([PyTorch guide](../guides/pytorch.md#cuda-graphs), [example 11](../examples/11_pytorch_compile_and_cuda_graphs.md)).

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/09_pytorch.py:cuda_copies"
    ```

## Compiling with `torch.compile`

![Speed-up of torch.compile and CUDA graph capture over eager PyTorch rollouts](../assets/examples/11_cuda_graph_speedup-light.svg#only-light)
![Speed-up of torch.compile and CUDA graph capture over eager PyTorch rollouts](../assets/examples/11_cuda_graph_speedup-dark.svg#only-dark)

*From [Example 11 — Compiled rollouts](../examples/11_pytorch_compile_and_cuda_graphs.md): `torch.compile` and CUDA graph speed-up over eager PyTorch on floating-base Go2.*

Every `articulus.torch` op traces into `torch.compile(..., fullgraph=True)` with zero graph breaks, so
PyTorch compiles the surrounding policy, integration, and loss while Articulus's native forward and
backward kernels run inside the compiled graph. Full runnable program:
[`14_compile.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/14_compile.py).

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/14_compile.py:function"
    ```

The first call compiles the forward pass and the first `backward()` compiles the backward pass; after
warmup, values and gradients match eager mode while eliminating Python/autograd bookkeeping overhead
between steps (on this 64-arm rollout: `eager 7.55 ms` vs. `compiled 4.61 ms` per forward + backward).
On the GPU, use Inductor (requires Triton) or `backend="cudagraphs"` / `at.cuda_graph`.

## Next

- [Tutorial 10](10-jax.md): JAX (XLA FFI).
- [PyTorch](../guides/pytorch.md): floating bases, frames, contacts, per-robot parameters, `torch.compile`,
  and CUDA graphs.
- [Example 04](../examples/04_zero_copy_batched_rollouts.md) &
  [Example 11](../examples/11_pytorch_compile_and_cuda_graphs.md): zero-copy rollouts and compiled /
  CUDA-graphed loops.
