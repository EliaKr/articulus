# 10. Compile & Roll Out in JAX

`articulus.jax` exposes the batched CPU SIMD and CUDA algorithms as native **XLA FFI custom calls**
(`jax.ffi`), composable with `jax.jit`, `jax.vmap`, `jax.jvp`, `jax.vjp`, `jax.grad`, `jax.jacfwd`,
`jax.lax.scan`, and `jax.checkpoint`. Derivatives come from the analytical JVPs and VJPs of
[tutorial 6](06-jvp-vjp.md), not from tracing the algorithms in JAX.

JAX is an optional runtime dependency: install it with `pip install "articulus[jax]"` for CPU, or
`pip install "articulus[cuda13]" "jax[cuda13]"` (or `cuda12`) for GPU.

Full runnable program (run from the repository root):
[`10_jax.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/10_jax.py).

## Dynamics as an XLA FFI op

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/10_jax.py:aba"
    ```

`articulus.jax` accepts both unbatched `(dims,)` and arbitrarily batched `(*batch, dims)` arrays and
dispatches automatically to `float32` or `float64` matching the input dtype. This tutorial uses the Panda
arm because its configuration is a plain vector; for a floating base, pass an `aj.Configuration` PyTree
([JAX guide](../guides/jax.md#differentiable-dynamics-jax)).

## Training through a `lax.scan` rollout

Wrapping `aj.step` inside `jax.lax.scan` compiles the entire 50-step rollout and its BPTT backward pass
into one XLA executable with zero Python per-step overhead. Here Adam learns, for 64 arms at once, the
constant torques that bring each arm to its own target in half a second:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/10_jax.py:rollout"
    ```

```text
loss after training: 2.61e-03
```

The same pattern trains a neural-network policy (e.g. with Flax/Equinox): replace the constant `tau` with
a policy network evaluated inside `body` ([example 07](../examples/07_vjp_contact_policy_friction.md)).

## Domain randomization (`vmap`) and forward mode (`jacfwd`)

Per-robot physical parameters (`mass`, `com`, `inertia_com`, `inertial_params`, `placements`, `gravity`,
`armature`, `damping`, `friction`) are pure functional keyword arguments that compose directly with
`jax.vmap` and `jax.grad`. Forward-mode `jax.jacfwd` automatically lowers to Articulus's multi-tangent
`TangentGroup` kernels:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/10_jax.py:vmap_dr"
    ```

## On the GPU

![Speed-up of jax.jit and lax.scan over Python-loop rollouts on GPU](../assets/examples/11_jax_jit_speedup-light.svg#only-light)
![Speed-up of jax.jit and lax.scan over Python-loop rollouts on GPU](../assets/examples/11_jax_jit_speedup-dark.svg#only-dark)

*From [Example 11 — Compiled rollouts](../examples/11_pytorch_compile_and_cuda_graphs.md): `jax.jit` + `jax.lax.scan` speed-up over Python loops on GPU.*

The exact same `jax.jit`-compiled functions lower to Articulus's CUDA kernels directly on XLA's CUDA
stream whenever inputs reside on a JAX GPU device, with no host round trips:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/10_jax.py:gpu"
    ```

## Next

- [Tutorial 11](11-contacts.md): contacts and constrained dynamics.
- [JAX](../guides/jax.md): floating bases (`Configuration`, `SE3`), contacts, constrained dynamics,
  multi-core CPU sharding, and CUDA command buffers.
- [Example 10](../examples/10_pytorch_domain_randomized_learning.md) &
  [Example 11](../examples/11_pytorch_compile_and_cuda_graphs.md): domain-randomized BPTT and compiled
  rollouts in PyTorch and JAX.
