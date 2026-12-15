# VJPs: reverse mode

A vector-Jacobian product pulls an output cotangent back to every input,
$\bar{\boldsymbol{x}}=\boldsymbol{J}^{\mathsf T}\bar{\boldsymbol{y}}$, without constructing the Jacobian. Seed it with
$\bar{\boldsymbol{y}}=\partial L/\partial \boldsymbol{y}$ to differentiate a downstream scalar loss.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:vjp"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:vjp"
    ```

| Operation | Output seed | Result |
|---|---|---|
| `rnea_vjp` | `tau_bar` | `tau`, `q_bar`, `v_bar`, `a_bar` |
| `aba_vjp` | `a_bar` | `a`, `tau_bar`, `q_bar`, `v_bar` |
| `mass_matvec_vjp` | cotangent on $\boldsymbol{M}(\boldsymbol{q})\boldsymbol{x}$ | value, `q_bar`, `x_bar` |
| `inverse_mass_matvec_vjp` | cotangent on $\boldsymbol{M}(\boldsymbol{q})^{-1}\boldsymbol{x}$ | value, `q_bar`, `x_bar` |

`q_bar` has `nv` entries in the body-local tangent coordinates, even when `nq != nv`.
The dynamics products handle mimic joints and configured joint dynamics. Body-wrench cotangents
are obtained through the body-velocity mapping; see
[external forces in PyTorch](../guides/pytorch.md) and
[the advanced mathematical reference](../articulus_math.pdf).

The scalar C++ calls use a reusable `VjpWorkspace`. SIMD and CUDA use their batch workspaces.
[PyTorch](../guides/pytorch.md) and [JAX](../guides/jax.md) use these VJPs in their backward passes; see
[coverage](coverage.md) for the supported operations.

When calling the forward pass and VJP separately (in C++ or Python `articulus.batch` / `articulus.cuda`),
ABA-based operations (`aba`, `step`, `inverse_mass_matvec`, `constrained_aba`, `constrained_step`,
`impulse_dynamics`) can also keep their forward factorization in an opaque `AbaFactors` or
`ConstrainedAbaFactors` handle (`keep_factors=True` / `factors=` in Python; `*_keep_factors` /
`*_vjp_from_factors` in C++) to skip recomputing the factorization in reverse mode.

For runnable examples, see [Tutorial 6](../tutorials/06-jvp-vjp.md#the-gradient-of-a-loss),
[07: contact policy learning with friction-cone penalties](../examples/07_vjp_contact_policy_friction.md)
(BPTT through `constrained_step` with exact $\bar{\boldsymbol{\lambda}}$, in C++, Python, and PyTorch), and
[10: domain-randomized learning](../examples/10_pytorch_domain_randomized_learning.md).
For measured GPU VRAM and runtime of matrix-free VJP against dense Jacobians and `frax` (JAX AD), see
[Autodiff memory & JVP vs VJP](../benchmarks/ad_memory.md#vjp-vs-dense-vs-frax)
(reproducible via `scripts/benchmarks/ad_memory_benchmark.py`).
To implement the backward pass yourself, see [the VJP lesson](../mathematics/vjp.md)
and [rollout and policy adjoints](../mathematics/simulation-and-learning.md).
For exact C++ signatures, see the API reference for [`articulus`](../reference/cpp/articulus/dynamics-derivatives.md),
[`articulus::simd`](../reference/cpp/simd/dynamics-derivatives.md), and
[`articulus::cuda`](../reference/cpp/cuda/dynamics-derivatives.md).
