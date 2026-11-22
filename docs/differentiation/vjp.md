# VJPs: reverse mode

A vector-Jacobian product pulls an output cotangent back to every input,
$\bar x=J^{\mathsf T}\bar y$, without constructing the Jacobian. Seed it with
$\bar y=\partial L/\partial y$ to differentiate a downstream scalar loss.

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
| `mass_matvec_vjp` | cotangent on $M(q)x$ | value, `q_bar`, `x_bar` |
| `inverse_mass_matvec_vjp` | cotangent on $M(q)^{-1}x$ | value, `q_bar`, `x_bar` |

`q_bar` has `nv` entries in the body-local tangent coordinates, even when `nq != nv`.
The dynamics products handle mimic joints and configured joint dynamics. Body-wrench cotangents
are obtained through the body-velocity mapping; see
[external forces in PyTorch](../guides/pytorch.md) and
[the mathematical wrench rules](../mathematics/jvp.md#derivatives-with-respect-to-external-forces).

The scalar C++ calls use a reusable `VjpWorkspace`. SIMD and CUDA use their batch workspaces.
[PyTorch](../guides/pytorch.md) uses these VJPs in its backward pass; see
[coverage](coverage.md) for the supported operations.

For a complete loss-gradient example, see [Tutorial 6](../tutorials/06-jvp-vjp.md#the-gradient-of-a-loss)
and [cotangents](../examples/14_cotangents_vjp.md).
For the assignment-by-assignment derivation, see [Mathematics: VJPs](../mathematics/vjp.md)
and [rollout and policy adjoints](../mathematics/simulation-and-learning.md).
