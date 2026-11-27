# JVPs: forward mode

A Jacobian-vector product gives the output change along one input direction,
$\delta \boldsymbol{y}=\boldsymbol{J}\delta \boldsymbol{x}$, without constructing the Jacobian. Use it for directional
sensitivities or forward propagation through a pipeline.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:jvp"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:jvp"
    ```

| Operation | Direction | Result |
|---|---|---|
| `rnea_jvp` | `(dq, dv, da)` | `tau`, `dtau` |
| `aba_jvp` | `(dq, dv, dtau)` | `a`, `da` |
| `mass_matvec` | vector `x` | $\boldsymbol{M}(\boldsymbol{q})\boldsymbol{x}$ |
| `inverse_mass_matvec` | vector `x` | $\boldsymbol{M}(\boldsymbol{q})^{-1}\boldsymbol{x}$ |

`dq` uses the body-local tangent layout and has `nv` entries, including for quaternion joints.
RNEA and ABA accept optional body-local external wrenches and their directions. Their products
also include configured armature, damping, friction, and mimic joints.

The scalar C++ calls use a reusable `JvpWorkspace`. SIMD and CUDA use their batch workspaces;
see [CPU batches](../guides/simd.md), [CUDA](../guides/cuda.md), and the
[coverage table](coverage.md) for other differentiated quantities.
[PyTorch forward mode](../guides/pytorch.md#forward-mode) calls the same analytical products.

For runnable examples, see [Tutorial 6](../tutorials/06-jvp-vjp.md) and
[directional derivatives](../examples/13_directional_derivatives_jvp.md).
To implement products from scratch, follow [the JVP lesson](../mathematics/jvp.md),
[mass products](../mathematics/mass-matrix-products.md), and
[simulation and learning](../mathematics/simulation-and-learning.md).
For exact C++ signatures, see the API reference for [`articulus`](../reference/cpp/articulus/dynamics-derivatives.md),
[`articulus::simd`](../reference/cpp/simd/dynamics-derivatives.md), and
[`articulus::cuda`](../reference/cpp/cuda/dynamics-derivatives.md).
