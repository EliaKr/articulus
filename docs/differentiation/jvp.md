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

## Multi-tangent JVPs (`TangentGroup`)

When evaluating $k$ directional derivatives at the same primal state (such as columns of a Jacobian
or batched trajectory sensitivities), passing a group of $k$ tangents computes the primal transforms,
inertias, and factorizations once per robot and reuses them across all $k$ tangent directions:

=== "Python (`articulus.batch`)"

    ```python
    # q, v, tau have shape (B, ...); dq, dv, dtau have shape (B * k, nv)
    # laid out as tangent j of robot b at row b * k + j.
    ws = articulus.batch.BatchWorkspace(model, B)
    a, da = articulus.batch.aba_jvp(ws, q, v, tau, dq, dv, dtau, tangent_group=k)
    ```

=== "Python (`articulus.cuda`)"

    ```python
    # The primal state is uploaded to the batch; dq, dv, dtau and da are (B * k, nv) CUDA
    # tensors in the same [b * k + j] layout, and da is written in place.
    batch.upload(q=q, v=v, tau=tau)
    a = articulus.cuda.aba_jvp_group_cuda(batch, k, dq, dv, dtau, da)
    ```

    The CUDA bindings have a multi-tangent `*_jvp_group_cuda` form of every JVP except the
    configuration operations, `mass_matvec`, `inverse_mass_matvec` and the energies. The dynamics
    (`rnea`, `aba`, `nonlinear_effects`, `generalized_gravity`, the steps, `constrained_aba`,
    `impulse_dynamics`) and the Coriolis and centroidal products take the count after the batch
    (after `dt` or `restitution` where there is one) and write the `(B * k, ...)` tangents into the
    arrays they are given. The kinematics (`frame_kinematics`, `center_of_mass`, the frame, body,
    center-of-mass and centroidal maps, `coriolis_matrix`, the contact products) take the count
    after the tangents and return new tensors. See each function's docstring for its outputs.

=== "C++"

    ```cpp
    // tangents holds count = k directions laid out as [b * k + j].
    auto tangents = articulus::TangentGroup<double>(k)
                        .with_dq(dq.data())
                        .with_dv(dv.data())
                        .with_dtau(dtau.data());
    articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(),
        tangents, a.data(), da.data());
    ```

- **Coverage:** Supported across all articulated-body ops (dynamics, constrained dynamics, impulses,
  semi-implicit Euler steps, Coriolis, centroidal, energies, kinematics, contacts, fused
  `center_of_mass`, Jacobians, dense matrices, configuration ops) and manifold ops (`SE3`, `SO3`,
  `SE2`) on scalar, SIMD, CUDA, and PyTorch backends.
- **Per-robot parameters:** A workspace of size $B$ with per-robot inertias, body placements, gravity, armature,
  damping, or friction automatically shares robot $b$'s parameters across all $k$ tangent rows
  `b * k .. b * k + k - 1`.
- **Small batches on CPU SIMD:** When `packed_batch_size` is smaller than the thread count, the
  SIMD backend parallelizes across `(pack, tangent)` pairs to keep all cores busy.

For runnable examples, see [Tutorial 6](../tutorials/06-jvp-vjp.md) and
[06: constant-memory Gauss–Newton through contacts](../examples/06_jvp_gauss_newton_contacts.md)
(forward-mode LM with `TangentGroup` / `at.tangent_group(k)` and zero autograd tape, in C++, Python, and PyTorch).
For measured JVP vs VJP speed and VRAM across horizons and tangent counts, see
[Autodiff memory & JVP vs VJP](../benchmarks/ad_memory.md#jvp-vs-vjp)
(reproducible via `scripts/benchmarks/jvp_vs_vjp_benchmark.py`).
To implement products from scratch, follow [the JVP lesson](../mathematics/jvp.md),
[mass products](../mathematics/mass-matrix-products.md), and
[simulation and learning](../mathematics/simulation-and-learning.md).
For exact C++ signatures, see the API reference for [`articulus`](../reference/cpp/articulus/dynamics-derivatives.md),
[`articulus::simd`](../reference/cpp/simd/dynamics-derivatives.md), and
[`articulus::cuda`](../reference/cpp/cuda/dynamics-derivatives.md).
