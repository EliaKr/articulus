# Differentiation

Every algorithm in Articulus has closed-form derivatives, written by hand from the spatial-algebra
recursions rather than produced by automatic differentiation or finite differences, and available on
every backend: one robot on the CPU, SIMD batches and CUDA batches. They come in three forms.

<div class="grid cards" markdown>

-   :material-matrix: **Dense derivatives**

    ---

    The whole Jacobian, $n_v \times n_v$ for the dynamics: $\partial\boldsymbol{\tau}/\partial \boldsymbol{q}$, $\partial \boldsymbol{a}/\partial \boldsymbol{v}$, ... For linearizations (MPC, LQR, DDP) and small models.

    [Dense derivatives](#dense)

-   :material-arrow-right-bold: **JVPs (forward mode)**

    ---

    The change of the outputs along one input direction, $\boldsymbol{J}\,\delta\boldsymbol{x}$, without forming $\boldsymbol{J}$. For
    sensitivities, Newton-Krylov solvers, directional checks.

    [JVPs](#jvp)

-   :material-arrow-left-bold: **VJPs (reverse mode)**

    ---

    The gradient of a weighted output with respect to every input, $\boldsymbol{J}^{\mathsf T}\bar{\boldsymbol{y}}$, without forming
    $\boldsymbol{J}$. For gradients of losses, backpropagation through time, learning.

    [VJPs](#vjp)

</div>

## What Articulus contributes

Articulus develops explicit analytical tangent and adjoint tree recursions that compute the requested
JVP or VJP directly. For RNEA and ABA on ordinary trees with bounded joint dimension, one direction or
output cotangent requires $O(N_b)$ work and storage, without assembling a dense derivative matrix.
The ABA products combine an RNEA differential or adjoint with a solve using the articulated-body mass
factorization; inverse-mass products reuse that structure too.

The algorithmic contribution is this family of concrete product recursions and its consistent extension
across configuration operations, kinematics, Jacobian products, center-of-mass and centroidal quantities,
Coriolis products, contacts, constrained dynamics and mimic joints. The implementation carries these
algorithms across scalar CPU, SIMD and CUDA. Contact count and mimic-cluster size add the costs
described in their respective guides.

These developments build on established dynamics and differentiation principles. Analytical adjoints
of articulated dynamics also appear in [Qiao et al. (2021)](https://proceedings.mlr.press/v139/qiao21a.html).
See [Algorithms and references](../mathematics/algorithms.md) for the full table of primal, dense, JVP,
and VJP algorithms with their literature references, and the
[mathematics guide](../articulus_math.pdf) for the complete derivations.

## Why matrix-free products matter

A dense derivative of the dynamics costs about `nv` times the dynamics themselves: one column per
coordinate. Most uses only need its product with a vector, and a JVP or a VJP computes that product in
one or two passes over the robot, about two to three times the cost of the algorithm alone. For a
humanoid, that is an order of magnitude less than building the matrix and multiplying it:

![Speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route](../benchmarks/figures/products-light.svg#only-light)
![Speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route](../benchmarks/figures/products-dark.svg#only-dark)

The VJPs are what makes Articulus fast inside learning pipelines: the backward pass of
`articulus.torch.aba` is one call of `aba_vjp`, not a traced graph of the algorithm and not a dense
Jacobian ([PyTorch](../guides/pytorch.md), [JAX](../guides/jax.md)).

## Which one do I need?

| Task | Use |
|---|---|
| gradient of a scalar loss (training, trajectory optimization with a first-order method) | VJP |
| backpropagation through a simulated rollout | VJP of each step (`step_vjp`, or `articulus.torch`) |
| sensitivity of the outputs to one parameter or direction | JVP |
| Gauss-Newton or a linearization for MPC / iLQR / DDP | dense derivatives (or `nv` JVPs on a GPU batch) |
| matrix-vector products with $\boldsymbol{M}$ or $\boldsymbol{M}^{-1}$ | `mass_matvec`, `inverse_mass_matvec` (no matrix) |

## Conventions shared by every derivative

- **Tangent layout.** A derivative with respect to `q` is taken along the joints' tangent directions,
  so it has `nv` entries per direction even when `nq > nv` (quaternions). Perturb `q` with `integrate`,
  not by adding to it ([Configurations](../concepts/configurations.md)).
- **Same layouts as the values.** Tangents and cotangents have the layout of the quantity they belong
  to: `dq`, `q_bar` like `v`; a matrix cotangent like the matrix.
- **The value comes free.** A JVP returns the value and its tangent; a VJP returns the value and the
  cotangents of every input, so a forward and backward pass is one call.
- **Exact adjoints.** Every VJP is the exact transpose of its JVP: $\bar{\boldsymbol{y}}^{\mathsf T}\delta\boldsymbol{y} = \bar{\boldsymbol{x}}^{\mathsf T}\delta\boldsymbol{x}$ holds to rounding, and the tests check it for every function.

For a gradual implementation course, follow [Robot dynamics from scratch](../mathematics/course.md).
The [Mathematics and algorithms PDF](../articulus_math.pdf) is the advanced reference.

## Dense derivatives {#dense}

The derivatives of RNEA and ABA as dense $n_v \times n_v$ matrices, and the inverse mass matrix. Use them when you need the whole Jacobian, for a linearization (MPC, iLQR, DDP) or a small model; for products with a vector, the [JVPs](index.md#jvp) and [VJPs](index.md#vjp) are much cheaper. [Tutorial 5](../tutorials/05-derivatives.md) is a gentler start.

Closed-form (not finite-difference, not autodiff) derivatives of the dynamics live in Python on the main
`articulus` module (and `articulus.batch` / `articulus.cuda`), and in C++ in dedicated headers
(`rnea_derivatives.hpp` and `aba_derivatives.hpp` are not pulled in by `articulus.hpp`; include
`inverse_mass_matrix.hpp` explicitly as well when using `inverse_mass_matrix`):

=== "Python"

    ```python
    import articulus as arti

    dtau_dq, dtau_dv = arti.rnea_derivatives(model, q, v, a)                    # (nv, nv) each
    da_dq, da_dv, da_dtau, a = arti.aba_derivatives(model, q, v, tau)           # da_dtau == M^-1
    Minv = arti.inverse_mass_matrix(model, q)                                   # (nv, nv)
    dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q_next, v_next = arti.step_derivatives(
        model, q, v, tau, dt
    )                                                                           # (nv, nv) each
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/rnea_derivatives.hpp>
    #include <articulus/algorithm/aba_derivatives.hpp>
    #include <articulus/algorithm/inverse_mass_matrix.hpp>

    articulus::DerivativeWorkspace<double> derivatives(model);   // scratch, reused like Workspace
    const int nv = model.nv();
    std::vector<double> dtau_dq(nv * nv), dtau_dv(nv * nv);
    articulus::rnea_derivatives(model, workspace, derivatives, q, v, a,
                                dtau_dq.data(), dtau_dv.data());

    std::vector<double> ddq_dq(nv * nv), ddq_dv(nv * nv), ddq_dtau(nv * nv);
    articulus::aba_derivatives(model, workspace, derivatives, q, v, tau,
                               ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

    std::vector<double> Minv(nv * nv);
    articulus::inverse_mass_matrix(model, workspace, q, Minv.data());
    ```

* `rnea_derivatives` returns $\partial\boldsymbol{\tau}/\partial \boldsymbol{q}$ and $\partial\boldsymbol{\tau}/\partial \boldsymbol{v}$ at
  the given $(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a})$, and accepts an optional trailing `dtau_da` output to also write
  the mass matrix $\partial\boldsymbol{\tau}/\partial \boldsymbol{a} = \boldsymbol{M}(\boldsymbol{q})$ (the same matrix returned by `crba`).
* `inverse_mass_matrix` returns $\boldsymbol{M}(\boldsymbol{q})^{-1}$ directly from the articulated-body
  quantities (Featherstone's efficient recursion); it never factorizes or
  solves against a dense `M`.
* `aba_derivatives` returns $\partial \boldsymbol{a}/\partial \boldsymbol{q}$, $\partial \boldsymbol{a}/\partial \boldsymbol{v}$ and
  $\partial \boldsymbol{a}/\partial\boldsymbol{\tau}=\boldsymbol{M}^{-1}$ for the acceleration `aba` would produce, in one fused traversal;
  pass an optional trailing `double* a` to also receive that acceleration.
* All matrices are dense, row-major, $n_v\times n_v$. The derivative with respect to
  $\boldsymbol{q}$ is taken along the same local tangent directions $\boldsymbol{v}$ lives in (every
  joint's motion subspace is configuration-independent and manifold joints use
  the body-local perturbation $\boldsymbol{q}\,\exp(\delta \boldsymbol{q})$), so it is $n_v\times n_v$ even for
  joints with $n_q\ne n_v$. Both `rnea_derivatives` and `aba_derivatives` accept
  the same optional body-frame `external_forces` array as `rnea`/`aba`; the
  forces are treated as constant in their body frames.
* `DerivativeWorkspace` is a per-model scratch object like `Workspace` (it is
  not allocated per call). The scalar algorithms above are CPU-only.
* SIMD batch versions live in `articulus::simd` (headers
  `algorithm/simd/rnea_derivatives.hpp`, `inverse_mass_matrix.hpp` and
  `aba_derivatives.hpp`): `simd::rnea_derivatives(model, workspace, q, v, a[,
  external_forces], dtau_dq, dtau_dv)`, `simd::inverse_mass_matrix(model, workspace,
  q, Minv)` and `simd::aba_derivatives(model, workspace, q, v, tau[,
  external_forces], ddq_dq, ddq_dv, ddq_dtau[, a])`, plus `Batch`/`BatchView`
  overloads that take only the output pointers. Outputs use the same dense
  $n_v \times n_v$ batch layout as `simd::crba` (`out[(environment * nv + row) * nv +
  column]`). They need no `DerivativeWorkspace`: the `simd::Workspace`
  allocates its Minv/derivative scratch on the first call that needs it (so that
  first call allocates; later calls do not).
* CUDA versions live in `articulus::cuda` (headers `algorithm/cuda/rnea_derivatives.hpp`,
  `inverse_mass_matrix.hpp`, `aba_derivatives.hpp`): `cuda::rnea_derivatives(model,
  batch)`, `cuda::inverse_mass_matrix(model, batch)` and `cuda::aba_derivatives(model,
  batch)` work on the batch's own `q`, `v`, `a`/`tau` and external forces, like
  `cuda::rnea`/`aba`/`crba`. Results stay on the device and are read with
  `Batch::download_rnea_derivatives`, `download_inverse_mass_matrix` and
  `download_aba_derivatives` (or the `dtau_dq_device()`, `dtau_dv_device()`,
  `inverse_mass_matrix_device()`, `ddq_dq_device()`, `ddq_dv_device()` pointers), in the
  same robot-major $n_v \times n_v$ layout as `download_mass_matrix`.
  The device scratch (about 125-180 KB per robot on a humanoid in double, G1 to Talos) is allocated on the
  first call that needs it. `aba_derivatives` also writes the primal accelerations and
  overwrites the $\partial\boldsymbol{\tau}/\partial\boldsymbol{q}$, $\partial\boldsymbol{\tau}/\partial\boldsymbol{v}$ buffers (used as scratch).

### Derivatives with respect to external forces

`rnea_derivatives`/`aba_derivatives` hold `external_forces` fixed and return no
`dtau_dexternal`/`ddq_dexternal`, and there is no dedicated function for either: that
derivative is given directly by the (transposed) body Jacobian. By virtual work,
$\partial\boldsymbol{\tau}/\partial \boldsymbol{\mathcal{F}}_{\mathrm{ext},B}=-\boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T}$ (the
body Jacobian of `jacobian.hpp` in the body's own frame, transposed; RNEA subtracts the external forces) and
$\partial\boldsymbol{a}/\partial \boldsymbol{\mathcal{F}}_{\mathrm{ext},B}=\boldsymbol{M}(\boldsymbol{q})^{-1}\boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T}$, so a dedicated
function can be constructed by composing `jacobian` and `inverse_mass_matrix`.

Composing those two dense primitives is also not the cheapest way to get it. `rnea_jvp`/
`aba_jvp` already accept an `external_force_tangent` array for exactly this: a single
directional derivative in $O(N_b)$, with no $\boldsymbol{J}_B$ or $\boldsymbol{M}^{-1}$ ever formed. Backward-propagating
one unit wrench component at body $B$ through the tree (the same transfer `rnea`'s own force
propagation already does) produces that column of $\boldsymbol{J}_B^{\mathsf T}$ for free, and `aba_jvp`'s
matrix-free $\boldsymbol{M}(\boldsymbol{q})^{-1}$ solve (reusing `aba`'s own cached articulated-body $\boldsymbol{\mathcal{U}}$/$\boldsymbol{D}$ factors) turns it directly
into the matching column of $\partial\boldsymbol{a}/\partial \boldsymbol{\mathcal{F}}_{\mathrm{ext},B}$ — so the dense
$n_v\times 6$ block for one body is six `rnea_jvp`/`aba_jvp` calls (one per wrench
component, `dq = dv = dtau = 0`, a unit `external_force_tangent`), each $O(N_b)$ and without
forming a dense `Minv`. Articulus does not ship that looping wrapper; build it at the
call site if the dense block is needed.

### Other dense derivatives & API reference

- **Other families:** dense derivatives also exist for [centroidal dynamics](../guides/centroidal.md) (`centroidal_dynamics_derivatives`), [constrained dynamics](../guides/contacts.md#constrained-dynamics) (`constrained_aba_derivatives`, `impulse_dynamics_derivatives`), and [configuration operations](kinematics.md#configuration) (`integrate_derivatives`, `difference_derivatives`, `interpolate_derivatives`). See the [coverage table](coverage.md).
- **C++ API reference:** [`articulus`](../reference/cpp/articulus/dynamics-derivatives.md), [`articulus::simd`](../reference/cpp/simd/dynamics-derivatives.md), [`articulus::cuda`](../reference/cpp/cuda/dynamics-derivatives.md).

## JVPs: forward mode {#jvp}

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

### Multi-tangent JVPs (`TangentGroup`)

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

## VJPs: reverse mode {#vjp}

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
