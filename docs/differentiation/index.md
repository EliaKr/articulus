# Differentiation

Every algorithm in Articulus has closed-form derivatives, written by hand from the spatial-algebra
recursions rather than produced by automatic differentiation or finite differences, and available on
every backend: one robot on the CPU, SIMD batches and CUDA batches. They come in three forms.

<div class="grid cards" markdown>

-   :material-matrix: **Dense derivatives**

    ---

    The whole Jacobian, $n_v \times n_v$ for the dynamics: $\partial\boldsymbol{\tau}/\partial \boldsymbol{q}$, $\partial \boldsymbol{a}/\partial \boldsymbol{v}$, ... For linearizations (MPC, LQR, DDP) and small models.

    [Dense derivatives](dense.md)

-   :material-arrow-right-bold: **JVPs (forward mode)**

    ---

    The change of the outputs along one input direction, $\boldsymbol{J}\,\delta\boldsymbol{x}$, without forming $\boldsymbol{J}$. For
    sensitivities, Newton-Krylov solvers, directional checks.

    [JVPs](jvp.md)

-   :material-arrow-left-bold: **VJPs (reverse mode)**

    ---

    The gradient of a weighted output with respect to every input, $\boldsymbol{J}^{\mathsf T}\bar{\boldsymbol{y}}$, without forming
    $\boldsymbol{J}$. For gradients of losses, backpropagation through time, learning.

    [VJPs](vjp.md)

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
Jacobian ([ML pipelines](ml.md)).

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

## In this section

- [Coverage](coverage.md): every differentiable function, per backend and in PyTorch.
- [Dense derivatives](dense.md), [JVPs](jvp.md), [VJPs](vjp.md): RNEA, ABA and the mass matrix.
- [Kinematics](kinematics.md): frames, Jacobians and the center of mass.
- [Configuration operations](configuration.md): `integrate`, `difference`, `interpolate`.
- [ML pipelines](ml.md): PyTorch, batches with randomized parameters, CUDA graphs.

For a gradual implementation course, follow [Robot dynamics from scratch](../mathematics/course.md).
The [Mathematics and algorithms PDF](../articulus_math.pdf) is the advanced reference.
