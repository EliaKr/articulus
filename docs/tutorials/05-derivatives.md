# 5. Differentiate Dynamics

Optimal control, trajectory optimization, system identification and learning all need the derivatives
of the dynamics. Articulus computes them **analytically**: exact (to rounding), much faster than finite
differences, and with no automatic differentiation framework involved.

Full runnable programs (run from the repository root):
[`05_derivatives.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/05_derivatives.py) ·
[`05_derivatives.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/05_derivatives.cpp).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:setup"
    ```

## The derivatives of RNEA

Differentiating $\boldsymbol{\tau} = \operatorname{RNEA}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a})$ gives the first-order variation

$$
\delta\boldsymbol{\tau} = \frac{\partial\boldsymbol{\tau}}{\partial\boldsymbol{q}}\,\delta\boldsymbol{q} + \frac{\partial\boldsymbol{\tau}}{\partial\boldsymbol{v}}\,\delta\boldsymbol{v} + \underbrace{\frac{\partial\boldsymbol{\tau}}{\partial\boldsymbol{a}}}_{\boldsymbol{M}(\boldsymbol{q})}\,\delta\boldsymbol{a}
$$

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:rnea"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:rnea"
    ```

These are $\partial\boldsymbol{\tau}/\partial \boldsymbol{q}$ and $\partial\boldsymbol{\tau}/\partial \boldsymbol{v}$, `nv` x `nv` each. The third one,
$\partial\boldsymbol{\tau}/\partial \boldsymbol{a}$, is the mass matrix. In C++ the derivatives need a `DerivativeWorkspace`, a
second scratch object next to the `Workspace` ([Workspaces](../concepts/workspaces.md) explains why).

## Checking a derivative

![Finite-difference verification curve and cost comparison of primal ABA, matrix-free VJP, and dense derivatives](../assets/tutorials/05_derivatives_fd-light.svg#only-light)
![Finite-difference verification curve and cost comparison of primal ABA, matrix-free VJP, and dense derivatives](../assets/tutorials/05_derivatives_fd-dark.svg#only-dark)

The derivative in `q` is taken along the tangent directions of [tutorial 2](02-configurations.md), so a
finite-difference check moves `q` with `integrate`:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:check"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:check"
    ```

## The derivatives of ABA

Differentiating $\boldsymbol{a} = \operatorname{ABA}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau})$ gives

$$
\delta\boldsymbol{a} = \frac{\partial\boldsymbol{a}}{\partial\boldsymbol{q}}\,\delta\boldsymbol{q} + \frac{\partial\boldsymbol{a}}{\partial\boldsymbol{v}}\,\delta\boldsymbol{v} + \frac{\partial\boldsymbol{a}}{\partial\boldsymbol{\tau}}\,\delta\boldsymbol{\tau}
$$

Because $\boldsymbol{M}(\boldsymbol{q})\,\boldsymbol{a} + \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) = \boldsymbol{\tau}$, implicit differentiation relates the ABA and RNEA derivatives directly:

$$
\frac{\partial\boldsymbol{a}}{\partial\boldsymbol{q}} = -\boldsymbol{M}(\boldsymbol{q})^{-1}\frac{\partial\boldsymbol{\tau}}{\partial\boldsymbol{q}}, \qquad
\frac{\partial\boldsymbol{a}}{\partial\boldsymbol{v}} = -\boldsymbol{M}(\boldsymbol{q})^{-1}\frac{\partial\boldsymbol{\tau}}{\partial\boldsymbol{v}}, \qquad
\frac{\partial\boldsymbol{a}}{\partial\boldsymbol{\tau}} = \boldsymbol{M}(\boldsymbol{q})^{-1}
$$

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:aba"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:aba"
    ```

`aba_derivatives` returns $\partial \boldsymbol{a}/\partial \boldsymbol{q}$, $\partial \boldsymbol{a}/\partial \boldsymbol{v}$ and $\partial \boldsymbol{a}/\partial\boldsymbol{\tau}
= \boldsymbol{M}^{-1}$, plus the acceleration itself, in one pass.

## Derivatives with respect to external forces

External forces enter the equation of motion linearly, through $\boldsymbol{J}_B^{\mathsf T} \boldsymbol{\mathcal{F}}_B$
([tutorial 4](04-dynamics.md)). Their derivatives follow directly from virtual work:

$$
\frac{\partial \boldsymbol{\tau}}{\partial \boldsymbol{\mathcal{F}}_B} = -\boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T}, \qquad
\frac{\partial \boldsymbol{a}}{\partial \boldsymbol{\mathcal{F}}_B} = \boldsymbol{M}(\boldsymbol{q})^{-1} \boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T}
$$

- $\boldsymbol{J}_B$ is the body's Jacobian in its own frame (`body_jacobian` with `LOCAL`).
- The JVPs (`rnea_jvp`, `aba_jvp`) take a tangent of the external forces, `external_force_tangents`, and
  return the change along it without forming any matrix.
- `rnea_derivatives` and `aba_derivatives` hold the external forces fixed: their outputs are the
  derivatives in `q`, `v` and `tau` at those forces.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:external"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:external"
    ```

## Linearizing a simulation step

Model-predictive control linearizes the dynamics around a trajectory: $\delta\boldsymbol{x}_{k+1} \approx \boldsymbol{A}\,\delta\boldsymbol{x}_k + \boldsymbol{B}\,\delta\boldsymbol{u}_k$, with state $\boldsymbol{x} = (\boldsymbol{q}, \boldsymbol{v})$ (the $\boldsymbol{q}$ perturbation in the tangent layout) and control $\boldsymbol{u} = \boldsymbol{\tau}$. One semi-implicit Euler step is

$$
\boldsymbol{v}_{k+1} = \boldsymbol{v}_k + \Delta t\,\boldsymbol{a}(\boldsymbol{q}_k, \boldsymbol{v}_k, \boldsymbol{\tau}_k), \qquad
\boldsymbol{q}_{k+1} = \operatorname{integrate}(\boldsymbol{q}_k, \boldsymbol{v}_{k+1}, \Delta t)
$$

Writing the partial derivatives of $\boldsymbol{v}_{k+1}$ and `integrate` as

$$
\boldsymbol{F}_q = \Delta t\,\frac{\partial\boldsymbol{a}}{\partial\boldsymbol{q}}, \qquad
\boldsymbol{F}_v = \boldsymbol{I} + \Delta t\,\frac{\partial\boldsymbol{a}}{\partial\boldsymbol{v}}, \qquad
\boldsymbol{F}_u = \Delta t\,\frac{\partial\boldsymbol{a}}{\partial\boldsymbol{\tau}}, \qquad
\boldsymbol{D}_q = \frac{\partial\boldsymbol{q}_{k+1}}{\partial\boldsymbol{q}_k}, \qquad
\boldsymbol{D}_v = \frac{\partial\boldsymbol{q}_{k+1}}{\partial\boldsymbol{v}_{k+1}}
$$

the chain rule gives $\boldsymbol{A}$ and $\boldsymbol{B}$ in block form:

$$
\boldsymbol{A} = \begin{bmatrix} \boldsymbol{D}_q + \boldsymbol{D}_v \boldsymbol{F}_q & \boldsymbol{D}_v \boldsymbol{F}_v \\ \boldsymbol{F}_q & \boldsymbol{F}_v \end{bmatrix}, \qquad
\boldsymbol{B} = \begin{bmatrix} \boldsymbol{D}_v \boldsymbol{F}_u \\ \boldsymbol{F}_u \end{bmatrix}
$$

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:linearize"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:linearize"
    ```

The tutorial programs check $\boldsymbol{A}$ and $\boldsymbol{B}$ against a finite difference of the whole step. The
derivatives of the step are also built in directly, on both single robots and batches
([Simulation steps](../guides/simulation.md)).

## When not to build the matrices

A dense derivative costs `nv` times more than the dynamics themselves, and most of its uses only
multiply it with a vector: a Newton step, a gradient, a sensitivity along one direction. The next tutorial
computes those products directly, at a cost close to the dynamics alone.

## Next

- [Tutorial 6](06-jvp-vjp.md): JVPs and VJPs.
- [Dense derivatives](../differentiation/index.md#dense) in the Differentiation section: every option and
  backend.
