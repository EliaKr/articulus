# 5. Derivatives

Optimal control, trajectory optimization, system identification and learning all need the derivatives
of the dynamics. Articulus computes them **analytically**: exact (to rounding), much faster than finite
differences, and with no automatic differentiation framework involved.

## The derivatives of RNEA

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:rnea"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:rnea"
    ```

These are $\partial\tau/\partial q$ and $\partial\tau/\partial v$, `nv` x `nv` each. The third one,
$\partial\tau/\partial a$, is the mass matrix. In C++ the derivatives need a `DerivativeWorkspace`, a
second scratch object next to the `Workspace` ([Workspaces](../concepts/workspaces.md) explains why).

## Checking a derivative

The derivative in `q` is taken along the tangent directions of [lesson 2](02-configurations.md), so a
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

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:aba"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:aba"
    ```

`aba_derivatives` returns $\partial a/\partial q$, $\partial a/\partial v$ and $\partial a/\partial\tau
= M^{-1}$, plus the acceleration itself, in one pass.

## Derivatives with respect to external forces

External forces enter the equation of motion linearly, through $J_B^{\mathsf T} F_B$
([lesson 4](04-dynamics.md)). Their derivatives need no new algorithm:

$$
\frac{\partial \tau}{\partial F_B} = -J_B(q)^{\mathsf T}, \qquad
\frac{\partial a}{\partial F_B} = M(q)^{-1} J_B(q)^{\mathsf T}
$$

- $J_B$ is the body's Jacobian in its own frame (`body_jacobian` with `LOCAL`).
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

Model-predictive control linearizes the dynamics around a trajectory: $x_{k+1} \approx A\,x_k + B\,u_k$.
For one semi-implicit Euler step, with the state $x = (q, v)$ (the `q` part in the tangent layout) and
the control $u = \tau$, the chain rule over the ABA derivatives and the derivatives of `integrate` gives
$A$ and $B$ exactly:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/05_derivatives.py:linearize"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/05_derivatives.cpp:linearize"
    ```

The tutorial programs check $A$ and $B$ against a finite difference of the whole step. For batches,
the derivatives of the step are built in ([Simulation steps](../guides/simulation.md)).

## When not to build the matrices

A dense derivative costs `nv` times more than the dynamics themselves, and most of its uses only
multiply it with a vector: a Newton step, a gradient, a sensitivity along one direction. The next lesson
computes those products directly, at a cost close to the dynamics alone.

## Next

- [Lesson 6](06-jvp-vjp.md): JVPs and VJPs.
- [Dense derivatives](../differentiation/dense.md) in the Differentiation section: every option and
  backend.
