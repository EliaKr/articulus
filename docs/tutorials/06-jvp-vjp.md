# 6. Skip the Matrix: JVPs & VJPs

Most uses of a derivative multiply it with a vector. Articulus computes those products directly, in one
or two passes over the robot, without ever forming the matrix:

- a **JVP** (Jacobian-vector product, forward mode) gives how the output changes along one input
  direction: $\dot{\boldsymbol{y}} = \boldsymbol{J}\,\dot{\boldsymbol{x}}$;
- a **VJP** (vector-Jacobian product, reverse mode) gives how one weighting of the outputs changes with
  every input at once: $\bar{\boldsymbol{x}} = \boldsymbol{J}^{\mathsf T}\bar{\boldsymbol{y}}$. This is backpropagation: with $\bar{\boldsymbol{y}} = \partial
  L/\partial \boldsymbol{y}$ it returns $\partial L/\partial \boldsymbol{x}$, the gradient of a loss.

Both cost about two to three times the algorithm itself, instead of about `nv` times for the matrix (see
[Benchmarks](../benchmarks/index.md#at-a-glance)).

Full runnable programs (run from the repository root):
[`06_jvp_vjp.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/06_jvp_vjp.py) ·
[`06_jvp_vjp.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/06_jvp_vjp.cpp).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:setup"
    ```

## JVP: one direction

<figure class="math-figure" markdown>
![Forward-mode JVP pushes a tangent forward; reverse-mode VJP pulls a cotangent backward](../mathematics/figures/jvp-vjp.svg)
</figure>

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:jvp"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:jvp"
    ```

`rnea_jvp` returns `tau` itself and its change `dtau` along `(dq, dv, da)`. Like every derivative in `q`,
`dq` has `nv` entries ([tutorial 2](02-configurations.md)).

## VJP: every input at once

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:vjp"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:vjp"
    ```

The "bar" names are the convention of reverse mode: `tau_bar` is a weight on the output, and `q_bar`,
`v_bar`, `a_bar` are the matching weights on the inputs.

## The adjoint identity

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:adjoint"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:adjoint"
    ```

$$
\bar{\boldsymbol{\tau}}^{\mathsf T} \dot{\boldsymbol{\tau}} = \bar{\boldsymbol{q}}^{\mathsf T} \dot{\boldsymbol{q}} + \bar{\boldsymbol{v}}^{\mathsf T} \dot{\boldsymbol{v}} + \bar{\boldsymbol{a}}^{\mathsf T} \dot{\boldsymbol{a}}
$$

This identity holds to rounding, for any directions. It is how Articulus tests every VJP against its JVP.

## The gradient of a loss

Take a loss on the accelerations of ABA, with a target acceleration $\boldsymbol{a}^\star$:

$$
L(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau}) = \tfrac{1}{2} \left\lVert \boldsymbol{a}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau}) - \boldsymbol{a}^\star \right\rVert^2,
\qquad \boldsymbol{a}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau}) = \mathrm{ABA}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau})
$$

By the chain rule, its gradient is one VJP of ABA, seeded with $\bar{\boldsymbol{a}} = \partial L/\partial \boldsymbol{a}$:

$$
\bar{\boldsymbol{a}} = \boldsymbol{a} - \boldsymbol{a}^\star, \qquad
\frac{\partial L}{\partial \boldsymbol{q}} = \Big(\frac{\partial \boldsymbol{a}}{\partial \boldsymbol{q}}\Big)^{\mathsf T} \bar{\boldsymbol{a}}, \quad
\frac{\partial L}{\partial \boldsymbol{v}} = \Big(\frac{\partial \boldsymbol{a}}{\partial \boldsymbol{v}}\Big)^{\mathsf T} \bar{\boldsymbol{a}}, \quad
\frac{\partial L}{\partial \boldsymbol{\tau}} = \boldsymbol{M}^{-1} \bar{\boldsymbol{a}}
$$

The programs check it with a finite difference along a random direction $(\delta \boldsymbol{q}, \delta \boldsymbol{v}, \delta\boldsymbol{\tau})$:

$$
\frac{L(\boldsymbol{q} \oplus \epsilon\,\delta \boldsymbol{q},\ \boldsymbol{v} + \epsilon\,\delta \boldsymbol{v},\ \boldsymbol{\tau} + \epsilon\,\delta\boldsymbol{\tau}) - L(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau})}{\epsilon}
\approx \Big(\frac{\partial L}{\partial \boldsymbol{q}}\Big)^{\mathsf T}\delta \boldsymbol{q} + \Big(\frac{\partial L}{\partial \boldsymbol{v}}\Big)^{\mathsf T}\delta \boldsymbol{v}
+ \Big(\frac{\partial L}{\partial \boldsymbol{\tau}}\Big)^{\mathsf T}\delta\boldsymbol{\tau}
$$

where $\boldsymbol{q} \oplus \epsilon\,\delta \boldsymbol{q}$ is `integrate(q, dq, eps)`.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:gradient"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:gradient"
    ```

Chained over the steps of a rollout, this is backpropagation through time; [tutorial 9](09-pytorch.md)
lets PyTorch do the chaining.

## Which one to use

![Speed-up of matrix-free RNEA and ABA JVPs and VJPs over forming the dense Jacobian](../benchmarks/figures/products-light.svg#only-light)
![Speed-up of matrix-free RNEA and ABA JVPs and VJPs over forming the dense Jacobian](../benchmarks/figures/products-dark.svg#only-dark)

*From the [benchmarks](../benchmarks/index.md): speed-up of matrix-free RNEA and ABA JVPs/VJPs over forming the dense Jacobian and multiplying.*

| You need | Use |
|---|---|
| the gradient of a scalar loss | a VJP |
| the change along one or a few directions | a JVP |
| the whole matrix (a linearization for MPC, a small `nv`) | the [dense derivatives](05-derivatives.md) |

See the [coverage table](../differentiation/coverage.md) for which algorithms provide dense derivatives, JVPs and VJPs on each backend.

## Next

- [Tutorial 7](07-simd.md): many robots on the CPU.
- The [Differentiation](../differentiation/index.md) section: JVPs and VJPs of kinematics, contacts,
  constrained dynamics and simulation steps.
