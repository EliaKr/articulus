# 6. JVPs and VJPs

Most uses of a derivative multiply it with a vector. Articulus computes those products directly, in one
or two passes over the robot, without ever forming the matrix:

- a **JVP** (Jacobian-vector product, forward mode) gives how the output changes along one input
  direction: $\dot y = J\,\dot x$;
- a **VJP** (vector-Jacobian product, reverse mode) gives how one weighting of the outputs changes with
  every input at once: $\bar x = J^{\mathsf T}\bar y$. This is backpropagation: with $\bar y = \partial
  L/\partial y$ it returns $\partial L/\partial x$, the gradient of a loss.

Both cost about two to three times the algorithm itself, instead of about `nv` times for the matrix (see
[Benchmarks](../benchmarks/results/products.md)).

## JVP: one direction

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:jvp"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:jvp"
    ```

`rnea_jvp` returns `tau` itself and its change `dtau` along `(dq, dv, da)`. Like every derivative in `q`,
`dq` has `nv` entries ([lesson 2](02-configurations.md)).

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

## They are each other's transpose

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:adjoint"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:adjoint"
    ```

This identity holds to rounding, for any directions. It is how Articulus tests every VJP against its JVP.

## The gradient of a loss

A loss on the accelerations of ABA, differentiated with respect to the state and the torques in one call:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/06_jvp_vjp.py:gradient"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/06_jvp_vjp.cpp:gradient"
    ```

Chained over the steps of a rollout, this is backpropagation through time; [lesson 9](09-pytorch.md)
lets PyTorch do the chaining.

## Which one to use

| You need | Use |
|---|---|
| the gradient of a scalar loss | a VJP |
| the change along one or a few directions | a JVP |
| the whole matrix (a linearization for MPC, a small `nv`) | the [dense derivatives](05-derivatives.md) |

Every algorithm has all three, on every backend: see the [coverage table](../differentiation/coverage.md).

## Next

- [Lesson 7](07-simd.md): many robots on the CPU.
- The [Differentiation](../differentiation/index.md) section: JVPs and VJPs of kinematics, contacts,
  constrained dynamics and simulation steps.
