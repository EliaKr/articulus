# Quickstart

Five minutes from a URDF or MJCF to dynamics and gradients. Run from the repository root (the robot files are
in `assets/urdf/`), after [installing](installation.md).

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/quickstart.py"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/quickstart.cpp"
    ```

## What just happened

- **The model** is loaded once and never changes; every function takes it first. A floating base has a
  quaternion in `q`, so `q` has 19 entries and `v` 18 ([why](../tutorials/02-configurations.md)).
- **The workspace** holds scratch memory and cached results. C++ passes it explicitly; Python uses one
  per model unless you pass `workspace=`.
- **`aba_vjp`** returns the gradient of a loss with respect to every input of forward dynamics, in one
  pass over the robot and without building any matrix. Most algorithms provide analytical
  [VJPs and JVPs](../differentiation/index.md) (see the [coverage table](../differentiation/coverage.md)).
- **The batch** evaluates 1024 robots with SIMD instructions on all cores (`articulus.batch` in Python,
  `articulus::simd` in C++). The same exists on CUDA, and as differentiable PyTorch (`articulus.torch`)
  and JAX XLA FFI (`articulus.jax`) operations.

## Where to go next

<div class="grid cards grid-2" markdown>

-   :material-school: **Tutorials**

    ---

    Follow a guided path through models, kinematics, dynamics, analytical derivatives, SIMD and CUDA
    batches, contacts, and PyTorch integration.

    [:octicons-arrow-right-24: Start the tutorials](../tutorials/index.md)

-   :material-function-variant: **Analytical differentiation**

    ---

    Learn when to use dense Jacobians, forward-mode JVPs, or reverse-mode VJPs, and check backend and
    PyTorch coverage across every algorithm.

    [:octicons-arrow-right-24: Differentiation guide](../differentiation/index.md)

-   :material-book-open-variant: **Topic guides**

    ---

    Deep dives into CPU, SIMD, and CUDA execution, contacts and constrained dynamics, simulation loops,
    per-robot parameters, PyTorch, and JAX workflows.

    [:octicons-arrow-right-24: Browse the guides](../guides/index.md)

-   :material-code-tags: **Examples**

    ---

    Complete, runnable C++ and Python programs covering inverse kinematics, control, contact simulation,
    trajectory optimization, system identification, and policy learning.

    [:octicons-arrow-right-24: Explore the examples](../examples/index.md)

</div>
