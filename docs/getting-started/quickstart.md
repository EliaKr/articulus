# Quickstart

Five minutes from a URDF to dynamics and gradients. Run from the repository root (the robot files are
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
  `articulus::simd` in C++). The same exists on CUDA, and as differentiable PyTorch operations.

## Where to go next

<div class="grid cards" markdown>

-   **Learn step by step**

    ---

    Thirteen short [tutorials](../tutorials/index.md), from models to PyTorch on the GPU, contacts, per-robot parameters and `torch.compile`.

-   **Differentiate**

    ---

    [Dense derivatives, JVPs and VJPs](../differentiation/index.md) for every algorithm, on every backend.

-   **Look up a topic**

    ---

    The [guides](../guides/index.md): backends, contacts, constrained dynamics, simulation, Python, PyTorch.

-   **See complete programs**

    ---

    Twenty-three [examples](../examples/index.md): control, inverse kinematics, simulation, policy training, zero-copy batches.

</div>
