---
hide:
  - toc
---

# User guide

Everything you need to model robots, simulate and differentiate dynamics, and scale across CPU SIMD, CUDA, PyTorch, and JAX.

<div class="grid cards grid-2" markdown>

-   :material-school-outline: **Tutorials**

    ---

    Thirteen short, runnable Python & C++ walkthroughs from loading your first URDF to GPU batches, PyTorch, JAX, contacts, and per-robot parameters.

    [:octicons-arrow-right-24: Start the tutorials](../tutorials/index.md)

-   :material-robot-industrial-outline: **Core & Modeling**

    ---

    Models (URDF & MJCF), manifold configurations, frames & state layout, workspaces, mimic joints, centroidal dynamics, contacts & constrained dynamics, simulation steps, and per-robot parameters / SysID.

    [:octicons-arrow-right-24: Models, URDF & MJCF](models.md) · [:octicons-arrow-right-24: Contacts](contacts.md) · [:octicons-arrow-right-24: Parameters](parameters.md)

-   :material-function-variant: **Differentiation**

    ---

    Closed-form analytical dense Jacobians, forward-mode JVPs, and reverse-mode VJPs across every backend, plus kinematics/manifold derivatives and the full coverage matrix.

    [:octicons-arrow-right-24: Analytical derivatives](../differentiation/index.md) · [:octicons-arrow-right-24: Coverage](../differentiation/coverage.md)

-   :material-chip: **Backends, ML & Tools**

    ---

    Execution backends (scalar CPU, SIMD, CUDA) and precision, native Python bindings, PyTorch (`articulus.torch` + `torch.compile` + CUDA graphs), JAX (`articulus.jax` XLA FFI), the browser viewer, and runtime checks.

    [:octicons-arrow-right-24: Backends](../guides/backends.md) · [:octicons-arrow-right-24: PyTorch](pytorch.md) · [:octicons-arrow-right-24: JAX](jax.md)

</div>

Looking for the mathematical derivations or the 12-lesson *Robot dynamics from scratch* course? See the [Mathematics](../mathematics/index.md) tab.
