---
title: Articulus Dynamics
hide:
  - navigation
  - toc
---

<div class="articulus-hero" markdown>

![Articulus Dynamics](assets/articulus_logo.png){ .articulus-hero-logo }

**Rigid-body kinematics and dynamics, with analytical derivatives, for one robot, a SIMD batch, or
thousands of robots on the GPU.**

[Get started](getting-started/quickstart.md){ .md-button .md-button--primary }
[Tutorials](tutorials/index.md){ .md-button }
[GitHub](https://github.com/upatras-lar/articulus){ .md-button }

</div>

=== "Python"

    ```python
    import numpy as np
    import articulus as arti

    model = arti.load_urdf("go2.urdf", free_floating_base=True)
    q = arti.random_configuration(model, seed=0)
    v, tau = np.zeros(model.nv), np.zeros(model.nv)

    a = arti.aba(model, q, v, tau)                                   # forward dynamics
    a, tau_bar, q_bar, v_bar = arti.aba_vjp(model, q, v, tau, a)     # gradient of |a|^2 / 2
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/aba_vjp.hpp>
    #include <articulus/articulus.hpp>

    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("go2.urdf", options);
    articulus::Workspace<double> workspace(model);
    articulus::VjpWorkspace<double> vjp(model);

    articulus::aba(model, workspace, q, v, tau, a);                     // forward dynamics
    articulus::aba_vjp(model, workspace, vjp, q, v, tau, /* a_bar */ a, // gradient of |a|^2 / 2
        a_out, tau_bar, q_bar, v_bar);
    ```

=== "PyTorch"

    ```python
    import articulus.torch as at

    a = at.aba(model, q, v, tau)        # (batch, nv) tensors, CPU or CUDA
    a.square().sum().backward()         # gradients from the analytical VJPs
    ```

<div class="grid cards" markdown>

-   :material-cpu-64-bit: **One implementation, three backends**

    ---

    Scalar CPU, packed SIMD lanes and CUDA run the same algorithm templates, in single and double
    precision, with the same batch layout.

    [:octicons-arrow-right-24: Backends](concepts/backends.md)

-   :material-function-variant: **Derivatives of everything**

    ---

    Closed-form dense derivatives, JVPs and VJPs of kinematics, dynamics, contacts, constrained
    dynamics and simulation steps, on every backend.

    [:octicons-arrow-right-24: Differentiation](differentiation/index.md)

-   :material-fire: **Made for learning pipelines**

    ---

    Differentiable PyTorch operations with analytical backward passes, per-robot parameters for domain
    randomization, CUDA graphs and `torch.compile`.

    [:octicons-arrow-right-24: ML pipelines](differentiation/ml.md)

-   :material-speedometer: **Fast**

    ---

    State-of-the-art performance or better on scalar CPU, batched CPU and GPU, benchmarked against
    Pinocchio, GRiD, frax and Bard.

    [:octicons-arrow-right-24: Benchmarks](benchmarks/index.md)

-   :material-robot-industrial: **Real robots**

    ---

    URDF loading, floating bases, mimic joints in every algorithm (ABA included), contacts, armature,
    damping and friction.

    [:octicons-arrow-right-24: Guides](guides/index.md)

-   :material-package-variant-closed: **No dependencies**

    ---

    A header-only C++17 core. Python wheels for CPU and CUDA 12/13, and a browser viewer.

    [:octicons-arrow-right-24: Installation](getting-started/installation.md)

</div>

## See it

![Go2, the Panda arm, a box and a cylinder in the Articulus viewer](assets/viewer/multi-robot.webp)

The [browser viewer](guides/viewer.md) shows one robot or a whole scene, from C++ or Python, while your
program runs.

## Benchmarks

![Time per batch of RNEA, ABA, the ABA derivatives and the ABA VJP on every backend](benchmarks/figures/batch-light.svg#only-light)
![Time per batch of RNEA, ABA, the ABA derivatives and the ABA VJP on every backend](benchmarks/figures/batch-dark.svg#only-dark)

Time per batch of robots on an 8-core desktop CPU and an RTX 3080, with Pinocchio on the same number of
threads for reference. The [benchmark report](benchmarks/index.md) has every algorithm, robot and batch size, and
comparisons with GRiD, frax and Bard.

## Where to start

| | |
|---|---|
| New to Articulus | [Installation](getting-started/installation.md), then the [Quickstart](getting-started/quickstart.md) and the [Tutorials](tutorials/index.md) |
| Looking for something specific | The [Guides](guides/index.md) and the [FAQ](faq.md) |
| Differentiating through dynamics | [Differentiation](differentiation/index.md) |
| Complete programs | [Examples](examples/index.md) |
| The API | [C++ reference](reference/index.md) |
| Changing Articulus | [Contributing](developers/contributing.md) and the [Developer guide](developers/index.md) |

## Use of AI tools

Articulus is developed with the help of LLM coding assistants, for code, tests, derivations and
documentation. We review everything they produce and take full responsibility for the code and the
mathematics. Every algorithm is checked by the test suite against finite differences, closed forms and
Pinocchio. If you find an error, please [open an issue](https://github.com/upatras-lar/articulus/issues).

Articulus is developed at the [Laboratory of Automation and Robotics](https://lar.upatras.gr) of the
University of Patras, under the BSD 3-Clause license.
