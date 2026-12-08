---
title: Articulus Dynamics
hide:
  - navigation
  - toc
---

<div class="articulus-hero" markdown>

![Articulus Dynamics](assets/articulus_logo.png#only-light){ .articulus-hero-logo }
![Articulus Dynamics](assets/articulus_logo_dark.png#only-dark){ .articulus-hero-logo }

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
    #include <random>
    #include <vector>

    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("go2.urdf", options);
    std::mt19937_64 rng(0);
    std::vector<double> q(model.nq()), v(model.nv(), 0.0), tau(model.nv(), 0.0);
    std::vector<double> a(model.nv()), a_out(model.nv()), tau_bar(model.nv()), q_bar(model.nv()), v_bar(model.nv());
    articulus::random_configuration(model, rng, q.data());

    articulus::Workspace<double> workspace(model);
    articulus::VjpWorkspace<double> vjp(model);

    articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());       // forward dynamics
    articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(),         // gradient of |a|^2 / 2
        /* a_bar */ a.data(), a_out.data(), tau_bar.data(), q_bar.data(), v_bar.data());
    ```

=== "PyTorch"

    ```python
    import numpy as np
    import torch
    import articulus as arti
    import articulus.torch as at

    model = arti.load_urdf("panda.urdf", constrain_mimic_joints=True)
    q = torch.tensor(np.stack([arti.random_configuration(model, seed=i) for i in range(64)]))
    v = torch.zeros(64, model.nv, dtype=torch.float64)
    tau = torch.zeros(64, model.nv, dtype=torch.float64, requires_grad=True)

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

## Where to start

| | |
|---|---|
| New to Articulus | [Installation](getting-started/installation.md), then the [Quickstart](getting-started/quickstart.md) and the [Tutorials](tutorials/index.md) |
| Looking for something specific | The [Guides](guides/index.md) and the [FAQ](faq.md) |
| Differentiating through dynamics | [Differentiation](differentiation/index.md) |
| Understanding the algorithms and their derivatives | [Robot dynamics from scratch](mathematics/index.md) |
| Complete programs | [Examples](examples/index.md) |
| The API | [Python API](reference/python/index.md) and [C++ API](reference/index.md) references |
| Changing Articulus | [Contributing](developers/contributing.md) and the [Developer guide](developers/index.md) |

## Use of AI tools

Articulus is developed with the help of LLM coding assistants, for code, tests, derivations and
documentation. We review everything they produce and take full responsibility for the code and the
mathematics. Every algorithm is checked by the test suite against finite differences, closed forms and
Pinocchio. If you find an error, please [open an issue](https://github.com/upatras-lar/articulus/issues).

Articulus is developed at the [Laboratory of Automation and Robotics](https://lar.upatras.gr) of the
University of Patras, under the BSD 3-Clause license.
