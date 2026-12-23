---
title: Articulus Dynamics
hide:
  - navigation
  - toc
---

<div class="articulus-hero" markdown>

![Articulus Dynamics](assets/articulus_logo.png#only-light){ .articulus-hero-logo }
![Articulus Dynamics](assets/articulus_logo_dark.png#only-dark){ .articulus-hero-logo }

**Rigid-body kinematics and dynamics, with analytical derivatives — from one robot on CPU or GPU
to SIMD and massively parallel CUDA batches.**

[Get started](getting-started/quickstart.md){ .md-button .md-button--primary }
[Examples](examples/index.md){ .md-button }
[:fontawesome-brands-youtube: Video](https://youtu.be/jFX26gHlG_Y){ .md-button target="_blank" rel="noopener" }
<span class="md-button articulus-button-soon" aria-disabled="true" title="Preprint coming soon on arXiv">:material-file-document-outline: Paper (arXiv soon)</span>

</div>

=== "Python"

    ```python
    import numpy as np
    import articulus as arti

    model = arti.load_urdf("panda.urdf", constrain_mimic_joints=True)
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
    options.constrain_mimic_joints = true;
    const auto model = articulus::urdf::load_file("panda.urdf", options);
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
    import torch
    import articulus as arti
    import articulus.torch as at

    model = arti.load_urdf("panda.urdf", constrain_mimic_joints=True)
    q = torch.tensor(arti.random_configuration(model, seed=0)).unsqueeze(0).requires_grad_()
    v = torch.zeros(1, model.nv, dtype=torch.float64, requires_grad=True)
    tau = torch.zeros(1, model.nv, dtype=torch.float64, requires_grad=True)

    a = at.aba(model, q, v, tau)                  # forward dynamics, (batch, nv) on CPU or CUDA
    (0.5 * a.square().sum()).backward()           # gradient of |a|^2 / 2 via analytical VJP
    ```

=== "JAX"

    ```python
    import jax, jax.numpy as jnp
    import articulus as arti
    import articulus.jax as aj

    model = arti.load_urdf("panda.urdf", constrain_mimic_joints=True)
    q = jnp.asarray(arti.random_configuration(model, seed=0))
    v, tau = jnp.zeros(model.nv), jnp.zeros(model.nv)

    loss = lambda q, v, tau: 0.5 * jnp.sum(aj.aba(model, q, v, tau) ** 2)
    dq, dv, dtau = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(q, v, tau)  # XLA FFI on CPU SIMD or CUDA
    ```

## See it in action

<div class="grid cards" markdown>

-   **Humanoid push-recovery (VJP + friction cones)**

    <video autoplay loop muted playsinline style="width:100%; border-radius:6px; display:block; margin:0.5rem 0;">
      <source src="assets/examples/07_vjp_g1.mp4" type="video/mp4">
    </video>

    Causal closed-loop SE(3) MLP on Unitree G1 differentiating through the 6-D ground-reaction wrench.

    [:octicons-arrow-right-24: Example 07](examples/07_vjp_contact_policy_friction.md)

-   **Quadruped balance through contacts (JVP)**

    <video autoplay loop muted playsinline style="width:100%; border-radius:6px; display:block; margin:0.5rem 0;">
      <source src="assets/examples/06_jvp_go2.mp4" type="video/mp4">
    </video>

    Forward-mode multi-tangent JVP Gauss–Newton on Unitree Go2 with $O(1)$ horizon memory.

    [:octicons-arrow-right-24: Example 06](examples/06_jvp_gauss_newton_contacts.md)

-   **Trajectory optimization (dense derivatives)**

    <video autoplay loop muted playsinline style="width:100%; border-radius:6px; display:block; margin:0.5rem 0;">
      <source src="assets/examples/05_trajopt.mp4" type="video/mp4">
    </video>

    Direct shooting on Franka Panda tracking a 3-D sinusoidal path with analytical dense Jacobians.

    [:octicons-arrow-right-24: Example 05](examples/05_trajectory_optimization.md)

-   **SE(3) inverse kinematics**

    <video autoplay loop muted playsinline style="width:100%; border-radius:6px; display:block; margin:0.5rem 0;">
      <source src="assets/examples/01_ik.mp4" type="video/mp4">
    </video>

    Damped Gauss–Newton on the configuration manifold solving end-effector poses on Franka Panda.

    [:octicons-arrow-right-24: Example 01](examples/01_inverse_kinematics.md)

-   **Domain-randomized Go2 batch**

    <video autoplay loop muted playsinline style="width:100%; border-radius:6px; display:block; margin:0.5rem 0;">
      <source src="assets/examples/10_dr_go2.mp4" type="video/mp4">
    </video>

    Batched floating-base quadrupeds with randomized masses, inertias, and gravity trained end-to-end.

    [:octicons-arrow-right-24: Example 10](examples/10_pytorch_domain_randomized_learning.md)

-   **Inverse-dynamics control (RNEA)**

    <video autoplay loop muted playsinline style="width:100%; border-radius:6px; display:block; margin:0.5rem 0;">
      <source src="assets/examples/02_id_control.mp4" type="video/mp4">
    </video>

    Computed-torque RNEA tracking vs plain joint PD on Franka Panda under an unmodelled 1 kg payload.

    [:octicons-arrow-right-24: Example 02](examples/02_inverse_dynamics_control.md)

</div>

All clips are recorded directly from the built-in [browser viewer](guides/viewer.md), which streams one robot or a whole scene from C++ or Python while your program runs.

## Highlights

<div class="grid cards" markdown>

-   :material-cpu-64-bit: **One implementation, three backends**

    ---

    Scalar CPU, packed SIMD lanes, and multi-regime CUDA (cooperative warp/block kernels at small
    batches, thread-per-robot at large batches) all run the same single-source templates, in single
    and double precision, with the same batch layout.

    [:octicons-arrow-right-24: Backends](guides/backends.md)

-   :material-function-variant: **Derivatives of everything**

    ---

    Closed-form dense derivatives, JVPs and VJPs of kinematics, dynamics, model and inertial
    parameters, contacts, constrained dynamics and simulation steps, on every backend.

    [:octicons-arrow-right-24: Differentiation](differentiation/index.md)

-   :material-fire: **Made for learning pipelines**

    ---

    Differentiable PyTorch (`articulus.torch`) and JAX XLA FFI (`articulus.jax`) operations with
    analytical forward and reverse passes, per-robot parameters for domain randomization,
    CUDA graphs, `torch.compile`, and `jax.jit`/`vmap`/`lax.scan`.

    [:octicons-arrow-right-24: ML pipelines](guides/pytorch.md)

-   :material-speedometer: **Fast**

    ---

    State-of-the-art performance or better on scalar CPU, batched CPU and GPU, benchmarked against
    Pinocchio, GRiD, frax and Bard.

    [:octicons-arrow-right-24: Benchmarks](benchmarks/index.md)

-   :material-robot-industrial: **Real robots**

    ---

    URDF and MuJoCo XML (MJCF) loading, floating bases, mimic joints in every algorithm (ABA
    included), contacts, armature, damping and friction.

    [:octicons-arrow-right-24: Topic guides](guides/index.md)

-   :material-package-variant-closed: **No dependencies**

    ---

    A header-only C++17 core. Python wheels for CPU and CUDA 12/13, and a browser viewer.

    [:octicons-arrow-right-24: Installation](getting-started/installation.md)

</div>

## Where to start

| | |
|---|---|
| New to Articulus | [Installation](getting-started/installation.md), then the [Quickstart](getting-started/quickstart.md) and the [Tutorials](tutorials/index.md) |
| Looking for something specific | The [Guides](guides/index.md) and the [FAQ](faq.md) |
| Differentiating through dynamics | [Differentiation](differentiation/index.md) |
| Understanding the algorithms and their derivatives | [Mathematics](mathematics/index.md) ([Algorithms & references](mathematics/algorithms.md), [course](mathematics/course.md)) |
| Paper, guides & overview video | Preprint (*arXiv soon*), [Mathematics PDF](articulus_math.pdf), [Implementation PDF](articulus_implementation.pdf), and the [overview video](https://youtu.be/jFX26gHlG_Y) |
| Complete programs | [Examples](examples/index.md) |
| The API | [Python API](reference/python/index.md) and [C++ API](reference/index.md) references |
| Changing Articulus | [Contributing](developers/contributing.md) and the [Developer guide](developers/index.md) |

Articulus is developed at the [Laboratory of Automation and Robotics](https://lar.upatras.gr) of the
University of Patras, under the BSD 3-Clause license.
