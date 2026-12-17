---
hide:
  - toc
---

# Tutorials

Thirteen short, hands-on tutorials taking you from loading a URDF model to differentiating batched
dynamics on the GPU with contacts, per-robot parameters, PyTorch, and JAX.

Every tutorial is a complete, self-checking program built around the Unitree Go2 or Panda models in
`assets/urdf/` (run from the repository root). All non-ML tutorials are shown in both Python and C++ —
pick a language tab and your choice persists across pages.

<div class="grid cards" markdown>

-   **01 · Load a Robot**

    ![The Unitree Go2 quadruped model](../assets/viewer/go2.webp){ .example-gallery-media }

    Load Go2 or Panda from URDF and MJCF, inspect bodies, frames, and coordinates, or build a robot from scratch in code.

    [:octicons-arrow-right-24: Start tutorial 1](01-models.md)

-   **02 · Move on a Manifold**

    ![Manifold integration vs naive addition](../assets/tutorials/02_manifold_integrate-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Manifold integration vs naive addition](../assets/tutorials/02_manifold_integrate-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Why `q` and `v` have different sizes — step and compare floating-base poses cleanly with `integrate` and `difference`.

    [:octicons-arrow-right-24: Start tutorial 2](02-configurations.md)

-   **03 · Track Poses, Feet & Jacobians**

    ![Forward kinematics, CoM and foot Jacobian](../assets/tutorials/03_go2_kinematics-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Forward kinematics, CoM and foot Jacobian](../assets/tutorials/03_go2_kinematics-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Compute body and frame poses, velocities, accelerations, Jacobians, and center of mass while reusing one workspace.

    [:octicons-arrow-right-24: Start tutorial 3](03-kinematics.md)

-   **04 · Simulate Your Robot**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/tutorials/04_free_fall.mp4" type="video/mp4">
    </video>

    Compute torques with RNEA, accelerations with ABA, mass matrices with CRBA, and run your first semi-implicit Euler loop.

    [:octicons-arrow-right-24: Start tutorial 4](04-dynamics.md)

-   **05 · Differentiate Dynamics**

    ![Finite-difference verification and derivative cost](../assets/tutorials/05_derivatives_fd-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Finite-difference verification and derivative cost](../assets/tutorials/05_derivatives_fd-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Get analytical derivatives of RNEA, ABA, and external forces, verify with finite differences, and linearize a step for MPC.

    [:octicons-arrow-right-24: Start tutorial 5](05-derivatives.md)

-   **06 · Skip the Matrix: JVPs & VJPs**

    ![Matrix-free JVP and VJP speed-up over dense Jacobians](../benchmarks/figures/products-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Matrix-free JVP and VJP speed-up over dense Jacobians](../benchmarks/figures/products-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Compute directional derivatives and loss gradients in $O(N_b)$ without ever materializing a dense Jacobian.

    [:octicons-arrow-right-24: Start tutorial 6](06-jvp-vjp.md)

-   **07 · Scale Up on CPU (SIMD)**

    ![Go2 ABA latency across scalar CPU, SIMD, and CUDA](../assets/tutorials/07_simd_cuda_crossover-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Go2 ABA latency across scalar CPU, SIMD, and CUDA](../assets/tutorials/07_simd_cuda_crossover-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Run hundreds to thousands of robots in parallel on your CPU with AVX2 packed lanes, threads, and zero-copy views.

    [:octicons-arrow-right-24: Start tutorial 7](07-simd.md)

-   **08 · Go Fast on GPU (CUDA)**

    ![Zero-copy CUDA bind and out= throughput](../assets/examples/04_zero_copy_bench-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Zero-copy CUDA bind and out= throughput](../assets/examples/04_zero_copy_bench-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Accelerate everything from single-robot MPC to massive RL batches on GPU with `DeviceModel`, multi-regime kernels, and `bind`.

    [:octicons-arrow-right-24: Start tutorial 8](08-cuda.md)

-   **09 · Train with PyTorch**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/10_dr_learning.mp4" type="video/mp4">
    </video>

    Plug differentiable CPU & CUDA dynamics into autograd, backpropagate through rollouts, and compile full graphs with `torch.compile`.

    [:octicons-arrow-right-24: Start tutorial 9](09-pytorch.md)

-   **10 · Compile & Roll Out in JAX**

    ![JAX jit and lax.scan GPU speed-up](../assets/examples/11_jax_jit_speedup-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![JAX jit and lax.scan GPU speed-up](../assets/examples/11_jax_jit_speedup-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Call native CPU SIMD and CUDA XLA FFI kernels inside `jit`, `lax.scan` BPTT rollouts, `vmap`, and `jacfwd`.

    [:octicons-arrow-right-24: Start tutorial 10](10-jax.md)

-   **11 · Stand, Push & Impact**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/03_contact_sim.mp4" type="video/mp4">
    </video>

    Apply contact forces and solve constrained forward dynamics (`constrained_aba`, `impulse_dynamics`) on CPU, SIMD, and CUDA.

    [:octicons-arrow-right-24: Start tutorial 11](11-contacts.md)

-   **12 · Randomize Every Robot**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/10_dr_go2.mp4" type="video/mp4">
    </video>

    Give every robot in a batch its own masses, inertias, placements, gravity, and friction for domain randomization and SysID.

    [:octicons-arrow-right-24: Start tutorial 12](12-parameters.md)

-   **13 · Watch It in Your Browser**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/09_multi_robot.mp4" type="video/mp4">
    </video>

    Inspect URDF/MJCF models and animate single- or multi-robot scenes with geometric shapes right in your browser.

    [:octicons-arrow-right-24: Start tutorial 13](13-viewer.md)

</div>

Before you start, [install Articulus](../getting-started/installation.md). Every tutorial links to its
complete program in
[`docs/tutorials/code/`](https://github.com/upatras-lar/articulus/tree/master/docs/tutorials/code). The code
blocks on each page also form a continuous program: copy them in order from top to bottom to run the whole
tutorial (in C++, close `main()` with `}` at the end, or download the linked `.cpp`/`.cu` file).

!!! tip "Compiling the C++ programs"

    Every C++ tutorial is one file that includes `<articulus/articulus.hpp>` and links `articulus::io` (URDF and MJCF loaders).
    The programs also include
    [`tutorial.hpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/tutorial.hpp),
    from the same folder: a few helpers to print and check results (`tutorial::allclose`,
    `tutorial::times`, ...), like NumPy does in the Python programs. They are not part of Articulus.
    In a CMake project that found an installed Articulus (see
    [Installation](../getting-started/installation.md)):

    ```cmake
    add_executable(tutorial 01_models.cpp)
    target_link_libraries(tutorial PRIVATE articulus::articulus articulus::io)
    ```

    - Tutorials 7, 11 and 12 run fastest built with `-march=native`. The SIMD backend comes with
      `articulus::articulus`.
    - Tutorials 8, 11 and 12 have `.cu` programs that link `articulus::cuda`.
    - Tutorial 13 links `articulus::viewer`.
