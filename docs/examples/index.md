---
hide:
  - toc
---

# Examples

Eleven self-contained robotics applications across four language folders:
[`examples/cpp`](https://github.com/upatras-lar/articulus/tree/master/examples/cpp) (C++ scalar, SIMD, CUDA),
[`examples/python`](https://github.com/upatras-lar/articulus/tree/master/examples/python) (pure Python + NumPy),
[`examples/pytorch`](https://github.com/upatras-lar/articulus/tree/master/examples/pytorch) (`articulus.torch`), and
[`examples/jax`](https://github.com/upatras-lar/articulus/tree/master/examples/jax) (`articulus.jax` XLA FFI).

Every example runs **headless by default**, prints a concise summary, and **verifies its own results** (exiting
non-zero on failure). Add `--viewer` to watch interactive examples in a browser in real time.

<div class="grid cards" markdown>

-   **01 · Inverse kinematics**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/01_ik.mp4" type="video/mp4">
    </video>

    Damped Gauss–Newton IK on $\mathrm{SE}(3)$ (`frame_pose`, `frame_jacobian`, `SE3::log`, `integrate`, joint limits), including batched GPU IK in PyTorch and JAX.

    <p class="example-gallery-meta"><strong>Robot:</strong> panda · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/01_inverse_kinematics.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/01_inverse_kinematics.py">Python</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/01_inverse_kinematics.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/01_inverse_kinematics.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](01_inverse_kinematics.md)

-   **02 · Inverse-dynamics control**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/02_id_control.mp4" type="video/mp4">
    </video>

    Computed-torque control via `rnea`, with effort saturation and an unmodelled payload, compared side-by-side against plain PD.

    <p class="example-gallery-meta"><strong>Robot:</strong> panda · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/02_inverse_dynamics_control.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/02_inverse_dynamics_control.py">Python</a></p>

    [:octicons-arrow-right-24: Read example](02_inverse_dynamics_control.md)

-   **03 · Floating-base contact simulation**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/03_contact_sim.mp4" type="video/mp4">
    </video>

    Floating-base quadruped standing and crouching on four rigid point contacts via `ContactSet` + `constrained_step` (`Direct` / `Recursive`) under a lateral push.

    <p class="example-gallery-meta"><strong>Robots:</strong> go2, a1 · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/03_contact_simulation.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/03_contact_simulation.py">Python</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/03_contact_simulation.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/03_contact_simulation.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](03_contact_simulation.md)

-   **04 · Zero-copy batched rollouts**

    ![Zero-copy batched rollout throughput](../assets/examples/04_zero_copy_bench-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Zero-copy batched rollout throughput](../assets/examples/04_zero_copy_bench-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    High-throughput batched loops with zero copies and zero allocations: `BatchView`, `cuda::Batch::bind`, contiguous `out=`, and fused `step` / `jax.lax.scan`.

    <p class="example-gallery-meta"><strong>Robots:</strong> go2, panda · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts.cpp">C++ SIMD</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts_cuda.cu">CUDA</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/04_zero_copy_batched_rollouts.py">Python</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/04_zero_copy_batched_rollouts.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/04_zero_copy_batched_rollouts.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](04_zero_copy_batched_rollouts.md)

-   **05 · Trajectory optimization**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/05_trajopt.mp4" type="video/mp4">
    </video>

    Direct shooting trajectory optimization using dense per-step Jacobians via `step_derivatives` (the building block of DDP / iLQR / SQP).

    <p class="example-gallery-meta"><strong>Robot:</strong> panda · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/05_trajectory_optimization.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/05_trajectory_optimization.py">Python</a></p>

    [:octicons-arrow-right-24: Read example](05_trajectory_optimization.md)

-   **06 · JVP: Gauss–Newton through contacts**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/06_jvp_go2.mp4" type="video/mp4">
    </video>

    Constant-memory Levenberg–Marquardt controller tuning through four point contacts using `TangentGroup` / `at.tangent_group(k)` / `jax.vmap(jax.jvp)` + `constrained_step_jvp`.

    <p class="example-gallery-meta"><strong>Robot:</strong> go2 (floating) · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/06_jvp_gauss_newton_contacts.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/06_jvp_gauss_newton_contacts.py">Python</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/06_jvp_gauss_newton_contacts.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/06_jvp_gauss_newton_contacts.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](06_jvp_gauss_newton_contacts.md)

-   **07 · VJP: contact policy + friction cones**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/07_vjp_g1.mp4" type="video/mp4">
    </video>

    Reverse-mode BPTT single-leg balancing policy through `constrained_step_vjp` with exact 6-D foot-wrench cotangents for Coulomb friction-cone and CoM tracking.

    <p class="example-gallery-meta"><strong>Robot:</strong> g1 (floating) · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/07_vjp_contact_policy_friction.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/07_vjp_contact_policy_friction.py">Python</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/07_vjp_contact_policy_friction.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/07_vjp_contact_policy_friction.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](07_vjp_contact_policy_friction.md)

-   **08 · System identification**

    ![System identification parameter recovery](../assets/examples/08_sysid-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![System identification parameter recovery](../assets/examples/08_sysid-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Recovering inertial parameters, joint damping, and Coulomb friction via `joint_torque_regressor` (or analytical `rnea` parameter VJP) and Log-Cholesky SPD optimization.

    <p class="example-gallery-meta"><strong>Robot:</strong> panda · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_system_identification.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/08_system_identification.py">Python</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/08_system_identification.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/08_system_identification.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](08_system_identification.md)

-   **09 · Multi-robot viewer**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/09_multi_robot.mp4" type="video/mp4">
    </video>

    Multi-robot and geometric object visualization in one live browser scene (`--viewer`, `--collision`).

    <p class="example-gallery-meta"><strong>Robots:</strong> go2 + panda · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/cpp/09_multi_robot_viewer.cpp">C++</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/python/09_multi_robot_viewer.py">Python</a></p>

    [:octicons-arrow-right-24: Read example](09_multi_robot_viewer.md)

-   **10 · Domain-randomized learning**

    <video autoplay loop muted playsinline class="example-gallery-media">
      <source src="../assets/examples/10_dr_go2.mp4" type="video/mp4">
    </video>

    Per-robot randomized inertias, gravity, armature, damping, and friction, manifold `Configuration`, and BPTT reaching in PyTorch and JAX.

    <p class="example-gallery-meta"><strong>Robots:</strong> panda, go2 · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/10_pytorch_domain_randomized_learning.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/10_jax_domain_randomized_learning.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](10_pytorch_domain_randomized_learning.md)

-   **11 · Compiled rollouts (CUDA graphs / `jax.jit`)**

    ![Compiled rollout speedup](../assets/examples/11_cuda_graph_speedup-light.svg#only-light){ .example-gallery-media .example-gallery-media--plot }
    ![Compiled rollout speedup](../assets/examples/11_cuda_graph_speedup-dark.svg#only-dark){ .example-gallery-media .example-gallery-media--plot }

    Zero-overhead GPU rollouts and BPTT via `at.cuda_graph` / `torch.compile(..., fullgraph=True)` in PyTorch and `jax.jit` + `jax.lax.scan` in JAX.

    <p class="example-gallery-meta"><strong>Robot:</strong> go2 (floating) · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/11_pytorch_compile_and_cuda_graphs.py">PyTorch</a> · <a href="https://github.com/upatras-lar/articulus/blob/master/examples/jax/11_jax_jit_and_scan.py">JAX</a></p>

    [:octicons-arrow-right-24: Read example](11_pytorch_compile_and_cuda_graphs.md)

</div>

## Building and running

=== "Python"

    ```sh
    python examples/python/06_jvp_gauss_newton_contacts.py
    ```

=== "C++"

    ```sh
    cmake -S . -B build -DARTICULUS_BUILD_EXAMPLES=ON
    cmake --build build -j
    ./build/articulus_example_06_jvp_gauss_newton_contacts
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/06_jvp_gauss_newton_contacts.py
    ```

=== "JAX"

    ```sh
    python examples/jax/06_jvp_gauss_newton_contacts.py
    ```
