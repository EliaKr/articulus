# Examples

Eleven self-contained robotics applications organized across four language folders:

- [`examples/cpp`](https://github.com/upatras-lar/articulus/tree/master/examples/cpp) — native C++ (scalar, SIMD, CUDA)
- [`examples/python`](https://github.com/upatras-lar/articulus/tree/master/examples/python) — pure Python (`articulus`, `articulus.batch`, NumPy — no ML framework required)
- [`examples/pytorch`](https://github.com/upatras-lar/articulus/tree/master/examples/pytorch) — PyTorch (`articulus.torch` on CPU and CUDA)
- [`examples/jax`](https://github.com/upatras-lar/articulus/tree/master/examples/jax) — JAX (`articulus.jax` XLA FFI on CPU SIMD and CUDA)

Every example runs **headless by default**, prints a concise summary, and **verifies its own results** (exiting
non-zero on failure), so they double as end-to-end integration tests. Add `--viewer` to watch interactive
examples in a browser in real time.

| # | Example | Source | Robot | What it shows |
|---|---|---|---|---|
| 01 | [Inverse kinematics](01_inverse_kinematics.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/01_inverse_kinematics.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/01_inverse_kinematics.py) · [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/01_inverse_kinematics.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/01_inverse_kinematics.py) | panda | Damped Gauss–Newton IK on $\mathrm{SE}(3)$ (`frame_pose`, `frame_jacobian`, `SE3::log`, `integrate`, joint limits), including batched GPU IK in PyTorch and JAX. |
| 02 | [Inverse-dynamics control](02_inverse_dynamics_control.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/02_inverse_dynamics_control.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/02_inverse_dynamics_control.py) | panda | Computed-torque control via `rnea`, with effort saturation and an unmodelled payload, compared side-by-side against plain PD. |
| 03 | [Floating-base contact simulation](03_contact_simulation.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/03_contact_simulation.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/03_contact_simulation.py) · [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/03_contact_simulation.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/03_contact_simulation.py) | go2, a1 | Floating-base quadruped standing and crouching on four rigid point contacts via `ContactSet` + `constrained_step` (`Direct` / `Recursive` solver) under a lateral push. |
| 04 | [Zero-copy batched rollouts](04_zero_copy_batched_rollouts.md) | [C++ SIMD](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts.cpp) · [C++ CUDA](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts_cuda.cu) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/04_zero_copy_batched_rollouts.py) · [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/04_zero_copy_batched_rollouts.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/04_zero_copy_batched_rollouts.py) | go2, panda | High-throughput batched loops with zero copies and zero allocations: `BatchView`, `cuda::Batch::bind`, contiguous NumPy / PyTorch `out=`, and fused `step` / `jax.lax.scan`. |
| 05 | [Trajectory optimization](05_trajectory_optimization.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/05_trajectory_optimization.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/05_trajectory_optimization.py) | panda | Direct shooting trajectory optimization using dense per-step Jacobians via `step_derivatives` (the building block of DDP / iLQR / SQP). |
| 06 | [JVP: Gauss–Newton through contacts](06_jvp_gauss_newton_contacts.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/06_jvp_gauss_newton_contacts.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/06_jvp_gauss_newton_contacts.py) · [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/06_jvp_gauss_newton_contacts.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/06_jvp_gauss_newton_contacts.py) | go2 (floating) | Constant-memory Levenberg–Marquardt controller tuning through four point contacts using `TangentGroup` / `at.tangent_group(k)` / `jax.vmap(jax.jvp)` + `constrained_step_jvp`, accumulating $\boldsymbol{J}^{\mathsf T}\boldsymbol{J}$ on the fly with zero tape. |
| 07 | [VJP: contact policy + friction cones](07_vjp_contact_policy_friction.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/07_vjp_contact_policy_friction.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/07_vjp_contact_policy_friction.py) · [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/07_vjp_contact_policy_friction.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/07_vjp_contact_policy_friction.py) | g1 (floating) | Reverse-mode BPTT single-leg balancing policy through `constrained_step_vjp` with exact 6-D foot-wrench cotangents $\bar{\boldsymbol{\lambda}}_t$ for Coulomb friction-cone + foot-moment penalties and CoM tracking. |
| 08 | [System identification](08_system_identification.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_system_identification.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/08_system_identification.py) · [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/08_system_identification.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/08_system_identification.py) | panda | Recovering inertial parameters, joint damping, and Coulomb friction from noisy observations via `joint_torque_regressor` (or analytical `rnea` parameter VJP) and physically consistent Log-Cholesky SPD optimization (`log_cholesky_to_inertial_params`). |
| 09 | [Multi-robot viewer](09_multi_robot_viewer.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/09_multi_robot_viewer.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/09_multi_robot_viewer.py) | go2 + panda | Multi-robot and geometric object visualization in one live browser scene (`--viewer`, `--collision`). |
| 10 | [Domain-randomized learning (PyTorch & JAX)](10_pytorch_domain_randomized_learning.md) | [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/10_pytorch_domain_randomized_learning.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/10_jax_domain_randomized_learning.py) | panda, go2 | Per-robot randomized inertias, gravity, armature, damping, and friction, manifold `Configuration`, and BPTT reaching in PyTorch and JAX. |
| 11 | [Compiled rollouts (`torch.compile` / CUDA graphs / `jax.jit`)](11_pytorch_compile_and_cuda_graphs.md) | [PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/11_pytorch_compile_and_cuda_graphs.py) · [JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/11_jax_jit_and_scan.py) | go2 (floating) | Zero-overhead GPU rollouts and BPTT via `at.cuda_graph` / `torch.compile(..., fullgraph=True)` in PyTorch and `jax.jit` + `jax.lax.scan` in JAX, verified and timed against eager mode. |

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
