# Examples

Fourteen guided examples, each in C++ (`cpp/`) and Python (`python/`) with the same structure and the same numbers,
plus five Python-only examples (15-19, PyTorch):

| # | Example | Topic |
|---|---|---|
| 01 | `basics` | kinematics, Jacobians, center of mass, RNEA/ABA/CRBA and derivatives, cross-checked |
| 02 | `fixed_base_simulation` | ABA simulation of an arm, energy balance |
| 03 | `floating_base_simulation` | a quadruped held up by an external wrench or by penalty ground contacts |
| 04 | `inverse_kinematics` | Newton-Raphson with damped least squares |
| 05 | `inverse_dynamics_control` | computed-torque control with an unmodelled payload |
| 06 | `gravity_compensation` | `g(q) = RNEA(q, 0, 0)`, hold / push / regulate |
| 07 | `floating_base_control` | whole-body inverse dynamics with an actuated free-flyer base |
| 08 | `simd_batch` | many robots at once with packed SIMD |
| 09 | `cuda_batch` | many robots at once on the GPU |
| 10 | `visualize_robot` | animate and inspect a URDF in the browser |
| 11 | `multi_robot_viewer` | view two robots and independent objects in one browser scene |
| 12 | `dynamics_derivatives` | solving for an equilibrium and linearizing the dynamics with `rnea_derivatives`/`aba_derivatives`/`inverse_mass_matrix` |
| 13 | `directional_derivatives_jvp` | one directional derivative at a time, no dense Jacobian (`rnea_jvp`/`mass_matvec`/`aba_jvp`/`inverse_mass_matvec`) |
| 14 | `cotangents_vjp` | backpropagating a loss gradient through the dynamics (`rnea_vjp`/`aba_vjp`/`mass_matvec_vjp`/`inverse_mass_matvec_vjp`) |
| 15 | `pytorch_se3` (Python only) | fitting SE(3) poses, then `aba`/`rnea` through a mixed SE3/SO3/SE2/revolute `Configuration`, with PyTorch (`articulus.torch`) gradients flowing through `loss.backward()` |
| 16 | `pytorch_policy_training` (Python only) | training a small MLP policy through an unrolled `aba`/`rnea` rollout with `torch.optim.Adam`: `aba`/`rnea` as one differentiable layer inside a longer training loop |
| 17 | `pytorch_cuda_dynamics` (Python only) | the CUDA path of `at.aba`/`at.rnea`: identical call signature, entirely device-resident, checked against the CPU path, `torch.autograd.gradcheck`ed on CUDA tensors, and timed per robot at a large batch size |
| 18 | `pytorch_randomized_reaching` (Python only) | Backpropagation through time on robots with their own parameters, using frames, forward mode and a floating base |
| 19 | `pytorch_cuda_graphs` (Python only) | `at.cuda_graph`: a rollout, a whole BPTT step and inverse dynamics captured once as CUDA graphs and replayed, bit-identical to eager and timed both ways |

Every example runs headless, checks its own results (non-zero exit on failure) and, where it makes sense, takes
`--viewer`. How to build and run them, the common options and the design notes are in
[../docs/examples/index.md](../docs/examples/index.md), with one detailed walkthrough page per example in
[../docs/examples/](../docs/examples/). `common.hpp` / `common.py` hold the shared helpers.
