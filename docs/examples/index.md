# Examples

`examples/cpp` and `examples/python` hold the same sixteen programs in both languages (01-14, 20 and 21), plus
seven Python-only examples (15-19, 22 and 23, PyTorch -- there is no C++ port, since PyTorch is a Python library).
Each one runs **headless by default**, prints a short table, and **checks its own results** (the exit status is
non-zero if a check fails), so they double as integration tests. Add `--viewer` to watch a run in a browser, in
real time (the batch examples 08, 09, 20 and 21, and the derivative examples 12-19, 22 and 23, have nothing to show).

Each row below links to a detailed walkthrough: what the example demonstrates and why,
the key API calls in the order the code makes them, what the printed output and checks mean, and a variant or two
worth trying.

| # | Example | Source | Robot | What it shows |
|---|---|---|---|---|
| 01 | [Basics](01_basics.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/01_basics.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/01_basics.py) | any (go2 default, floating) | Load a URDF; forward kinematics, frame Jacobian and its time derivative, center of mass, RNEA/ABA/CRBA and their derivatives, each checked against an identity or a finite difference. |
| 02 | [Fixed-base simulation](02_fixed_base_simulation.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/02_fixed_base_simulation.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/02_fixed_base_simulation.py) | panda | ABA + semi-implicit Euler; a damped swinging arm whose energy balance (kinetic + potential + dissipated) is verified. |
| 03 | [Floating-base simulation](03_floating_base_simulation.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/03_floating_base_simulation.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/03_floating_base_simulation.py) | go2, a1 | A free base needs support. `--support gantry`: an external wrench on the base (weight support at the center of mass + a soft spring). `--support ground`: spring-damper penalty contacts with stiction at the feet, applied as generalized forces through the foot Jacobians, while the legs crouch under PD control. |
| 04 | [Inverse kinematics](04_inverse_kinematics.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_inverse_kinematics.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/04_inverse_kinematics.py) | panda | Newton-Raphson with damped least squares: pose error from the SO(3) logarithm, `frame_jacobian`, step with `integrate`, clamped to the joint limits. Quadratic convergence in about 6-12 iterations. |
| 05 | [Inverse-dynamics control](05_inverse_dynamics_control.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/05_inverse_dynamics_control.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/05_inverse_dynamics_control.py) | panda | Computed-torque control, $\boldsymbol{\tau}=\mathrm{RNEA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a}_{\mathrm{ref}}+\boldsymbol{K}_p \boldsymbol{e}+\boldsymbol{K}_d\dot{\boldsymbol{e}})$, with effort saturation and an unmodelled payload, against a plain PD controller. |
| 06 | [Gravity compensation](06_gravity_compensation.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/06_gravity_compensation.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/06_gravity_compensation.py) | panda | $\boldsymbol{g}(\boldsymbol{q})=\mathrm{RNEA}(\boldsymbol{q},0,0)$: the arm floats without drift, coasts after a push, and is regulated to a target by PD on top of $\boldsymbol{g}(\boldsymbol{q})$. |
| 07 | [Floating-base control](07_floating_base_control.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/07_floating_base_control.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/07_floating_base_control.py) | go2, a1 | Whole-body ID on a free-flyer whose six base coordinates are actuated: $\boldsymbol{\tau}_{0:6}$ is the base wrench and $\boldsymbol{\tau}_{6:}$ the leg torques; a 6D base trajectory with swinging legs, and a push the controller does not know about. |
| 08 | [SIMD batch](08_simd_batch.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_simd_batch.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/08_simd_batch.py) | any (go2 default) | N robots at once with packed SIMD (`--robots`, `--threads`): RNEA, CRBA, a frame Jacobian and an ABA round trip on random states, checked against the scalar algorithms and timed against a scalar loop. |
| 09 | [CUDA batch](09_cuda_batch.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/09_cuda_batch.cu)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/09_cuda_batch.py) | any (go2 default) | The same workload on the GPU: upload once, launch asynchronously, download what is needed; timings of the kernels and of the transfers. Needs a CUDA build and device (it reports and exits successfully without one). |
| 10 | [Visualize a robot](10_visualize_robot.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/10_visualize_robot.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/10_visualize_robot.py) | any (go2 default) | Animate every joint of a robot (`--floating` adds a free base) and view it with `--viewer`; `--collision` shows the collision geometry. Use it to check that a URDF loads as intended. |
| 11 | [Multi-robot viewer](11_multi_robot_viewer.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/11_multi_robot_viewer.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/11_multi_robot_viewer.py) | go2 or a1 plus panda | Put two different robot models and independent box/cylinder objects in one viewer scene; animate body poses, a whole-model placement, and an object pose together. |
| 12 | [Dynamics derivatives](12_dynamics_derivatives.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/12_dynamics_derivatives.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/12_dynamics_derivatives.py) | panda | `rnea_derivatives`/`aba_derivatives`/`inverse_mass_matrix` used for something, not just checked in isolation: Newton-Raphson solves for a gravity/torque equilibrium using `dtau_dq`, `aba_derivatives` linearizes the dynamics about it and predicts a perturbed acceleration to $O(h^2)$, and `ddq_dtau` is cross-checked against `inverse_mass_matrix`'s `Minv`. |
| 13 | [Directional derivatives (JVP)](13_directional_derivatives_jvp.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/13_directional_derivatives_jvp.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/13_directional_derivatives_jvp.py) | go2, a1 | `rnea_jvp`/`mass_matvec`/`aba_jvp`/`inverse_mass_matvec`: one directional derivative at a time, in $O(N_b)$, with no dense Jacobian or mass matrix ever assembled; checked against finite differences and against the dense algorithms on a floating base. |
| 14 | [Cotangents (VJP)](14_cotangents_vjp.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/14_cotangents_vjp.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/14_cotangents_vjp.py) | panda | `rnea_vjp`/`aba_vjp`/`mass_matvec_vjp`/`inverse_mass_matvec_vjp`: backpropagate a scalar loss's gradient through the dynamics, the way a differentiable-simulation or trajectory-optimization pipeline would, verified with the same numerical gradient check and adjoint-identity check the test suite uses. |
| 15 | [PyTorch: SE(3) poses](15_pytorch_se3.md) (Python only) | [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/15_pytorch_se3.py) | n/a | `articulus.torch`: fit two unknown SE(3) poses by Adam on the `log6` residual between their composition and a target pose, with ordinary `loss.backward()` — the quaternion storage never carries a gradient (see the [PyTorch guide](../guides/pytorch.md#differentiable-se3-poses-pytorch) and the guide's SE(3)-derivative sections). Part 2 differentiates `aba`/`rnea` themselves through an `at.Configuration` with one joint of each manifold kind (SE3 base, SO3 ball, SE2 planar) plus a revolute hinge. Checked with `torch.autograd.gradcheck` throughout, and against the target's own point action. |
| 16 | [PyTorch: policy training](16_pytorch_policy_training.md) (Python only) | [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/16_pytorch_policy_training.py) | panda | A small MLP policy learns a torque correction on top of `g(q) - K_d v`, applied through `aba` and a semi-implicit Euler step for a short rollout; `loss.backward()` reaches every `aba`/`rnea` call in the unrolled graph and trains the policy's weights with `torch.optim.Adam` toward a position target, checked against a finite difference of the rollout loss and against held-out starting states. |
| 17 | [PyTorch: CUDA dynamics](17_pytorch_cuda_dynamics.md) (Python only) | [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/17_pytorch_cuda_dynamics.py) | panda, a floating base | `at.aba`/`at.rnea` on CUDA tensors instead of CPU ones: identical call signature, entirely device-resident (no host round trip), enqueued on PyTorch's own current CUDA stream. Part 2 covers `at.Configuration` on CUDA for a floating-base model: a CPU-built one is refused next to CUDA `v`/`tau` and moved explicitly with `Configuration.to("cuda")` (gradients reach the CPU leaves), and an all-CUDA one (every block CUDA-built, e.g. `at.SE3.exp(xi.cuda())`) is device-resident like a plain CUDA tensor. Checked against the CPU path, `torch.autograd.gradcheck`ed on CUDA tensors, and timed per robot against the CPU path at a large batch size. Needs a CUDA build and device for both articulus and PyTorch (reports and exits successfully without one, like example 09). |
| 18 | [PyTorch: randomized reaching](18_pytorch_randomized_reaching.md) (Python only) | [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/18_pytorch_randomized_reaching.py) | panda, go2 | Backpropagation through time on robots that each have their own masses, gravity, armature, damping and friction, with a loss on an end effector through `at.frame_placement` and `at.frame_velocity`; also resets of some robots, values shared through the model, forward mode from the analytical JVPs, and a foot pose and the center of mass through `at.Configuration`. |
| 19 | [PyTorch: CUDA graphs](19_pytorch_cuda_graphs.md) (Python only) | [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/19_pytorch_cuda_graphs.py) | go2 (floating) | `at.cuda_graph`: a loop of many small CUDA calls captured once as a CUDA graph and replayed without Python or dispatch cost -- a PD rollout through `at.Configuration` and SE(3) integration, a whole BPTT step with `torch.autograd.grad` inside the graph, and RNEA with a frame Jacobian and their gradient, each bit-identical to the same code run eagerly; then the rollout timed both ways. Needs a CUDA build and device for both articulus and PyTorch (reports and exits successfully without one). |
| 20 | [Zero-copy SIMD batches](20_zero_copy_simd.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/20_zero_copy_simd.cpp)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/20_zero_copy_simd.py) | any (go2 default) | A control loop on many robots on the CPU, from copying the state through a `simd::Batch` at every step to copying nothing: the batch's own arrays, a `BatchView` over your state, the fused `simd::step` in place; in Python, column slices (copied at every call) against C-contiguous arrays (read in place). Same trajectories, timed. |
| 21 | [Zero-copy CUDA batches](21_zero_copy_cuda.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/21_zero_copy_cuda.cu)<br>[Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/21_zero_copy_cuda.py) | any (go2 default) | The same loop on the GPU: host round trips, device-to-device copies, the batch's own device arrays written by your kernel, your device arrays or PyTorch tensors bound with `bind`, and two bound buffers swapped every step for no copy at all. Same trajectories, timed. Needs a CUDA build and device (the Python one also PyTorch). |
| 22 | [PyTorch: zero-copy dynamics](22_pytorch_zero_copy.md) (Python only) | [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/22_pytorch_zero_copy.py) | panda | What `articulus.torch` copies: column slices against contiguous tensors, new results against `out=`, `float32` tensors with a `float64` model; on CUDA, PyTorch's allocator checks that contiguous inputs with `out=` allocate nothing. |
| 23 | [PyTorch: `torch.compile`](23_pytorch_compile.md) (Python only) | [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/23_pytorch_compile.py) | go2, a1 | Backpropagation through time of a floating-base robot with `at.aba` and `at.integrate` through an `at.Configuration`, compiled forward and backward: one graph with no break, the eager values and gradients, recompilation for a new batch size, and timings against eager mode, eager `at.step` and the CUDA backends. |
| 24 | [JVP: Gauss–Newton through contacts](24_jvp_gauss_newton_contacts.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/24_jvp_gauss_newton_contacts.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/24_jvp_gauss_newton_contacts.py) | go2 (floating) | Constant-memory Levenberg–Marquardt controller tuning through four point contacts using forward-mode JVPs and `TangentGroup` / `at.tangent_group(k)`, accumulating $\boldsymbol{J}^{\mathsf T}\boldsymbol{J}$ and $\boldsymbol{J}^{\mathsf T}\boldsymbol{r}$ on the fly with zero autograd tape; verified against finite differences and constant-VRAM scaling across horizons. |
| 25 | [VJP: contact policy + friction cones](25_vjp_contact_policy_friction.md) | [C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/25_vjp_contact_policy_friction.cpp) · [Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/25_vjp_contact_policy_friction.py) | go2 (floating) | Reverse-mode BPTT policy learning through `constrained_step` with a Coulomb friction-cone penalty directly on the contact forces $\boldsymbol{\lambda}_t$ (via exact $\bar{\boldsymbol{\lambda}}$); verified against finite differences. |

The examples are line-for-line ports, and every quantity that comes from a shared C++ binding with the same
seed (for example $\boldsymbol{q}$ from `random_configuration`) agrees between the languages bit for bit, which makes those
values a convenient cross-check of the bindings. Some examples also draw auxiliary values (for example $\boldsymbol{v}$/$\boldsymbol{a}$ in
`01_basics`, or repeated per-target samples in `04_inverse_kinematics`) from each language's own native random
generator (`std::mt19937_64` in C++, `numpy.random.default_rng` in Python); those draws are not the same sequence
across languages, so the two runs are not expected to print identical numbers end to end for the same `--seed`.
Each language's own checks are self-contained and pass independently either way.

## Running them

!!! abstract "What you need to build them"

    **C++:** configure with the examples on, from the repository root.

    ```sh
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DARTICULUS_BUILD_EXAMPLES=ON \
        -DARTICULUS_BUILD_VIEWER=ON \
        -DARTICULUS_BUILD_CUDA=ON
    cmake --build build -j
    ```

    - `ARTICULUS_BUILD_EXAMPLES=ON` builds the C++ examples. They need the URDF loader, which is built by
      default.
    - `ARTICULUS_BUILD_VIEWER=ON` is needed for `--viewer`. Without it, the examples run headless only.
    - `ARTICULUS_BUILD_CUDA=ON` is needed for examples 09 and 21, together with a CUDA toolkit. Without it,
      they are not built. Without a GPU, they report it and exit successfully.
    - The programs are `build/articulus_example_NN_name`.

    **Python:** install the package (the wheels include the viewer), or point `PYTHONPATH` at a build tree
    configured with `-DARTICULUS_BUILD_PYTHON=ON`.

    ```sh
    pip install articulus              # or articulus[cuda13] / articulus[cuda12] for the CUDA examples (09, 17-19, 21-23)
    pip install torch                  # examples 15-19 and 21-23
    ```

    - Examples 17, 19 and 21 need a CUDA build of both Articulus and PyTorch, and a GPU. Example 22 runs its
      CUDA part only when there is one.
    - Run the Python examples from `examples/python/`.

C++:

```sh
./build/articulus_example_04_inverse_kinematics
./build/articulus_example_08_simd_batch --robots 4096 --threads 4
./build/articulus_example_03_floating_base_simulation --support ground --viewer
./build/articulus_example_13_directional_derivatives_jvp --robot a1
./build/articulus_example_20_zero_copy_simd --threads 0
./build/articulus_example_21_zero_copy_cuda --robots 256
```

Python:

```sh
cd examples/python
python 05_inverse_dynamics_control.py --payload 2.0
python 07_floating_base_control.py --viewer
python 09_cuda_batch.py --robots 65536
python 11_multi_robot_viewer.py --viewer --seconds 10
python 14_cotangents_vjp.py
python 15_pytorch_se3.py --steps 1000
python 16_pytorch_policy_training.py --epochs 300
python 17_pytorch_cuda_dynamics.py --robots 65536
python 18_pytorch_randomized_reaching.py --device cpu
python 19_pytorch_cuda_graphs.py --robots 256
python 20_zero_copy_simd.py --threads 0
python 21_zero_copy_cuda.py --robots 65536
python 22_pytorch_zero_copy.py
python 23_pytorch_compile.py
```

With `-DARTICULUS_BUILD_TESTS=ON` every C++ example is also a CTest test (`articulus_example_*`); the Python ones
run under `pytest python/tests/test_examples.py`.

## Common options

`--robot NAME` (only the robots the example is written for, listed by `--help`: 01, 08, 09, 10, 20 and 21 any of
the five bundled robots — `go2`, `a1`, `g1`, `talos`, `panda` — 02/04/05/06/12/14/22 panda, 03/07/13/23 go2 or a1, 11 go2 or a1 plus panda; anything else is rejected), `--seconds S`,
`--dt S` (simulations), `--seed N` (12-14, and others that draw random directions/configurations), `--viewer`,
`--port N` (0 picks a free port), `--wait S` (how long to wait for a browser tab before starting, 20 s), and
example-specific ones, listed by `--help`. The C++ and Python programs accept the same names.

With `--viewer` the example prints a URL, waits for a tab to connect, **then waits until the page has loaded every
mesh** (the page shows a progress bar, "loading meshes 3 / 12", meanwhile), and only then runs, paced to real time
(the viewer never throttles a run that has no tab attached; it retains the latest state for a tab opened later).
Bodies whose mesh files are missing on disk are drawn as
axis triads (see `assets/README.md`).

## Notes on the design of the examples

- **Models.** Fixed links are merged (they stay available as frames: `FL_foot`, `panda_ee`) and mimic joints are
  enforced, as in every other example. Floating robots use `free_floating_base`: the configuration is
  `(quaternion w x y z, position, joints)` and velocities, accelerations and torques are `(angular, linear,
  joints)` with the base twist in the body frame.
- **Time stepping.** Simulations use semi-implicit Euler ($\boldsymbol{v}\mathrel{+}=dt\,\boldsymbol{a}$, then
  $\boldsymbol{q}=\mathrm{integrate}(\boldsymbol{q},\boldsymbol{v},dt)$), which keeps quaternions valid and the
  energy bounded; $dt=10^{-3}$.
- **Errors on the manifold.** Never subtract configurations:
  $\mathrm{difference}(\boldsymbol{q},\boldsymbol{q}_{\mathrm{ref}})$ gives the tangent error that
  feeds a PD law (examples 03, 06, 07) and `integrate` applies a step (04, 12-14).
- **External forces.** A wrench is `(moment, force)` in the body's own frame, one per body including the universe
  (`external_forces[body]`); it is applied at the body origin (03 gantry, 05 payload, 07 push).
- **Reference derivatives.** Inverse dynamics needs `a_ref`, so the reference must be twice differentiable
  (example 07 uses a quintic ramp; a kinked reference produces an acceleration spike). Example 07 obtains `v_ref` and
  `a_ref` by central differences of `difference`, which works for any reference on the manifold.
- **Contacts (03 ground).** A penalty model, meant to illustrate external and generalized forces, not to be a
  contact solver: normal spring-damper that never pulls, and a bristle-model friction spring that is dragged along
  when it leaves the friction cone. Expect small chatter in the instantaneous force.
- **The joint-space limit of `--viewer`.** Simulations show every step at 60 Hz at most; the physics is not paced by
  the viewer's frame rate.
- **Verifying a derivative example (12-14).** Where a dense reference exists (CRBA's `M`, `inverse_mass_matrix`'s
  `Minv`), the JVP/VJP result is checked against it directly; where none exists for a given quantity (a loss
  gradient, or the mass-matrix-vector adjoint identity), the check is a central finite difference instead -- the
  same two verification styles the C++/Python test suites use for these functions.
