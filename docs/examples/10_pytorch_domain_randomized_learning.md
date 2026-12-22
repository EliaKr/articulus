# 10. Domain-randomized learning (PyTorch & JAX)

[:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/10_pytorch_domain_randomized_learning.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/10_jax_domain_randomized_learning.py){ .md-button }

**Robots:** Franka Emika Panda (`panda`, fixed base, $B = 64$ domain-randomized batch) & Unitree Go2 (`go2`, floating base, `at.Configuration` / `aj.Configuration`)

End-to-end tour of `articulus.torch` and `articulus.jax` for differentiable robotics learning on CPU or CUDA: per-robot **domain randomization** (masses, inertias, gravity, armature, damping, Coulomb friction), analytical **BPTT** reaching, **JVP/VJP consistency**, and floating-base manifold differentiation through `Configuration`. PyTorch stores per-robot parameters on a mutable batch workspace (with selective resets and stale-graph protection); JAX passes per-robot parameters as pure functional keyword arguments inside `jax.lax.scan`.

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/10_dr_learning.mp4" type="video/mp4">
</video>

*3×3 grid of domain-randomized Panda arms tinted by mass scale (cool blue = 0.8× light, warm orange = 1.2× heavy), each tracking a 3-D sinusoidal end-effector trajectory (moving green target sphere) while closing its gripper under the learned BPTT torques.*

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/10_dr_go2.mp4" type="video/mp4">
</video>

*3×3 grid of domain-randomized floating-base Unitree Go2 quadrupeds (cool blue = 0.8× light, warm orange = 1.2× heavy) with randomized masses, inertias, gravity, damping, armature, and friction through `at.Configuration` and `at.constrained_step` (the script verifies a 10-step standing PD rollout on the randomized Go2 batch).*

![Domain-randomized BPTT reaching loss and worst-case end-effector error across 64 Pandas](../assets/examples/10_dr_learning-light.svg#only-light)
![Domain-randomized BPTT reaching loss and worst-case end-effector error across 64 Pandas](../assets/examples/10_dr_learning-dark.svg#only-dark)

## Mathematical formulation

Each robot $b \in \{1, \dots, B\}$ ($B = 64$) in the batch has its own randomized physical parameters $\boldsymbol{\psi}_b = (\{m_{b,i}, \boldsymbol{c}_{b,i}, \boldsymbol{I}_{b,i}\}, \boldsymbol{g}_b, \boldsymbol{a}_b, \boldsymbol{d}_b, \boldsymbol{f}_{c,b})$ stored directly on the workspace without duplicating the `Model`. Under gravity-compensated semi-implicit Euler with per-joint torque scaling $\boldsymbol{s}$ ($1.0$ on the 7 arm joints, $0.02$ on the gripper):

$$
\boldsymbol{\tau}_{b,t}^{\text{grav}} = \operatorname{RNEA}(\boldsymbol{q}_{b,t}, \boldsymbol{0}, \boldsymbol{0};\,\boldsymbol{\psi}_b), \qquad
\boldsymbol{v}_{b,t+1} = \boldsymbol{v}_{b,t} + \Delta t\,\operatorname{ABA}\!\left(\boldsymbol{q}_{b,t}, \boldsymbol{v}_{b,t}, \boldsymbol{\tau}_{b,t}^{\text{grav}} + \boldsymbol{s} \odot \boldsymbol{u}_{b,t};\,\boldsymbol{\psi}_b\right), \qquad
\boldsymbol{q}_{b,t+1} = \boldsymbol{q}_{b,t} + \Delta t\,\boldsymbol{v}_{b,t+1},
$$

we minimize a running sinusoidal end-effector trajectory-tracking and gripper-closing loss plus terminal spatial velocity and torque regularization across all $B$ randomized robots:

$$
\mathcal{L}(\boldsymbol{u}) = \frac{1}{B}\sum_{b=1}^{B} \left( \frac{1}{T}\sum_{t=0}^{T-1}\left(\|\boldsymbol{p}_{\text{ee}}(\boldsymbol{q}_{b,t+1}) - \boldsymbol{p}_{b,t}^\star\|_2^2 + 0.4\,\operatorname{mean}\!\left((\boldsymbol{q}_{b,t+1}^{\text{grip}} - \boldsymbol{q}_t^{\text{grip}\star})^2\right)\right) + 10^{-3}\,\|\boldsymbol{\nu}_{\text{ee}}(\boldsymbol{q}_{b,T}, \boldsymbol{v}_{b,T})\|_2^2 \right) + 10^{-6}\,\operatorname{mean}(\boldsymbol{u}^2).
$$

For floating-base robots (demonstrated on Go2 in the second half of the script), the base pose lives on $\mathrm{SE}(3)$ rather than $\mathbb{R}^7$: parameterizing the base via $\boldsymbol{T}_b = \exp_{\mathrm{SE}(3)}(\boldsymbol{\xi})$ ($\boldsymbol{\xi} \in \mathbb{R}^6$) and computing residuals via $\log_{\mathrm{SE}(3)}(\boldsymbol{T}_{\text{foot}}, \boldsymbol{T}^\star)$ yields exact Lie-algebra gradients $\nabla_{\boldsymbol{\xi}} \mathcal{L}$ with no quaternion normalization drift.

The script also verifies the adjoint identity between forward-mode JVP and reverse-mode VJP:

$$
\langle \boldsymbol{w},\; \mathrm{JVP}_f(\boldsymbol{x};\,\delta\boldsymbol{x}) \rangle = \langle \mathrm{VJP}_f(\boldsymbol{x};\,\boldsymbol{w}),\; \delta\boldsymbol{x} \rangle
$$

for both `at.aba` / `aj.aba` and floating-base `at.center_of_mass` / `aj.center_of_mass` through `at.Configuration` / `aj.Configuration`.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `at.make_workspace(model, B, device)` | *(PyTorch)* Allocates a persistent CPU/CUDA batch workspace holding per-robot parameter override buffers (`workspace.parameter_override_bytes`). |
| `at.upload_inertias / upload_gravity / upload_armature / upload_damping / upload_friction` | *(PyTorch)* Uploads per-robot physical parameters for all robots (`robots=None`) or a subset of indices (`robots=[0, 32]`, e.g., on environment reset). Modifying a workspace invalidates any live autograd graph that captured the previous parameters, raising a clear `RuntimeError` if `backward()` is called on a stale graph. |
| `aj.step / aj.rnea / aj.constrained_step(..., mass=..., gravity=..., ...)` | *(JAX)* Pure functional per-robot parameter overrides passed directly as batched keyword arguments inside `jax.jit` + `jax.lax.scan` (no mutable workspace or stale-graph state). |
| `model.with_armature(...).with_damping(...).with_friction(...)` | When all robots share the same parameters, store them directly on the `Model` for zero per-robot override memory. |
| `at.Configuration` / `aj.Configuration` | Manifold container (and registered JAX PyTree) holding an `SE3` for the floating base and plain arrays for joint angles; accepted seamlessly by `frame_pose`, `center_of_mass`, `aba`, `rnea`, `constrained_step`, and `frame_jacobian`. |
| `SE3.exp(xi)` & `log6(pose, target)` | Differentiable $\mathrm{SE}(3)$ exponential and logarithmic maps supporting both reverse mode (`backward()` / `jax.grad`) and forward mode (`torch.autograd.forward_ad` / `jax.jvp`). |

### Per-robot domain randomization

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/10_pytorch_domain_randomized_learning.py:randomize"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/10_jax_domain_randomized_learning.py:randomize"
    ```

### Differentiable gravity-compensated rollout

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/10_pytorch_domain_randomized_learning.py:rollout"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/10_jax_domain_randomized_learning.py:rollout"
    ```

### Floating-base manifold differentiation (`Configuration`)

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/10_pytorch_domain_randomized_learning.py:manifold"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/10_jax_domain_randomized_learning.py:manifold"
    ```

## Checks

- Full-rollout analytical BPTT gradient matches a directional finite difference to $< 10^{-5}$ (both PyTorch and JAX).
- Adam reduces the domain-randomized tracking loss by more than $10\times$.
- *(PyTorch)* Calling `backward()` after overwriting workspace parameters via `robots=[...]` raises a `RuntimeError` ("parameters changed").
- `rnea` inverts `aba` to $< 10^{-9}$ with shared model armature/damping/friction.
- Forward-mode JVP and reverse-mode VJP agree to $< 10^{-8}$ on both `aba` and floating-base `center_of_mass`.
- `frame_jacobian` differentiates cleanly with respect to `q`, and the domain-randomized floating-base Go2 batch steps cleanly through `constrained_step`.

## Options

- `--batch B` — number of randomized robots (default `64`)
- `--rollout-steps T`, `--dt DT`, `--epochs E`, `--lr LR` — horizon, timestep, Adam epochs, learning rate
- `--device auto|cpu|cuda` (`gpu` also accepted in JAX), `--seed S` — execution device and RNG seed

## Try it

=== "PyTorch"

    ```sh
    python examples/pytorch/10_pytorch_domain_randomized_learning.py --batch 64 --epochs 120
    python examples/pytorch/10_pytorch_domain_randomized_learning.py --device cpu --batch 16
    ```

=== "JAX"

    ```sh
    python examples/jax/10_jax_domain_randomized_learning.py --batch 64 --epochs 120
    python examples/jax/10_jax_domain_randomized_learning.py --device cpu --batch 16
    ```
