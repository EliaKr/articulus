# 07. VJP: Unitree G1 balancing + friction cones

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/07_vjp_contact_policy_friction.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/07_vjp_contact_policy_friction.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/07_vjp_contact_policy_friction.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/07_vjp_contact_policy_friction.py){ .md-button }

**Robot:** Unitree G1 (`g1`, floating base, $n_q = 30$, $n_v = 29$, 23 actuated joints, 6-D wrench contact at `left_sole`)

Train a closed-loop MLP whole-body residual policy on a floating-base **Unitree G1** humanoid ($n_q = 30$, $n_v = 29$, $23$ actuated joints) balancing on its **left foot** (6-D `WRENCH` contact at `left_sole` with the right swing leg raised) via reverse-mode BPTT through `constrained_step_vjp` and `center_of_mass_vjp`. Over a $0.175\,\text{s}$ ($T = 35$, $\Delta t = 5\,\text{ms}$) domain-randomized rollout, the policy $\pi_{\boldsymbol{\theta}}(\boldsymbol{q}_j - \boldsymbol{q}_{\text{stand},j},\, 0.25\,\boldsymbol{v},\, 8\,(\boldsymbol{c} - \boldsymbol{c}^\star_t))$ tracks a smooth sinusoidal center-of-mass sway trajectory ($\pm 3\,\text{cm}$ lateral, $-1.5\,\text{cm}$ vertical) while differentiating directly through the **6-D ground-reaction wrench** $\boldsymbol{\lambda}_t = [\boldsymbol{m}_t^{\mathsf T}, \boldsymbol{f}_t^{\mathsf T}]^{\mathsf T} \in \mathbb{R}^6$ to enforce Coulomb friction-cone ($\mu = 0.25$), non-tensile, and foot-moment constraints (`0.0%` slip).

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/07_vjp_g1.mp4" type="video/mp4">
</video>

![Unitree G1 single-leg balancing CoM sway training curve and 6-D wrench friction-cone penalty](../assets/examples/07_vjp_g1_training-light.svg#only-light)
![Unitree G1 single-leg balancing CoM sway training curve and 6-D wrench friction-cone penalty](../assets/examples/07_vjp_g1_training-dark.svg#only-dark)

## Mathematical formulation

### 1. Static-equilibrium feedforward and constrained-inertia PD

Starting from a flat-footed single-leg stance $\boldsymbol{q}_{\text{stand}}$ with the left sole flush at $z = 0$ and the right swing leg raised, we compute the exact static-equilibrium feedforward torques $\boldsymbol{\tau}_{\text{eq}} \in \mathbb{R}^{23}$ by solving the floating-base equilibrium equations:

$$
\boldsymbol{J}_{c,b}(\boldsymbol{q}_{\text{stand}})^{\mathsf T} \boldsymbol{\lambda}_0 = \boldsymbol{g}_b(\boldsymbol{q}_{\text{stand}}), \qquad
\boldsymbol{\tau}_{\text{eq}} = \boldsymbol{g}_j(\boldsymbol{q}_{\text{stand}}) - \boldsymbol{J}_{c,j}(\boldsymbol{q}_{\text{stand}})^{\mathsf T} \boldsymbol{\lambda}_0,
$$

where $\boldsymbol{g} = \operatorname{RNEA}(\boldsymbol{q}_{\text{stand}}, \boldsymbol{0}, \boldsymbol{0})$ is split into unactuated base rows $b \in [0..5]$ and actuated joint rows $j \in [6..28]$, and $\boldsymbol{J}_c \in \mathbb{R}^{6 \times 29}$ is the `LOCAL_WORLD_ALIGNED` Jacobian of `left_sole`.

Because distal humanoid joints (wrists, elbows, shoulders) have orders of magnitude smaller inertia than stance-leg joints, we compute each joint's **constrained effective inertia** from the operational-space-projected inverse mass matrix:

$$
\boldsymbol{M}_c^{-1} = \boldsymbol{M}^{-1} - \boldsymbol{M}^{-1}\boldsymbol{J}_c^{\mathsf T}\!\left(\boldsymbol{J}_c \boldsymbol{M}^{-1} \boldsymbol{J}_c^{\mathsf T}\right)^{-1}\!\boldsymbol{J}_c \boldsymbol{M}^{-1}, \qquad
I_{c,j} = \min\!\left(\frac{1}{(\boldsymbol{M}_c^{-1})_{6+j,\,6+j}},\; 1.5\right),
$$

and set critically damped gains $k_{p,j} = 100\,I_{c,j}$, $k_{d,j} = 20\,I_{c,j}$ (with the five stance-leg pitch/roll/knee joints boosted above the inverted-pendulum gravitational stiffness $m g h$). The MLP policy $\pi_{\boldsymbol{\theta}}$ outputs bounded joint-position offsets $\Delta \boldsymbol{q}_j = 0.35\,\tanh(\dots)$ fed into the PD layer:

$$
\boldsymbol{\tau}_{j,t} = \boldsymbol{\tau}_{\text{eq}} + \boldsymbol{k}_p \odot \left(\boldsymbol{q}_{\text{stand},j} + \Delta\boldsymbol{q}_j - \boldsymbol{q}_{j,t}\right) - \boldsymbol{k}_d \odot \boldsymbol{v}_{j,t}.
$$

### 2. CoM tracking + 6-D wrench friction-cone loss

Normalize the 6-D foot wrench $\boldsymbol{\lambda}_t = [\boldsymbol{m}_t, \boldsymbol{f}_t]$ in `LOCAL_WORLD_ALIGNED` by body weight $F_0 = m_{\text{total}} g$: $\tilde{\boldsymbol{m}}_t = \boldsymbol{m}_t / (0.15\,F_0)$, $\tilde{\boldsymbol{f}}_t = \boldsymbol{f}_t / F_0$, and let $f_{\text{tan}} = \sqrt{\tilde{f}_{x}^2 + \tilde{f}_{y}^2 + \varepsilon}$ and $f_n = \max(\tilde{f}_z, 0)$. With friction coefficient $\mu = 0.25$ and safety margin $0.72\,\mu$:

$$
\mathcal{L} = \frac{1}{T}\sum_{t=0}^{T-1}\left[
\frac{500}{3}\,\|\boldsymbol{c}(\boldsymbol{q}_{t+1}) - \boldsymbol{c}^\star_t\|_2^2
+ w_{\text{cone}}\left(
\max(0,\, f_{\text{tan}} - 0.72\mu f_n)^2
+ 2\,\max(0,\, -\tilde{f}_z)^2
+ 0.05\,\|\tilde{\boldsymbol{m}}_t\|_2^2
\right)
\right].
$$

At epoch 0 the policy output layer is zero-initialized, so the humanoid starts in static equilibrium ($\text{slip} = 0\%$). As Adam optimizes the CoM sway trajectory, the exact wrench cotangent $\bar{\boldsymbol{\lambda}}_t = \frac{\partial \mathcal{L}}{\partial \boldsymbol{\lambda}_t}$ flows backward through the constrained-step KKT adjoint solve:

$$
\begin{bmatrix}
\boldsymbol{M} & -\boldsymbol{J}_c^{\mathsf T} \\
\boldsymbol{J}_c & \boldsymbol{0}
\end{bmatrix}
\begin{bmatrix}
\boldsymbol{u}_t \\ \boldsymbol{\eta}_t
\end{bmatrix}
=
\begin{bmatrix}
\Delta t\,\bar{\boldsymbol{v}}_{t+1} + \Delta t^2 \left(\frac{\partial \boldsymbol{q}_{t+1}}{\partial \boldsymbol{v}_{t+1}}\right)^{\!\mathsf T}\bar{\boldsymbol{q}}_{t+1} \\
\bar{\boldsymbol{\lambda}}_t
\end{bmatrix},
$$

pulling $(\bar{\boldsymbol{q}}_{t+1}, \bar{\boldsymbol{v}}_{t+1}, \bar{\boldsymbol{\lambda}}_t)$ back to $(\bar{\boldsymbol{q}}_t, \bar{\boldsymbol{v}}_t, \bar{\boldsymbol{\tau}}_t)$ in $O(n)$ without ever forming dense dynamics Jacobians! Without $\bar{\boldsymbol{\lambda}}_t$ ($w_{\text{cone}} = 0$), the policy pushes aggressively on the foot and violates the friction cone; with $w_{\text{cone}} = 40$, it tracks the CoM sway while keeping foot slip at **$0.0\%$**.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `model.add_frame("left_sole", body, SE3)` | Attaches a fixed sole frame at offset $(0.035, 0.0, -0.03)\,\text{m}$ under `left_ankle_roll_link` without modifying the URDF. |
| `ContactSet` with `ContactKind::Wrench` | Enforces all 6 spatial DOFs of `left_sole` (3 angular moments + 3 linear forces in `LOCAL_WORLD_ALIGNED`). |
| `ConstraintSettings(DIRECT, Kp=0, Kd=20)` | Velocity-level Baumgarte damping with exact Delassus Cholesky solve. |
| `VjpWorkspace<T>(model)` | Reusable C++ scratch buffer for reverse-mode constrained dynamics (`constrained_step_vjp`). |
| `constrained_step_vjp(..., q_next_bar, v_next_bar, lambda_bar, ..., q_bar, v_bar, tau_bar)` | Matrix-free reverse-mode pullback through the KKT saddle-point contact step, accepting exact contact-wrench cotangents `lambda_bar`. |
| `center_of_mass_vjp(model, ws, q, com_bar, q_bar)` | Analytical reverse-mode pullback of the whole-body center of mass $\boldsymbol{c}(\boldsymbol{q}) \in \mathbb{R}^3$. |
| `at.upload_gravity` | Per-robot gravity domain randomization on GPU/CPU inside the PyTorch batch workspace. |
| `aj.constrained_step(..., gravity=grav_batch)` + `jax.lax.scan` | Pure functional per-robot gravity override and XLA-compiled BPTT rollout in JAX (`articulus.jax`), differentiating through `aj.Configuration`, the 6-D foot wrench $\boldsymbol{\lambda}_t$, and `aj.center_of_mass` via analytical VJPs. |

### G1 single-leg contact setup

=== "Python"

    ```python
    --8<-- "examples/python/07_vjp_contact_policy_friction.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/07_vjp_contact_policy_friction.cpp:setup"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/07_vjp_contact_policy_friction.py:setup"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/07_vjp_contact_policy_friction.py:setup"
    ```

### 6-D wrench friction-cone penalty and cotangent $\bar{\boldsymbol{\lambda}}_t$

=== "Python"

    ```python
    --8<-- "examples/python/07_vjp_contact_policy_friction.py:friction"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/07_vjp_contact_policy_friction.cpp:friction"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/07_vjp_contact_policy_friction.py:friction"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/07_vjp_contact_policy_friction.py:friction"
    ```

### Constrained-step VJP (C++ / Python) vs autograd (PyTorch / JAX)

=== "Python"

    ```python
    --8<-- "examples/python/07_vjp_contact_policy_friction.py:vjp"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/07_vjp_contact_policy_friction.cpp:vjp"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/07_vjp_contact_policy_friction.py:vjp"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/07_vjp_contact_policy_friction.py:vjp"
    ```

## Checks

- Directional BPTT gradient (including the 6-D wrench cotangent $\bar{\boldsymbol{\lambda}}_t$) matches central finite differences with relative error $< 10^{-4}$.
- Adam reduces total G1 balancing loss by more than $30\%$ in 35 epochs across the domain-randomized batch.
- Foot friction-cone violation rate stays below $2\%$ (typically $0.0\%$).
- Note: Python, PyTorch, and JAX share `np.random.default_rng(seed)` for gravity randomization and initial weights (matching epoch-by-epoch); C++ uses `std::mt19937_64(seed)`, producing a different random batch with comparable loss reduction.

## Options

- `--batch B` — number of domain-randomized G1 robots (default `8`)
- `--threads N` — CPU worker threads (C++ / Python, default `0` = automatic)
- `--steps T`, `--epochs E`, `--dt DT`, `--mu MU`, `--seed S` — rollout horizon, training epochs, timestep, friction coefficient, RNG seed
- `--device auto|cpu|cuda` (`gpu` also accepted in JAX) — device selection (PyTorch / JAX); `--no-cuda-graph` disables `at.cuda_graph` (PyTorch)

## Try it

=== "Python"

    ```sh
    python examples/python/07_vjp_contact_policy_friction.py --batch 8 --steps 35 --epochs 35
    ```

=== "C++"

    ```sh
    ./build/articulus_example_07_vjp_contact_policy_friction --batch 8 --steps 35 --epochs 35
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/07_vjp_contact_policy_friction.py --batch 8 --steps 35 --epochs 35
    ```

=== "JAX"

    ```sh
    python examples/jax/07_vjp_contact_policy_friction.py --batch 8 --steps 35 --epochs 35
    ```
