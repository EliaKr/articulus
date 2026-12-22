# 05. Trajectory optimization

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/05_trajectory_optimization.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/05_trajectory_optimization.py){ .md-button }

**Robot:** Franka Emika Panda (`panda`, fixed base, $n_q = 8$, $n_v = 8$)

Optimize a $T$-step open-loop torque trajectory $\boldsymbol{U} = (\boldsymbol{\tau}_0, \dots, \boldsymbol{\tau}_{T-1})$ on a fixed-base Panda arm using **dense per-step Jacobians** via `step_derivatives` (the exact linearizations consumed by DDP, iLQR, and SQP solvers).

!!! note "Why there are no PyTorch or JAX tabs for dense `step_derivatives`"
    `articulus.torch` and `articulus.jax` intentionally do **not** expose dense $n_v \times n_v$ dynamics Jacobians (`step_derivatives` / `aba_derivatives`). In PyTorch and JAX learning pipelines, materializing $6\,B\,T\,n_v^2$ Jacobian matrices is both slow and memory-heavy; use **matrix-free reverse-mode VJP** through `step` / `constrained_step` (Examples [07](07_vjp_contact_policy_friction.md) and [10](10_pytorch_domain_randomized_learning.md)) or **forward-mode multi-tangent JVP** (`tangent_group` / `jax.vmap(jax.jvp)`, Example [06](06_jvp_gauss_newton_contacts.md)) instead.

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/05_trajopt.mp4" type="video/mp4">
</video>

![Direct shooting trajectory cost and mean end-effector error over Adam iterations](../assets/examples/05_trajopt_loss-light.svg#only-light)
![Direct shooting trajectory cost and mean end-effector error over Adam iterations](../assets/examples/05_trajopt_loss-dark.svg#only-dark)

## Mathematical formulation

We minimize the direct-shooting trajectory-tracking objective over $\boldsymbol{U} \in \mathbb{R}^{T \times n_v}$ (tracking a smooth 3-D sinusoidal end-effector path $\boldsymbol{p}^\star_t$ while closing the gripper $q_{\text{grip},t}^\star$ from $0.04\,\text{m}$ to $0.005\,\text{m}$):

$$
J(\boldsymbol{U}) = \frac{1}{2} \sum_{t=0}^{T-1} \left(
w_u \|\boldsymbol{\tau}_t\|_2^2
+ \frac{w_p}{T} \|\boldsymbol{p}_{\text{ee}}(\boldsymbol{q}_{t+1}) - \boldsymbol{p}^\star_t\|_2^2
+ \frac{w_g}{T} \left(q_{t+1,\text{grip}} - q_{\text{grip},t}^\star\right)^2
\right)
+ \frac{1}{2} w_v \|\boldsymbol{v}_T\|_2^2,
$$

subject to the discrete-time semi-implicit Euler dynamics $(\boldsymbol{q}_{t+1}, \boldsymbol{v}_{t+1}) = f(\boldsymbol{q}_t, \boldsymbol{v}_t, \boldsymbol{\tau}_t)$.

Starting from $\bar{\boldsymbol{q}}_T = \boldsymbol{0}$ and $\bar{\boldsymbol{v}}_T = w_v\,\boldsymbol{v}_T$, reverse-mode differentiation accumulates each running tracking cotangent via $\boldsymbol{J}_{\text{ee},p}(\boldsymbol{q}_{t+1})$ and propagates $(\bar{\boldsymbol{q}}_t, \bar{\boldsymbol{v}}_t)$ backward for $t = T-1, \dots, 0$:

$$
\bar{\boldsymbol{q}}_{t+1} \leftarrow \bar{\boldsymbol{q}}_{t+1} + \frac{w_p}{T}\,\boldsymbol{J}_{\text{ee},p}(\boldsymbol{q}_{t+1})^{\mathsf T}\!\left(\boldsymbol{p}_{\text{ee}}(\boldsymbol{q}_{t+1}) - \boldsymbol{p}^\star_t\right) + \frac{w_g}{T}\,(q_{t+1,\text{grip}} - q_{\text{grip},t}^\star)\,\boldsymbol{e}_{\text{grip}},
$$

$$
\nabla_{\boldsymbol{\tau}_t} J = w_u\,\boldsymbol{\tau}_t
+ \left(\frac{\partial \boldsymbol{q}_{t+1}}{\partial \boldsymbol{\tau}_t}\right)^{\!\mathsf T}\bar{\boldsymbol{q}}_{t+1}
+ \left(\frac{\partial \boldsymbol{v}_{t+1}}{\partial \boldsymbol{\tau}_t}\right)^{\!\mathsf T}\bar{\boldsymbol{v}}_{t+1},
$$

$$
\bar{\boldsymbol{q}}_t = \left(\frac{\partial \boldsymbol{q}_{t+1}}{\partial \boldsymbol{q}_t}\right)^{\!\mathsf T}\bar{\boldsymbol{q}}_{t+1}
+ \left(\frac{\partial \boldsymbol{v}_{t+1}}{\partial \boldsymbol{q}_t}\right)^{\!\mathsf T}\bar{\boldsymbol{v}}_{t+1}, \qquad
\bar{\boldsymbol{v}}_t = \left(\frac{\partial \boldsymbol{q}_{t+1}}{\partial \boldsymbol{v}_t}\right)^{\!\mathsf T}\bar{\boldsymbol{q}}_{t+1}
+ \left(\frac{\partial \boldsymbol{v}_{t+1}}{\partial \boldsymbol{v}_t}\right)^{\!\mathsf T}\bar{\boldsymbol{v}}_{t+1}.
$$

In C++ and Python, `step_derivatives` computes all six $n_v \times n_v$ Jacobians analytically alongside $(\boldsymbol{q}_{t+1}, \boldsymbol{v}_{t+1})$.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `DerivativeWorkspace<T>(model)` | Reusable C++ scratch buffer for analytical dense derivatives (`aba_derivatives`, `rnea_derivatives`, `step_derivatives`). |
| `step(model, ws, q, v, tau, dt, q_next, v_next)` | Fused semi-implicit Euler step (ABA + manifold integration). |
| `step_derivatives(model, ws, dws, q, v, tau, dt, q_next, v_next, dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau)` | Computes the step and all six $n_v \times n_v$ row-major Jacobians in one call. In Python, returns the 8-tuple `(dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q_next, v_next)`. |
| `rnea(model, ws, q0, 0, 0, tau_out)` | Gravity-compensation torques $\boldsymbol{g}(\boldsymbol{q}_0)$ used to warm-start $\boldsymbol{U}$ so the arm does not fall on iteration 0. |

### Forward rollout

=== "Python"

    ```python
    --8<-- "examples/python/05_trajectory_optimization.py:forward"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/05_trajectory_optimization.cpp:forward"
    ```

### Backward adjoint pass

=== "Python"

    ```python
    --8<-- "examples/python/05_trajectory_optimization.py:backward"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/05_trajectory_optimization.cpp:backward"
    ```

## Checks

- Analytical shooting gradient matches central finite differences with relative error $< 10^{-4}$.
- Mean sinusoidal end-effector position tracking error converges below $1.5\,\text{cm}$ ($1.5\times 10^{-2}\,\text{m}$).
- Total trajectory cost drops by more than $95\%$ ($J_{\text{final}} < 0.05\,J_0$).

## Options

- `--steps T` — horizon length (default `50`)
- `--iters K` — Adam iterations (default `250`)
- `--dt DT` — timestep in seconds (default `0.025`)
- `--viewer` — replay the optimized reaching motion in a browser

## Try it

=== "Python"

    ```sh
    python examples/python/05_trajectory_optimization.py
    python examples/python/05_trajectory_optimization.py --viewer
    ```

=== "C++"

    ```sh
    ./build/articulus_example_05_trajectory_optimization
    ./build/articulus_example_05_trajectory_optimization --viewer
    ```
