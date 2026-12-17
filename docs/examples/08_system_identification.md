# 08. System identification

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_system_identification.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/08_system_identification.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/08_system_identification.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/08_system_identification.py){ .md-button }

**Robot:** Franka Emika Panda (`panda`, fixed base, $n_q = 8$, $n_v = 8$, 7 actuated arm joints + unknown rigid-body payload at `panda_ee`)

Recover unknown **joint viscous damping** $\boldsymbol{d} \in \mathbb{R}^7$, **smooth Coulomb dry friction** $\boldsymbol{f}_c \in \mathbb{R}^7$, and **end-effector payload inertia** from $N = 200$ noisy $(\boldsymbol{q}_s, \boldsymbol{v}_s, \boldsymbol{a}_s, \boldsymbol{\tau}^{\text{meas}}_s)$ trajectory observations on a Panda arm using **two complementary formulations**:

1. **Linear Gauss–Newton (known payload offset):** assumes the payload sits at the known `panda_ee` offset $\boldsymbol{r}_{\text{ee}}$ and solves for $k = 15$ linear parameters $[\boldsymbol{d},\, \boldsymbol{f}_c,\, m_{\text{pay}}]$ in one shot via `joint_torque_regressor` (C++ & Python), L-BFGS through `articulus.torch.rnea` (PyTorch), or BFGS through `articulus.jax.rnea` (JAX).
2. **Alternative — Physically-consistent Log-Cholesky SysID (unknown full 10-DoF body inertia):** drops the known-offset assumption and identifies the **full 10-parameter inertia** of the loaded `panda_link7` body alongside $\boldsymbol{d}$ and $\boldsymbol{f}_c$ ($24$ parameters total) on the unconstrained Log-Cholesky SPD manifold (`log_cholesky_to_inertial_params`), guaranteeing **strict physical consistency** ($\mathbf{J}(\boldsymbol{\pi}) \succ 0$) at every iterate.

![True vs recovered joint damping, Coulomb friction, and payload mass](../assets/examples/08_sysid-light.svg#only-light)
![True vs recovered joint damping, Coulomb friction, and payload mass](../assets/examples/08_sysid-dark.svg#only-dark)

## Mathematical formulation

### Approach 1: Linear-in-parameters Gauss–Newton (known payload geometry)

In Articulus's rigid-body and joint-dynamics model, standard barycentric inertial parameters $\boldsymbol{\pi}_b \in \mathbb{R}^{10}$, joint viscous damping $\boldsymbol{d}$, and smooth Coulomb friction $\boldsymbol{f}_c$ all enter inverse dynamics linearly:

$$
\boldsymbol{\tau}_{\text{pred}}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a};\,\boldsymbol{\theta})
= \underbrace{\operatorname{RNEA}_{\text{nom}}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a})}_{\text{known nominal model}}
+ \operatorname{diag}(\boldsymbol{v})\,\boldsymbol{d}
+ \operatorname{diag}\!\left(\frac{\boldsymbol{v}}{\sqrt{\boldsymbol{v}^2 + v_s^2}}\right)\boldsymbol{f}_c
+ \boldsymbol{Y}_{b_{\text{ee}}}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a})\,\boldsymbol{\pi}_{\text{unit}}(\boldsymbol{r}_{\text{ee}})\,m_{\text{pay}},
$$

where $\boldsymbol{Y}_{b_{\text{ee}}}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a}) \in \mathbb{R}^{n_v \times 10}$ is the `panda_link7` block of Articulus's dense inertial torque regressor $\boldsymbol{Y} = \partial\boldsymbol{\tau}/\partial\boldsymbol{\pi}$, and $\boldsymbol{\pi}_{\text{unit}}(\boldsymbol{r}_{\text{ee}}) = [1, r_x, r_y, r_z, r_y^2+r_z^2, -r_x r_y, r_x^2+r_z^2, -r_x r_z, -r_y r_z, r_x^2+r_y^2]^{\mathsf T}$ maps a unit point mass at the `panda_ee` offset $\boldsymbol{r}_{\text{ee}}$ into standard barycentric coordinates — capturing **both** payload gravity and full inertial acceleration and Coriolis/centrifugal forces.

Collecting the unknown parameters into $\boldsymbol{\theta} = [\boldsymbol{d}^{\mathsf T},\;\boldsymbol{f}_c^{\mathsf T},\;m_{\text{pay}}]^{\mathsf T} \in \mathbb{R}^{15}$, the inverse-dynamics residual for sample $s$ is affine in $\boldsymbol{\theta}$:

$$
\boldsymbol{r}_s(\boldsymbol{\theta}) = \boldsymbol{r}_{0,s} + \boldsymbol{\Phi}_s\,\boldsymbol{\theta}, \qquad
\boldsymbol{r}_{0,s} = \operatorname{RNEA}_{\text{nom}}(\boldsymbol{q}_s, \boldsymbol{v}_s, \boldsymbol{a}_s) - \boldsymbol{\tau}^{\text{meas}}_s, \qquad
\boldsymbol{\Phi}_s = \begin{bmatrix}\frac{\partial\boldsymbol{\tau}_s}{\partial\boldsymbol{d}} & \frac{\partial\boldsymbol{\tau}_s}{\partial\boldsymbol{f}_c} & \boldsymbol{Y}_{b_{\text{ee}},s}\,\boldsymbol{\pi}_{\text{unit}}(\boldsymbol{r}_{\text{ee}})\end{bmatrix}.
$$

In C++ and Python, `joint_torque_regressor(..., damping=True, friction=True)` assembles all three blocks in a single pass, so Gauss–Newton converges in one $15 \times 15$ Cholesky solve:

$$
\left(\sum_{s=1}^{N} \boldsymbol{\Phi}_s^{\mathsf T}\boldsymbol{\Phi}_s + \epsilon \boldsymbol{I}_{15}\right)\boldsymbol{\theta} = -\sum_{s=1}^{N} \boldsymbol{\Phi}_s^{\mathsf T}\boldsymbol{r}_{0,s}.
$$

### Approach 2 (Alternative): Physically-consistent Log-Cholesky SysID

When the payload's center of mass or rotational inertia is unknown — or when identifying full link inertias directly from noisy/partially excited data — unconstrained linear least squares on $\boldsymbol{\pi}_b \in \mathbb{R}^{10}$ can produce **physically impossible inertias** (negative mass, non-SPD rotational inertia, or violated triangle inequalities).

Instead, Articulus natively exposes the **Log-Cholesky pseudo-inertia parameterization** $\mathcal{S}_{++}^4 \leftrightarrow \mathbb{R}^{10}$: an unconstrained vector $\boldsymbol{\theta}_{\text{lc}} \in \mathbb{R}^{10}$ defines a lower-triangular factor $\mathbf{L}(\boldsymbol{\theta}_{\text{lc}})$ with strictly positive diagonal $\exp(\theta_0, \theta_1, \theta_2, \theta_3)$, yielding a strictly symmetric positive-definite $4 \times 4$ pseudo-inertia $\mathbf{J} = \mathbf{L}\mathbf{L}^{\mathsf T} \succ 0$ and therefore a guaranteed physically-consistent barycentric vector $\boldsymbol{\pi}_b(\boldsymbol{\theta}_{\text{lc}})$.

We drop the known-offset assumption entirely and optimize $\boldsymbol{\xi} = [\boldsymbol{d}^{\mathsf T},\;\boldsymbol{f}_c^{\mathsf T},\;\boldsymbol{\theta}_{\text{lc}}^{\mathsf T}]^{\mathsf T} \in \mathbb{R}^{24}$:

- **C++ & Python:** Levenberg–Marquardt reuses the pre-accumulated $24 \times 24$ linear normal equations $(\mathbf{H}_{\text{lin}}, \mathbf{g}_{\text{lin}})$ from `joint_torque_regressor` and pulls them back at each step through the $10 \times 10$ analytical Jacobian $\mathbf{J}_\pi = \partial\boldsymbol{\pi}_b/\partial\boldsymbol{\theta}_{\text{lc}}$ from `log_cholesky_to_inertial_params_jvp` — converging in $<1\,\text{ms}$.
- **PyTorch & JAX:** `at.log_cholesky_to_inertial_params(theta_lc)` / `aj.log_cholesky_to_inertial_params(theta_lc)` plugs directly into `rnea(..., inertial_params=pi, damping=..., friction=...)`, so `torch.optim.LBFGS` (PyTorch) or `jax.scipy.optimize.minimize(..., method="BFGS")` (JAX) optimizes $\boldsymbol{\xi}$ end-to-end via exact analytical parameter VJPs on CPU or CUDA.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `model.with_inertia(b, I).with_damping(d).with_friction(f, v_scale)` | Immutable builders returning a new `Model` with the true rigid-body payload inertia, viscous damping, and smooth Coulomb friction — used to synthesize ground-truth plant measurements. |
| `joint_torque_regressor(..., damping=True, friction=True)` | Computes the dense inertial torque regressor $\boldsymbol{Y} \in \mathbb{R}^{n_v \times 10 N_b}$ and exact joint-dynamics Jacobians $\partial\boldsymbol{\tau}/\partial\boldsymbol{d}$, $\partial\boldsymbol{\tau}/\partial\boldsymbol{f}_c$ in one pass (scalar C++ or batched SIMD via `articulus.batch`). |
| `log_cholesky_to_inertial_params` / `inertial_params_to_log_cholesky` (+ `_jvp`, `_vjp`) | Smooth diffeomorphism $\mathbb{R}^{10} \leftrightarrow \mathcal{S}_{++}^4$ between unconstrained Log-Cholesky coordinates and physically-consistent barycentric inertial parameters, with exact JVP/VJP in C++, Python, PyTorch (`articulus.torch`), and JAX (`articulus.jax`). |
| `at.rnea` / `aj.rnea(..., inertial_params=..., damping=..., friction=...)` | Batched differentiable inverse dynamics in PyTorch and JAX (XLA FFI) with analytical parameter VJPs on CPU and CUDA. |

### Approach 1: Linear Gauss–Newton (known payload offset)

=== "Python"

    ```python
    --8<-- "examples/python/08_system_identification.py:identify"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/08_system_identification.cpp:identify"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/08_system_identification.py:identify"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/08_system_identification.py:identify"
    ```

### Approach 2 (Alternative): Physically-consistent Log-Cholesky SysID

=== "Python"

    ```python
    --8<-- "examples/python/08_system_identification.py:identify_log_cholesky"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/08_system_identification.cpp:identify_log_cholesky"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/08_system_identification.py:identify_log_cholesky"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/08_system_identification.py:identify_log_cholesky"
    ```

## Checks

- **Approach 1 (known offset):** recovered damping ($<3\%$), friction ($<3\%$), and payload mass $1.75\,\text{kg}$ ($<2\%$).
- **Approach 2 (Log-Cholesky full 10-DoF):** recovered inertia is strictly SPD ($\mathbf{J} \succ 0$), damping ($<3\%$), friction ($<3\%$), loaded-body total mass ($<2\%$), loaded-body CoM error ($<1\,\text{cm}$), and torque RMSE near the $0.02\,\text{N}\cdot\text{m}$ noise floor.
- Note: Python, PyTorch, and JAX share `np.random.default_rng(seed)` for the ground-truth parameters and torque noise; C++ uses `std::mt19937_64(seed)`, drawing a different synthetic dataset with comparable recovery accuracy.

## Options

- `--samples N` — number of exciting trajectory samples (default `200`)
- `--noise SIGMA` — Gaussian torque measurement noise standard deviation in $\text{N}\cdot\text{m}$ (default `0.02`)
- `--seed S` — RNG seed (default `0`)
- `--device auto|cpu|cuda` (`gpu` also accepted in JAX) — device selection (PyTorch / JAX)

## Try it

=== "Python"

    ```sh
    python examples/python/08_system_identification.py --samples 200 --noise 0.02
    ```

=== "C++"

    ```sh
    ./build/articulus_example_08_system_identification --samples 200 --noise 0.02
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/08_system_identification.py --samples 200 --noise 0.02
    ```

=== "JAX"

    ```sh
    python examples/jax/08_system_identification.py --samples 200 --noise 0.02
    ```
