# 08. System identification

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_system_identification.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/08_system_identification.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/08_system_identification.py){ .md-button }

**Robot:** Franka Emika Panda (`panda`, fixed base, $n_q = 8$, $n_v = 8$, 7 actuated arm joints + unknown payload on `panda_ee`)

Recover unknown **joint viscous damping** $\boldsymbol{d} \in \mathbb{R}^7$, **smooth Coulomb dry friction** $\boldsymbol{f}_c \in \mathbb{R}^7$, and an **end-effector payload mass** $m_{\text{pay}} \in \mathbb{R}$ ($k = 15$ parameters total) from $N = 200$ noisy $(\boldsymbol{q}_s, \boldsymbol{v}_s, \boldsymbol{a}_s, \boldsymbol{\tau}^{\text{meas}}_s)$ trajectory observations on a Panda arm via linear least-squares / Gauss–Newton on the inverse-dynamics residual.

![True vs recovered joint damping, Coulomb friction, and payload mass](../assets/examples/08_sysid-light.svg#only-light)
![True vs recovered joint damping, Coulomb friction, and payload mass](../assets/examples/08_sysid-dark.svg#only-dark)

## Mathematical formulation

In Articulus's joint-dynamics model, joint damping and smooth Coulomb friction enter inverse dynamics linearly:

$$
\boldsymbol{\tau}_{\text{pred}}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a};\,\boldsymbol{\theta})
= \underbrace{\operatorname{RNEA}_{\text{nom}}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a})}_{\text{known nominal model}}
+ \operatorname{diag}(\boldsymbol{v})\,\boldsymbol{d}
+ \operatorname{diag}\!\left(\tanh(\boldsymbol{v} / v_s)\right)\boldsymbol{f}_c
+ \boldsymbol{J}_{\text{ee},z}(\boldsymbol{q})^{\mathsf T}(m_{\text{pay}} g),
$$

where $\boldsymbol{J}_{\text{ee},z}(\boldsymbol{q}) \in \mathbb{R}^{1 \times n_v}$ is row 5 (world-$z$ linear velocity) of the `LOCAL_WORLD_ALIGNED` end-effector Jacobian, and $g = -g_z > 0$ (counteracting a downward payload weight $-m_{\text{pay}} g \hat{\boldsymbol{e}}_z$ adds $+\boldsymbol{J}_{\text{ee},z}^{\mathsf T} m_{\text{pay}} g$ to required joint torque).

Collecting the unknown parameters into $\boldsymbol{\theta} = [\boldsymbol{d}^{\mathsf T},\;\boldsymbol{f}_c^{\mathsf T},\;m_{\text{pay}}]^{\mathsf T} \in \mathbb{R}^{15}$, the inverse-dynamics residual for sample $s$ is affine in $\boldsymbol{\theta}$:

$$
\boldsymbol{r}_s(\boldsymbol{\theta}) = \boldsymbol{r}_{0,s} + \boldsymbol{\Phi}_s\,\boldsymbol{\theta}, \qquad
\boldsymbol{r}_{0,s} = \operatorname{RNEA}_{\text{nom}}(\boldsymbol{q}_s, \boldsymbol{v}_s, \boldsymbol{a}_s) - \boldsymbol{\tau}^{\text{meas}}_s, \qquad
\boldsymbol{\Phi}_s = \begin{bmatrix}\operatorname{diag}(\boldsymbol{v}_s) & \operatorname{diag}(\tanh(\boldsymbol{v}_s / v_s)) & g\,\boldsymbol{J}_{\text{ee},z}(\boldsymbol{q}_s)^{\mathsf T}\end{bmatrix}.
$$

Because the residual is linear in $\boldsymbol{\theta}$, Gauss–Newton converges in a **single** $15 \times 15$ Cholesky solve of the regularized normal equations:

$$
\left(\sum_{s=1}^{N} \boldsymbol{\Phi}_s^{\mathsf T}\boldsymbol{\Phi}_s + \epsilon \boldsymbol{I}_{15}\right)\boldsymbol{\theta} = -\sum_{s=1}^{N} \boldsymbol{\Phi}_s^{\mathsf T}\boldsymbol{r}_{0,s}.
$$

Rich multi-frequency sinusoidal excitation ($\omega_j = 1.2 + 0.35 j\,\text{rad/s}$) ensures $\sum_s \boldsymbol{\Phi}_s^{\mathsf T}\boldsymbol{\Phi}_s$ is well-conditioned so viscous damping, dry friction, and payload mass separate cleanly even under Gaussian torque measurement noise ($\sigma = 0.02\,\text{N}\cdot\text{m}$).

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `model.with_damping(d).with_friction(f, v_scale)` | Immutable builder returning a new `Model` with joint viscous damping $\boldsymbol{d}$ and smooth Coulomb friction $\boldsymbol{f}\odot\tanh(\boldsymbol{v}/v_s)$ — used here to synthesize ground-truth plant measurements. |
| `rnea(model, ws, q, v, a, tau_out)` | Evaluates $\operatorname{RNEA}_{\text{nom}}$ for every sample (sequentially in C++/Python, or batched across all $N = 200$ samples in one GPU/CPU call via `at.rnea` in PyTorch). |
| `frame_jacobian(model, ws, q, ee_frame, J_out, LWA)` | Computes the $6 \times n_v$ world-aligned Jacobian at `panda_ee`; row 5 (`J_ee[j * 6 + 5]` in column-major C++, `J_ee[5, :]` in Python, `J_ee[:, 5, :]` in PyTorch) gives the vertical sensitivity to payload mass. |

### Regressor assembly and normal-equation solve

=== "C++"

    ```cpp
    --8<-- "examples/cpp/08_system_identification.cpp:identify"
    ```

=== "Python"

    ```python
    --8<-- "examples/python/08_system_identification.py:identify"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/08_system_identification.py:identify"
    ```

## Checks

- Recovered joint damping vector matches ground truth within $3\%$ relative error.
- Recovered Coulomb friction vector matches ground truth within $3\%$ relative error.
- Recovered payload mass ($1.75\,\text{kg}$) matches ground truth within $2\%$ relative error.

## Options

- `--samples N` — number of exciting trajectory samples (default `200`)
- `--noise SIGMA` — Gaussian torque measurement noise standard deviation in $\text{N}\cdot\text{m}$ (default `0.02`)
- `--seed S` — RNG seed
- `--device auto|cpu|cuda` — device selection (PyTorch)

## Try it

=== "C++"

    ```sh
    ./build/articulus_example_08_system_identification --samples 200 --noise 0.02
    ```

=== "Python"

    ```sh
    python examples/python/08_system_identification.py --samples 200 --noise 0.02
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/08_system_identification.py --samples 200 --noise 0.02
    ```
