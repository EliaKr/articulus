# 08. System identification

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_system_identification.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/08_system_identification.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/08_system_identification.py){ .md-button }

**Robot:** Franka Emika Panda (`panda`, fixed base, $n_q = 8$, $n_v = 8$, 7 actuated arm joints + unknown rigid-body payload at `panda_ee`)

Recover unknown **joint viscous damping** $\boldsymbol{d} \in \mathbb{R}^7$, **smooth Coulomb dry friction** $\boldsymbol{f}_c \in \mathbb{R}^7$, and a **full rigid-body end-effector payload mass** $m_{\text{pay}} \in \mathbb{R}$ ($k = 15$ parameters total) from $N = 200$ noisy $(\boldsymbol{q}_s, \boldsymbol{v}_s, \boldsymbol{a}_s, \boldsymbol{\tau}^{\text{meas}}_s)$ trajectory observations on a Panda arm using Articulus's analytical parameter derivatives: the dense RNEA torque regressor `joint_torque_regressor` (C++ & Python) and matrix-free analytical parameter VJP directly through `articulus.torch.rnea` (PyTorch).

![True vs recovered joint damping, Coulomb friction, and payload mass](../assets/examples/08_sysid-light.svg#only-light)
![True vs recovered joint damping, Coulomb friction, and payload mass](../assets/examples/08_sysid-dark.svg#only-dark)

## Mathematical formulation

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

In PyTorch, `at.rnea(..., inertial_params=pi, damping=damp, friction=fric, friction_velocity=fvel)` computes the exact analytical parameter VJP directly in `loss.backward()` (automatically summing gradients across all $N = 200$ samples for shared parameter tensors), which L-BFGS optimizes end-to-end on CPU or CUDA.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `model.with_inertia(b, I).with_damping(d).with_friction(f, v_scale)` | Immutable builders returning a new `Model` with the true rigid-body payload inertia, viscous damping, and smooth Coulomb friction — used to synthesize ground-truth plant measurements. |
| `joint_torque_regressor(..., damping=True, friction=True)` | Computes the dense inertial torque regressor $\boldsymbol{Y} \in \mathbb{R}^{n_v \times 10 N_b}$ and exact joint-dynamics Jacobians $\partial\boldsymbol{\tau}/\partial\boldsymbol{d}$, $\partial\boldsymbol{\tau}/\partial\boldsymbol{f}_c$ in one pass (scalar C++ or batched SIMD via `articulus.batch`). |
| `at.rnea(..., inertial_params=..., damping=..., friction=...)` | Batched differentiable inverse dynamics in PyTorch with analytical parameter VJPs on CPU and CUDA. |

### Identification with analytical parameter derivatives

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
