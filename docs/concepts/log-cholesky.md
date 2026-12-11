# Physically consistent inertias (Log-Cholesky)

A rigid body's dynamics are linear in its 10 standard barycentric inertial parameters $\boldsymbol{\pi} \in \mathbb{R}^{10}$, which makes them convenient for system identification and gradient-based learning. However, not every vector in $\mathbb{R}^{10}$ corresponds to a physically realizable mass distribution. Articulus natively exposes the **Log-Cholesky pseudo-inertia parameterization** to optimize full 10-DoF inertias over unconstrained $\mathbb{R}^{10}$ while guaranteeing strict physical consistency at every step.

## Physical consistency and the pseudo-inertia matrix

In Articulus, the standard barycentric vector of a body is ordered as

$$
\boldsymbol{\pi} = \bigl[\,m,\; h_x,\; h_y,\; h_z,\; I_{xx}^o,\; I_{xy}^o,\; I_{yy}^o,\; I_{xz}^o,\; I_{yz}^o,\; I_{zz}^o\,\bigr]^\top \in \mathbb{R}^{10},
$$

where $m$ is the mass, $\boldsymbol{h} = m\boldsymbol{c}$ is the first moment of mass, and $\boldsymbol{I}_o = \boldsymbol{I}_C - m[\boldsymbol{c}]_\times^2$ is the rotational inertia about the body frame origin.

A vector $\boldsymbol{\pi}$ represents a valid non-degenerate rigid body if and only if $m > 0$, the center-of-mass inertia $\boldsymbol{I}_C$ is symmetric positive definite, and its principal moments satisfy the triangle inequalities ($I_1 + I_2 > I_3$ and cyclic permutations). Equivalently, the $4 \times 4$ **pseudo-inertia matrix** ([Wensing, Kim & Slotine, 2018](#references)) is strictly symmetric positive definite:

$$
\boldsymbol{J}(\boldsymbol{\pi}) = \begin{bmatrix} \boldsymbol{\Sigma} & \boldsymbol{h} \\ \boldsymbol{h}^\top & m \end{bmatrix} \in \mathcal{S}_{++}^4,
\qquad
\boldsymbol{\Sigma} = \tfrac{1}{2}\operatorname{tr}(\boldsymbol{I}_o)\boldsymbol{I}_3 - \boldsymbol{I}_o,
\qquad
\boldsymbol{I}_o = \operatorname{tr}(\boldsymbol{\Sigma})\boldsymbol{I}_3 - \boldsymbol{\Sigma}.
$$

Unconstrained least squares or gradient steps directly in $\boldsymbol{\pi}$ can leave $\mathcal{S}_{++}^4$ under measurement noise or partial excitation, causing negative masses, non-SPD mass matrices, or diverged forward dynamics.

## The Log-Cholesky diffeomorphism

Any $\boldsymbol{J} \in \mathcal{S}_{++}^4$ admits a unique lower-triangular Cholesky factor $\boldsymbol{L}$ with strictly positive diagonal entries ($\boldsymbol{J} = \boldsymbol{L}\boldsymbol{L}^\top$). Taking the logarithm of the four diagonal entries yields a smooth bijection $\mathbb{R}^{10} \leftrightarrow \mathcal{S}_{++}^4$ ([Martinez, Griffin & Mastalli, 2024](#references)):

$$
\boldsymbol{\theta} = \bigl[\,\log L_{00},\; \log L_{11},\; \log L_{22},\; \log L_{33},\; L_{10},\; L_{20},\; L_{21},\; L_{30},\; L_{31},\; L_{32}\,\bigr]^\top \in \mathbb{R}^{10},
$$

$$
\boldsymbol{L}(\boldsymbol{\theta}) = \begin{bmatrix}
e^{\theta_0} & 0 & 0 & 0 \\
\theta_4 & e^{\theta_1} & 0 & 0 \\
\theta_5 & \theta_6 & e^{\theta_2} & 0 \\
\theta_7 & \theta_8 & \theta_9 & e^{\theta_3}
\end{bmatrix}
\;\longmapsto\;
\boldsymbol{J} = \boldsymbol{L}\boldsymbol{L}^\top \succ 0
\;\longmapsto\;
\boldsymbol{\pi}(\boldsymbol{\theta}).
$$

Every $\boldsymbol{\theta} \in \mathbb{R}^{10}$ maps to a strictly physically consistent inertia, and every strictly physically consistent inertia maps back to a unique $\boldsymbol{\theta} \in \mathbb{R}^{10}$.

## Using Log-Cholesky in Articulus

Articulus provides the forward map, inverse map (rejecting non-SPD inputs), and exact analytical JVP/VJP in C++, Python (`articulus`), and PyTorch (`articulus.torch`), supporting arbitrary leading batch dimensions `(..., 10)`.

=== "Python"

    ```python
    import numpy as np
    import articulus as arti

    # Convert a body's nominal inertia to unconstrained Log-Cholesky coordinates
    pi_nom = arti.inertial_params_from_inertia(model.inertia(body))
    theta = arti.inertial_params_to_log_cholesky(pi_nom)       # raises ValueError if J(pi) <= 0

    # Map any unconstrained theta in R^10 back to strictly SPD barycentric parameters
    pi = arti.log_cholesky_to_inertial_params(theta)
    inertia = arti.inertia_from_inertial_params(pi)

    # Exact directional derivative (JVP) and pullback (VJP)
    pi, d_pi = arti.log_cholesky_to_inertial_params_jvp(theta, d_theta)
    theta_bar = arti.log_cholesky_to_inertial_params_vjp(theta, pi_bar)
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/parameter_derivatives.hpp>

    double theta[10], pi[10], d_pi[10], theta_bar[10];

    // Returns false if the inertia is not strictly SPD
    bool ok = articulus::spatial_to_log_cholesky(model.inertia()[body], theta);

    // Unconstrained R^10 -> strictly SPD barycentric parameters or SpatialInertia
    articulus::log_cholesky_to_inertial_params(theta, pi);
    auto inertia = articulus::log_cholesky_to_spatial(theta);

    // Exact JVP and VJP (ARTICULUS_HD: works on CPU and CUDA)
    articulus::log_cholesky_to_inertial_params_jvp(theta, d_theta, pi, d_pi);
    articulus::log_cholesky_to_inertial_params_vjp(theta, pi_bar, theta_bar);
    ```

=== "PyTorch"

    ```python
    import torch
    import articulus.torch as at

    # Works on CPU and CUDA, with backward(), forward_ad, torch.compile, and CUDA graphs
    theta = at.inertial_params_to_log_cholesky(pi_nom).detach().clone().requires_grad_(True)
    pi = at.log_cholesky_to_inertial_params(theta)

    tau = at.rnea(model, q, v, a, inertial_params=pi)
    loss = 0.5 * (tau - tau_meas).square().mean()
    loss.backward()   # theta.grad is exact; every optimizer step stays strictly SPD
    ```

## Where it fits

- **System identification:** combine `joint_torque_regressor` with `log_cholesky_to_inertial_params_jvp` for sub-millisecond Gauss–Newton / Levenberg–Marquardt, or plug `at.log_cholesky_to_inertial_params` directly into `at.rnea` in PyTorch. See [Example 08 — System identification](../examples/08_system_identification.md) for a side-by-side comparison against linear-in-parameters SysID.
- **Differentiable simulation & co-design:** compose `log_cholesky_to_inertial_params` with `aba`, `constrained_aba`, or `step` parameter VJPs to optimize link mass distributions safely without non-SPD failures. See [Per-robot parameters](../guides/parameters.md).

## References

- P. M. Wensing, S. Kim, and J.-J. E. Slotine, *Linear Matrix Inequalities for Physically Consistent Inertial Parameter Identification: A Statistical Perspective on the Mass Distribution*, IEEE Robotics and Automation Letters (RA-L), 3(1):60–67, 2018. [doi:10.1109/LRA.2017.2729659](https://doi.org/10.1109/LRA.2017.2729659)
- S. Martinez, R. Griffin, and C. Mastalli, *Multi-Contact Inertial Parameters Estimation and Localization in Legged Robots*, 2024. [arXiv:2403.17161](https://arxiv.org/abs/2403.17161)
