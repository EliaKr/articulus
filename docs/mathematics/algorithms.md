# Algorithms and references

This page summarizes every main algorithm in Articulus across **primal evaluation**, **dense derivatives**, **forward-mode JVPs** (including multi-tangent `TangentGroup` JVPs), and **reverse-mode VJPs**, together with the literature each implementation relies on.

Every cell in the tables below is tagged with one of three origin labels:

- **Direct:** faithfully implements a published algorithm in Articulus's frame and tangent conventions.
- **Adapted:** builds on a published method or formulation with structural changes (fused passes, local-frame reformulation, affine mimic specialization, or matrix-free contraction).
- **Articulus:** analytical algorithms developed specifically for Articulus, primarily the unified $O(N_b)$ matrix-free derivative-product recursions (JVPs, multi-tangent JVPs, and VJPs) and factorization-reusing solvers.

In the **JVP** column, **(MT)** marks algorithms that also support multi-tangent `TangentGroup` propagation (sharing one primal tree pass across $K$ tangent directions). For backend and PyTorch availability per function, see [Differentiation coverage](../differentiation/coverage.md). For complete derivations and proofs, see the [mathematics PDF](../articulus_math.pdf).

---

## Algorithm overview

### Kinematics, Jacobians, and configuration manifolds

| Algorithm | Primal | Dense | JVP | VJP | Primary references |
|---|---|---|---|---|---|
| Forward kinematics, velocities, accelerations (`frame_kinematics`) | Direct | Adapted | Adapted (MT) | Adapted | [Luh et al. 1980](#luh1980), [Featherstone 2008](#featherstone2008), [Carpentier et al. 2019](#carpentier2019) |
| Geometric Jacobians & $\dot{\boldsymbol{J}}$ (`body_jacobian`, `frame_jacobian`) | Direct | —<sup>1</sup> | Adapted (MT) | Adapted | [Whitney 1969](#whitney1969), [Orin & Schrader 1984](#orin1984), [Murray et al. 1994](#murray1994), [Singh et al. 2024](#singh2024) |
| Center of mass, $\boldsymbol{J}_{\text{com}}$, $\dot{\boldsymbol{J}}_{\text{com}}$ (`center_of_mass`) | Adapted | $\boldsymbol{J}_{\text{com}}$ | Adapted (MT) | Adapted | [Featherstone 2008](#featherstone2008), [Carpentier et al. 2019](#carpentier2019) |
| Configuration manifold ops (`integrate`, `difference`, `interpolate`) | Direct | Direct | Adapted (MT) | Adapted | [Solà et al. 2018](#sola2018), [Barfoot & Furgale 2014](#barfoot2014), [Barfoot 2017](#barfoot2017), [Iserles et al. 2000](#iserles2000) |

### Core dynamics and mass-matrix algorithms

| Algorithm | Primal | Dense | JVP | VJP | Primary references |
|---|---|---|---|---|---|
| Inverse dynamics (`rnea`) | Direct | Direct | Articulus (MT) | Adapted | [Luh et al. 1980](#luh1980), [Featherstone 2008](#featherstone2008), [Carpentier & Mansard 2018](#carpentier2018), [Singh et al. 2022](#singh2022), [Qiao et al. 2021](#qiao2021) |
| Forward dynamics (`aba`) | Direct | Adapted | Articulus (MT) | Articulus | [Featherstone 1983](#featherstone1983), [Featherstone 2008](#featherstone2008), [Carpentier & Mansard 2018](#carpentier2018), [Qiao et al. 2021](#qiao2021) |
| Joint-space mass matrix (`crba`) | Direct | — | — | — | [Walker & Orin 1982](#walker1982), [Featherstone 2008](#featherstone2008) |
| Direct inverse mass matrix (`inverse_mass_matrix`) | Direct<sup>2</sup> | — | — | — | [Carpentier 2018](#carpentier2018minv), [Featherstone 2005](#featherstone2005), [Chignoli et al. 2025](#chignoli2025) |
| Mass & inverse-mass products (`mass_matvec`, `inverse_mass_matvec`) | Adapted | —<sup>1</sup> | Composed<sup>3</sup> | Articulus | [Featherstone 2008](#featherstone2008) |

### Nonlinear effects, Coriolis, energy, and centroidal dynamics

| Algorithm | Primal | Dense | JVP | VJP | Primary references |
|---|---|---|---|---|---|
| Nonlinear effects & gravity (`nonlinear_effects`, `generalized_gravity`) | Direct | via RNEA | Articulus (MT) | Articulus | [Luh et al. 1980](#luh1980), [Featherstone 2008](#featherstone2008) |
| Coriolis matrix & products (`coriolis_matrix`, `coriolis_matvec`, `coriolis_transpose_matvec`) | Adapted | —<sup>1</sup> | Articulus (MT) | Articulus | [Echeandia & Wensing 2021](#echeandia2021), [Singh et al. 2024](#singh2024), [Carpentier et al. 2019](#carpentier2019) |
| Potential & kinetic energy (`potential_energy`, `kinetic_energy`) | Direct | —<sup>4</sup> | via gradient<sup>4</sup> | Gradient<sup>4</sup> | [Featherstone 2008](#featherstone2008) |
| Centroidal momentum, map & products (`centroidal_*`, 8 ops) | Direct / Adapted | Adapted | Articulus (MT) | Articulus | [Orin et al. 2013](#orin2013), [Carpentier et al. 2019](#carpentier2019) |

### Contacts, constrained dynamics, and simulation steps

| Algorithm | Primal | Dense | JVP | VJP | Primary references |
|---|---|---|---|---|---|
| Contact Jacobian, $\boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda}$, contact accel. (`contacts`) | Adapted | in RNEA/ABA | Adapted (MT) | Adapted | [Featherstone 2008](#featherstone2008), [Carpentier et al. 2019](#carpentier2019) |
| Constrained ABA, impulses & Delassus (`constrained_aba`, `impulse_dynamics`, `delassus`) | Adapted | Adapted | Articulus (MT) | Articulus | [Sathya & Carpentier 2025](#sathya2025constrained), [Sathya & Carpentier 2026](#sathya2026closedloop), [Carpentier et al. 2021](#carpentier2021), [Featherstone 2005](#featherstone2005), [Featherstone 2008](#featherstone2008) |
| Semi-implicit Euler steps (`step`, `constrained_step`) | Direct | Adapted | Adapted (MT) | Adapted | [Crouch & Grossman 1993](#crouch1993), [Iserles et al. 2000](#iserles2000), [Qiao et al. 2021](#qiao2021) |

### Cross-cutting modeling extensions

| Feature | Scope | Origin | Primary references |
|---|---|---|---|
| **Mimic joints** ($\boldsymbol{q}_m = \kappa \boldsymbol{q}_s + \beta$) | Integrated into **every** primal, dense, JVP, and VJP algorithm | Reduced dynamics, clustered ABA & dense derivs: **Adapted**<br>Matrix-free mimic JVP / VJP & clustered $\boldsymbol{M}_r^{-1}$ solve: **Articulus** | [Kumar et al. 2017](#kumar2017), [Kumar et al. 2022](#kumar2022), [Chignoli et al. 2025](#chignoli2025), [Volpi & Wensing 2026](#volpi2026) |
| **Joint dynamics** (armature, viscous damping, smooth Coulomb friction) | Integrated into **every** dynamics & constrained primal, dense, JVP, and VJP | Armature & damping: **Direct**<br>Smooth Coulomb friction & derivs: **Adapted** | [Featherstone 2008](#featherstone2008) |
| **Model, inertial & placement parameter derivatives** (inertias, placements, gravity, joint dynamics) | Matrix-free JVP (MT) & VJP on `rnea`, `aba`, `constrained_aba`, `impulse_dynamics`, `step`, `constrained_step`; dense `joint_torque_regressor`, `rnea_gravity_jacobian`, `rnea_joint_dynamics_jacobian`; Log-Cholesky SPD map & JVP/VJP | Dense regressor & Log-Cholesky SPD map: **Direct / Adapted**<br>Matrix-free parameter JVP (MT) & VJP across all dynamics & contact operators: **Articulus** | [Featherstone 2008](#featherstone2008), [Carpentier et al. 2019](#carpentier2019), [Wensing et al. 2018](#wensing2018), [Martinez et al. 2024](#martinez2024) |

<sup>1</sup> A dense derivative of a matrix-valued quantity ($\boldsymbol{J}$, $\boldsymbol{C}$, $\boldsymbol{M}\boldsymbol{x}$) would be a 3rd-order tensor; Articulus exposes matrix-free JVPs and VJPs instead.
<sup>2</sup> Direct implementation of [Carpentier (2018)](#carpentier2018minv) on ordinary trees; **Adapted** via affine mimic-cluster factorization ([Chignoli et al. 2025](#chignoli2025)) when mimic joints are present.
<sup>3</sup> The JVPs of $\boldsymbol{M}\boldsymbol{x}$ and $\boldsymbol{M}^{-1}\boldsymbol{x}$ are compositions of `rnea_jvp` and the primal mass solve rather than separate public entry points.
<sup>4</sup> Energies are scalar-valued: `potential_energy` and `kinetic_energy` optionally return their exact gradients ($\partial V/\partial\boldsymbol{q} = \boldsymbol{g}(\boldsymbol{q})$, and $\partial T/\partial\boldsymbol{q}, \partial T/\partial\boldsymbol{v} = \boldsymbol{M}\boldsymbol{v}$) directly from the primal call, which is the VJP and gives any JVP by inner product.

---

## Where we implement published algorithms directly

The core rigid-body recursions and Lie-group primitives follow the standard literature closely, with unified local-frame conventions (and tested numerically against [Pinocchio](#pinocchio) as an independent reference):

- **Spatial-vector algebra & kinematics:** The 6-D motion/force vector formalism and coordinate transforms follow [Featherstone (2008)](#featherstone2008) and [Featherstone (2010a,b)](#featherstone2010a), building on spatial operator algebra ([Rodriguez et al. 1991](#rodriguez1991), [Jain 2011](#jain2011)). Forward kinematics and body-local velocity/acceleration recursions follow [Luh, Walker & Paul (1980)](#luh1980) and [Featherstone (2008)](#featherstone2008).
- **Geometric Jacobians:** `body_jacobian` and `frame_jacobian` follow the classical spatial geometric Jacobian ([Whitney 1969](#whitney1969), [Orin & Schrader 1984](#orin1984), [Murray et al. 1994](#murray1994)) in `LOCAL`, `LOCAL_WORLD_ALIGNED`, and `WORLD` conventions.
- **RNEA, ABA, CRBA, and $\boldsymbol{M}^{-1}$:** `rnea` implements [Luh et al. (1980)](#luh1980) in Featherstone's spatial form ([Featherstone 2008](#featherstone2008), [Featherstone & Orin 2000](#featherstone2000)); `aba` implements [Featherstone (1983, 2008)](#featherstone1983); `crba` implements [Walker & Orin (1982)](#walker1982) and [Featherstone (2008)](#featherstone2008); and `inverse_mass_matrix` implements the direct articulated-body recursion of [Carpentier (2018)](#carpentier2018minv) (rooted in sparse $L^{\mathsf T}DL$ factorization, [Featherstone 2005](#featherstone2005)).
- **Dense RNEA derivatives:** `rnea_derivatives` implements the analytical partial derivatives of [Carpentier & Mansard (2018)](#carpentier2018) and [Singh et al. (2022)](#singh2022), written in Articulus's right-trivialized $\oplus$ tangent convention.
- **Centroidal momentum & CMM:** `centroidal_momentum`, `centroidal_map`, and `centroidal_map_time_variation` follow [Orin, Goswami & Lee (2013)](#orin2013).
- **Manifolds, rotations, and Lie-group integration:** Exponential/logarithm maps, right Jacobians, and closed-form $\mathrm{SE}(3)$ $\boldsymbol{Q}$-matrix formulas follow [Rodrigues (1840)](#rodrigues1840), [Solà et al. (2018)](#sola2018), [Barfoot & Furgale (2014)](#barfoot2014), [Barfoot (2017)](#barfoot2017), and [Bloesch et al. (2016)](#bloesch2016); rotation-matrix-to-quaternion extraction follows [Shepperd (1978)](#shepperd1978) and [Markley (2008)](#markley2008); Lie-group time stepping follows [Crouch & Grossman (1993)](#crouch1993), [Munthe-Kaas (1998)](#munthekaas1998), and [Iserles et al. (2000)](#iserles2000).

---

## Where we adapt prior work

Several algorithms build directly on published methods or libraries (notably [Pinocchio](#pinocchio) and [`generalized_rbda`](#chignoli2025)) with structural changes for single-pass reuse, matrix-free contraction, or unified backend execution:

- **Fused dense ABA derivatives (`aba_derivatives`):** Uses the implicit-function identity $\partial\boldsymbol{a}/\partial\boldsymbol{x} = -\boldsymbol{M}^{-1}\partial\boldsymbol{\tau}/\partial\boldsymbol{x}|_{\boldsymbol{a}^\star}$ of [Carpentier & Mansard (2018)](#carpentier2018), fused into a single pass that reuses primal ABA's $(U, D)$ factors for $\boldsymbol{M}^{-1}$ and applies a sparsity-aware ancestor/subtree contraction.
- **Kinematics, Jacobian, CoM, and contact derivatives:** Dense velocity/acceleration derivatives follow [Carpentier et al. (2019)](#carpentier2019) (Pinocchio's `computeForwardKinematicsDerivatives`), and Jacobian JVPs/VJPs compute matrix-free contractions of the kinematic Hessians ([Singh et al. 2024](#singh2024)) in $O(\text{depth})$ without forming 3rd-order tensors.
- **RNEA-VJP (`rnea_vjp`):** Analytical adjoints of articulated dynamics were also developed by [Qiao et al. (2021)](#qiao2021). Articulus derives its RNEA pullback directly by inner-product pairing with its local-frame RNEA-JVP, integrating mimic joints, contacts, and joint dynamics natively.
- **Constrained dynamics, impulses, and dense KKT derivatives:** The proximal recursive solver (`Recursive`) adapts the proximal inertia-augmentation ABA formulation of [Sathya & Carpentier (2025)](#sathya2025constrained) (`constrainedABA`, extended to internal kinematic loops by `LCABA` in [Sathya & Carpentier (2026)](#sathya2026closedloop)), while the direct tree-sparse $L^{\mathsf T}DL$ Delassus solve (`Direct`), impulse dynamics, and dense analytical derivatives adapt the proximal-sparse KKT framework of [Carpentier, Budhiraja & Mansard (2021)](#carpentier2021) (Pinocchio's `constraintDynamics`, `impulseDynamics`, and their derivatives) and [Featherstone (2005, 2008)](#featherstone2005).
- **Mimic joints (clustered ABA and dense derivatives):** Mimic joints are a special case of affine kinematic loops. Reduced-coordinate mimic dynamics adapts [Kumar et al. (2017)](#kumar2017), clustered ABA and clustered $\boldsymbol{M}_r^{-1}$ adapt the constraint-embedding / body-clustering framework of [Kumar et al. (2022)](#kumar2022) and [Chignoli et al. (2025)](#chignoli2025) (`generalized_rbda`) to affine mimic clusters with lowest-common-ancestor (LCA) open-variable elimination, and dense mimic derivatives parallel the constraint-embedding derivative treatment of [Volpi & Wensing (2026)](#volpi2026).
- **Coriolis matrix (`coriolis_matrix`):** Adapts the $O(Nd)$ CRBA-like composite pass of [Echeandia & Wensing (2021)](#echeandia2021) (and Pinocchio's `computeCoriolisMatrix`) to guarantee skew-symmetry of $\dot{\boldsymbol{M}} - 2\boldsymbol{C}$.
- **Centroidal dynamics dense derivatives:** Adapts Pinocchio's `computeCentroidalDynamicsDerivatives` ([Carpentier et al. 2019](#carpentier2019)) for $\partial\boldsymbol{h}_G/\partial\boldsymbol{q}$ and $\partial\dot{\boldsymbol{h}}_G/\partial(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a})$.
- **Semi-implicit Euler step derivatives:** Chains ABA / constrained-ABA derivatives with blockwise Lie-group `integrate` differentials, analogous to differentiable-simulation stepping in [Qiao et al. (2021)](#qiao2021).
- **Dense RNEA torque regressor & Log-Cholesky SPD inertias:** `joint_torque_regressor` adapts the $O(N_b\bar{d})$ barycentric regressor of [Featherstone (2008)](#featherstone2008) and [Carpentier et al. (2019)](#carpentier2019) (Pinocchio's `computeJointTorqueRegressor`) with mimic-row folding and optional placement, gravity, and joint-dynamics Jacobians in the same pass. `log_cholesky_to_inertial_params` and `inertial_params_to_log_cholesky` (+ JVP/VJP) implement the $4 \times 4$ pseudo-inertia SPD parameterization of [Wensing, Kim & Slotine (2018)](#wensing2018) and the unconstrained Log-Cholesky diffeomorphism of [Martinez, Griffin & Mastalli (2024)](#martinez2024).
- **Smooth Coulomb friction:** Models dry joint friction via the standard smooth approximation $F_k v_k / \sqrt{v_k^2 + s_k^2}$ so that every dynamics derivative remains $C^\infty$ at $v_k = 0$.

---

## What is specific to Articulus

Rather than claiming isolated textbook formulas as new, Articulus's main algorithmic contribution is **designing matrix-free analytical derivative products (JVPs, multi-tangent JVPs, and VJPs) as first-class $O(N_b)$ spatial tree primitives across the entire library**, sharing one header-only template core across scalar CPU, packed SIMD, and CUDA:

1. **Factorization-reusing implicit-function ABA JVP and VJP:** Instead of reversing through ABA's articulated-inertia Schur complements (as in [Qiao et al. 2021](#qiao2021)), Articulus pairs an $O(N_b)$ RNEA-JVP or RNEA-VJP evaluated at $\boldsymbol{a}^\star$ with a matrix-free $O(N_b)$ `MassSolve` that directly reuses the primal ABA $(U_i, D_i)$ factors. The same factorization-reuse pattern extends to `inverse_mass_matvec_vjp` and to mimic-cluster ABA-JVP / ABA-VJP (reusing cached cluster factors for bordered $\boldsymbol{M}_r^{-1}\boldsymbol{r}$ solves).
2. **Multi-tangent `TangentGroup` JVPs:** Propagates $K$ tangent directions simultaneously across kinematics, Jacobians, RNEA, ABA, nonlinear effects, gravity, Coriolis, centroidal dynamics, contacts, constrained dynamics, and simulation steps while sharing a single primal tree pass.
3. **Matrix-free KKT JVPs and VJPs for constrained and impulse dynamics:** Propagates tangents and cotangents through the converged saddle-point KKT system $\boldsymbol{K}(\delta\boldsymbol{a}, \delta\boldsymbol{\lambda}) = (\delta\boldsymbol{\tau}, \boldsymbol{0}) - \delta\boldsymbol{R}$ (independent of any proximal penalty $\mu$) by reusing the primal solver's factors, without assembling dense constraint-dynamics derivative matrices, including exact $\mathrm{SE}(3)$ Baumgarte log-error derivatives and redundant-contact nullspace projection.
4. **Unified matrix-free products and derivatives for secondary quantities:** Beyond RNEA and ABA, Articulus applies the same $O(N_b)$ matrix-free tree-pass design to the remaining inertial, momentum, and energy quantities so callers never have to assemble intermediate matrices or 3rd-order derivative tensors:
   - **Centroidal products & derivatives:** Exploiting the bilinear structure $\dot{\boldsymbol{A}}_G(\boldsymbol{q}, \boldsymbol{w})\boldsymbol{x} = \partial_{\boldsymbol{q}}(\boldsymbol{A}_G(\boldsymbol{q})\boldsymbol{x})[\boldsymbol{w}]$ lets all four products ($\boldsymbol{A}_G\boldsymbol{x}$, $\boldsymbol{A}_G^{\mathsf T}\boldsymbol{f}$, $\dot{\boldsymbol{A}}_G\boldsymbol{x}$, $\dot{\boldsymbol{A}}_G^{\mathsf T}\boldsymbol{f}$) and all 8 JVPs/VJPs share one $O(N_b)$ tree-pass pattern — avoiding assembly of the $6 \times n_v$ matrices $\boldsymbol{A}_G, \dot{\boldsymbol{A}}_G$ or the $6 \times n_v \times n_v$ tensor $\partial\boldsymbol{A}_G/\partial\boldsymbol{q}$ when only vector products or loss gradients are needed.
   - **Mass-product and Coriolis products/derivatives:** $O(N_b)$ VJPs of $\boldsymbol{M}\boldsymbol{x}$ and $\boldsymbol{M}^{-1}\boldsymbol{x}$ without forming $\partial\boldsymbol{M}/\partial\boldsymbol{q}$, and $O(N_b)$ matrix-free $\boldsymbol{C}\boldsymbol{x}$, $\boldsymbol{C}^{\mathsf T}\boldsymbol{x}$ plus JVPs/VJPs of $\boldsymbol{C}$, $\boldsymbol{C}\boldsymbol{x}$, and $\boldsymbol{C}^{\mathsf T}\boldsymbol{x}$ (provided for completeness in observer, passivity-based control, and learning pipelines).
   - **Direct $O(N_b)$ kinetic-energy gradient:** Two-pass subtree-momentum recursion for $\partial T/\partial\boldsymbol{q}$ in body-velocity coordinates, handling floating-base Euler–Poincaré semantics where $\partial T/\partial\boldsymbol{q} \neq \boldsymbol{C}^{\mathsf T}\boldsymbol{v}$.

---

## References

### Rigid-body dynamics and spatial algebra

- <a id="featherstone1983"></a>**Featherstone (1983).** R. Featherstone, *"The Calculation of Robot Dynamics Using Articulated-Body Inertias,"* The International Journal of Robotics Research, 2(1):13–30. [doi:10.1177/027836498300200102](https://doi.org/10.1177/027836498300200102)
- <a id="featherstone2000"></a>**Featherstone & Orin (2000).** R. Featherstone and D. Orin, *"Robot Dynamics: Equations and Algorithms,"* IEEE ICRA, pp. 826–834. [doi:10.1109/ROBOT.2000.844153](https://doi.org/10.1109/ROBOT.2000.844153)
- <a id="featherstone2005"></a>**Featherstone (2005).** R. Featherstone, *"Efficient Factorization of the Joint-Space Inertia Matrix for Branched Kinematic Trees,"* The International Journal of Robotics Research, 24(6):487–500. [doi:10.1177/0278364905054928](https://doi.org/10.1177/0278364905054928)
- <a id="featherstone2008"></a>**Featherstone (2008).** R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, Boston, MA. [doi:10.1007/978-1-4899-7560-7](https://doi.org/10.1007/978-1-4899-7560-7)
- <a id="featherstone2010a"></a>**Featherstone (2010a,b).** R. Featherstone, *"A Beginner's Guide to 6-D Vectors (Parts 1 & 2),"* IEEE Robotics & Automation Magazine, 17(3):83–94 and 17(4):88–99. [doi:10.1109/MRA.2010.937853](https://doi.org/10.1109/MRA.2010.937853) · [doi:10.1109/MRA.2010.939560](https://doi.org/10.1109/MRA.2010.939560)
- <a id="jain2011"></a>**Jain (2011).** A. Jain, *Robot and Multibody Dynamics: Analysis and Algorithms*, Springer, Boston, MA. [doi:10.1007/978-1-4419-7267-5](https://doi.org/10.1007/978-1-4419-7267-5)
- <a id="luh1980"></a>**Luh, Walker & Paul (1980).** J. Y. S. Luh, M. W. Walker, and R. P. C. Paul, *"On-Line Computational Scheme for Mechanical Manipulators,"* Journal of Dynamic Systems, Measurement, and Control, 102(2):69–76. [doi:10.1115/1.3149599](https://doi.org/10.1115/1.3149599)
- <a id="orin2013"></a>**Orin, Goswami & Lee (2013).** D. E. Orin, A. Goswami, and S.-H. Lee, *"Centroidal Dynamics of a Humanoid Robot,"* Autonomous Robots, 35(2–3):161–176. [doi:10.1007/s10514-013-9341-4](https://doi.org/10.1007/s10514-013-9341-4)
- <a id="rodriguez1991"></a>**Rodriguez, Jain & Kreutz-Delgado (1991).** G. Rodriguez, A. Jain, and K. Kreutz-Delgado, *"A Spatial Operator Algebra for Manipulator Modeling and Control,"* The International Journal of Robotics Research, 10(4):371–381. [doi:10.1177/027836499101000406](https://doi.org/10.1177/027836499101000406)
- <a id="walker1982"></a>**Walker & Orin (1982).** M. W. Walker and D. E. Orin, *"Efficient Dynamic Computer Simulation of Robotic Mechanisms,"* Journal of Dynamic Systems, Measurement, and Control, 104(3):205–211. [doi:10.1115/1.3139699](https://doi.org/10.1115/1.3139699)

### Jacobians

- <a id="murray1994"></a>**Murray, Li & Sastry (1994).** R. M. Murray, Z. Li, and S. S. Sastry, *A Mathematical Introduction to Robotic Manipulation*, CRC Press. [PDF](https://www.cse.lehigh.edu/~trink/Courses/RoboticsII/reading/murray-li-sastry-94-complete.pdf)
- <a id="orin1984"></a>**Orin & Schrader (1984).** D. E. Orin and W. W. Schrader, *"Efficient Computation of the Jacobian for Robot Manipulators,"* The International Journal of Robotics Research, 3(4):66–75. [doi:10.1177/027836498400300404](https://doi.org/10.1177/027836498400300404)
- <a id="whitney1969"></a>**Whitney (1969).** D. E. Whitney, *"Resolved Motion Rate Control of Manipulators and Human Prostheses,"* IEEE Transactions on Man-Machine Systems, 10(2):47–53. [doi:10.1109/TMMS.1969.299896](https://doi.org/10.1109/TMMS.1969.299896)

### Analytical derivatives, Coriolis, constrained dynamics, and $\boldsymbol{M}^{-1}$

- <a id="carpentier2018minv"></a>**Carpentier (2018).** J. Carpentier, *"Analytical Inverse of the Joint Space Inertia Matrix,"* Technical Report hal-01790934, LAAS-CNRS. [hal-01790934](https://laas.hal.science/hal-01790934)
- <a id="carpentier2018"></a>**Carpentier & Mansard (2018).** J. Carpentier and N. Mansard, *"Analytical Derivatives of Rigid Body Dynamics Algorithms,"* Robotics: Science and Systems (RSS) XIV. [doi:10.15607/RSS.2018.XIV.038](https://doi.org/10.15607/RSS.2018.XIV.038)
- <a id="carpentier2019"></a>**Carpentier et al. (2019).** J. Carpentier, G. Saurel, G. Buondonno, J. Mirabel, F. Lamiraux, O. Stasse, and N. Mansard, *"The Pinocchio C++ Library: A Fast and Flexible Implementation of Rigid Body Dynamics Algorithms and Their Analytical Derivatives,"* IEEE/SICE SII, pp. 614–619. [doi:10.1109/SII.2019.8700380](https://doi.org/10.1109/SII.2019.8700380)
- <a id="carpentier2021"></a>**Carpentier, Budhiraja & Mansard (2021).** J. Carpentier, R. Budhiraja, and N. Mansard, *"Proximal and Sparse Resolution of Constrained Dynamic Equations,"* Robotics: Science and Systems (RSS) XVII. [RSS 2021](http://www.roboticsproceedings.org/rss17/p017.html) · [hal-03271811](https://inria.hal.science/hal-03271811)
- <a id="echeandia2021"></a>**Echeandia & Wensing (2021).** S. Echeandia and P. M. Wensing, *"Numerical Methods to Compute the Coriolis Matrix and Christoffel Symbols for Rigid-Body Systems,"* ASME Journal of Computational and Nonlinear Dynamics, 16(9):091004. [arXiv:2010.01033](https://arxiv.org/abs/2010.01033)
- <a id="qiao2021"></a>**Qiao et al. (2021).** Y.-L. Qiao, J. Liang, V. Koltun, and M. C. Lin, *"Efficient Differentiable Simulation of Articulated Bodies,"* ICML, PMLR 139:8661–8671. [PMLR](https://proceedings.mlr.press/v139/qiao21a.html)
- <a id="sathya2025constrained"></a>**Sathya & Carpentier (2025).** A. S. Sathya and J. Carpentier, *"Constrained Articulated Body Dynamics Algorithms,"* IEEE Transactions on Robotics, 41:430–449. [doi:10.1109/TRO.2024.3502515](https://doi.org/10.1109/TRO.2024.3502515)
- <a id="sathya2026closedloop"></a>**Sathya & Carpentier (2026).** A. S. Sathya and J. Carpentier, *"Constrained Articulated Body Algorithms for Closed-Loop Mechanisms,"* IEEE Transactions on Robotics, 42:819–838. [doi:10.1109/TRO.2026.3651683](https://doi.org/10.1109/TRO.2026.3651683)
- <a id="singh2022"></a>**Singh, Russell & Wensing (2022).** S. Singh, R. P. Russell, and P. M. Wensing, *"Efficient Analytical Derivatives of Rigid-Body Dynamics Using Spatial Vector Algebra,"* IEEE Robotics and Automation Letters, 7(2):1776–1783. [doi:10.1109/LRA.2022.3141194](https://doi.org/10.1109/LRA.2022.3141194)
- <a id="singh2024"></a>**Singh, Russell & Wensing (2024).** S. Singh, R. P. Russell, and P. M. Wensing, *"On Second-Order Derivatives of Rigid-Body Dynamics: Theory and Implementation,"* IEEE Transactions on Robotics, 40:2233–2253. [doi:10.1109/TRO.2024.3370002](https://doi.org/10.1109/TRO.2024.3370002)
- <a id="wensing2018"></a>**Wensing, Kim & Slotine (2018).** P. M. Wensing, S. Kim, and J.-J. E. Slotine, *"Linear Matrix Inequalities for Physically Consistent Inertial Parameter Identification: A Statistical Perspective on the Mass Distribution,"* IEEE Robotics and Automation Letters, 3(1):60–67. [doi:10.1109/LRA.2017.2729659](https://doi.org/10.1109/LRA.2017.2729659)
- <a id="martinez2024"></a>**Martinez, Griffin & Mastalli (2024).** S. Martinez, R. Griffin, and C. Mastalli, *"Multi-Contact Inertial Parameters Estimation and Localization in Legged Robots,"* arXiv:2403.17161. [arXiv](https://arxiv.org/abs/2403.17161)

### Mimic joints and kinematic loops

- <a id="chignoli2025"></a>**Chignoli et al. (2025).** M. Chignoli, N. Adrian, S. Kim, and P. M. Wensing, *"A Propagation Perspective on Recursive Forward Dynamics for Systems with Kinematic Loops,"* IEEE Transactions on Robotics (arXiv:2311.13732). [arXiv](https://arxiv.org/abs/2311.13732) · [generalized\_rbda](https://github.com/ROAM-Lab-ND/generalized_rbda)
- <a id="kumar2017"></a>**Kumar et al. (2017).** S. Kumar, M. Simnofske, B. Bongardt, A. Müller, and F. Kirchner, *"Integrating Mimic Joints into Dynamics Algorithms: Exemplified by the Hybrid Recupera Exoskeleton,"* Advances in Robotics (AIR'17), ACM. [doi:10.1145/3132446.3134891](https://doi.org/10.1145/3132446.3134891)
- <a id="kumar2022"></a>**Kumar et al. (2022).** R. Kumar, S. Kumar, A. Müller, and F. Kirchner, *"Modular and Hybrid Numerical-Analytical Approach — A Case Study on Improving Computational Efficiency for Series-Parallel Hybrid Robots,"* IEEE/RSJ IROS. [doi:10.1109/IROS47612.2022.9981474](https://doi.org/10.1109/IROS47612.2022.9981474)
- <a id="volpi2026"></a>**Volpi & Wensing (2026).** D. J. Volpi and P. M. Wensing, *"Adapting Rigid-Body Dynamics Derivatives for Constraint Embedding Closed-Chain Models,"* IEEE Robotics and Automation Letters (arXiv:2609.21024). [arXiv](https://arxiv.org/abs/2609.21024)

### Lie groups, rotations, and geometric integration

- <a id="barfoot2014"></a>**Barfoot & Furgale (2014).** T. D. Barfoot and P. T. Furgale, *"Associating Uncertainty With Three-Dimensional Poses for Use in Estimation Problems,"* IEEE Transactions on Robotics, 30(3):679–693. [doi:10.1109/TRO.2014.2298059](https://doi.org/10.1109/TRO.2014.2298059)
- <a id="barfoot2017"></a>**Barfoot (2017).** T. D. Barfoot, *State Estimation for Robotics*, Cambridge University Press. [doi:10.1017/9781316671528](https://doi.org/10.1017/9781316671528)
- <a id="bloesch2016"></a>**Bloesch et al. (2016).** M. Bloesch et al., *"A Primer on the Differential Calculus of 3D Orientations,"* arXiv:1606.05285. [arXiv](https://arxiv.org/abs/1606.05285)
- <a id="crouch1993"></a>**Crouch & Grossman (1993).** P. E. Crouch and R. Grossman, *"Numerical Integration of Ordinary Differential Equations on Manifolds,"* Journal of Nonlinear Science, 3(1):1–33. [doi:10.1007/BF02429858](https://doi.org/10.1007/BF02429858)
- <a id="iserles2000"></a>**Iserles et al. (2000).** A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett, and A. Zanna, *"Lie-Group Methods,"* Acta Numerica, 9:215–365. [doi:10.1017/S0962492900002154](https://doi.org/10.1017/S0962492900002154)
- <a id="markley2008"></a>**Markley (2008).** F. L. Markley, *"Unit Quaternion from Rotation Matrix,"* Journal of Guidance, Control, and Dynamics, 31(2):440–442. [doi:10.2514/1.31730](https://doi.org/10.2514/1.31730)
- <a id="munthekaas1998"></a>**Munthe-Kaas (1998).** H. Munthe-Kaas, *"Runge–Kutta Methods on Lie Groups,"* BIT Numerical Mathematics, 38(1):92–111. [doi:10.1007/BF02510919](https://doi.org/10.1007/BF02510919)
- <a id="rodrigues1840"></a>**Rodrigues (1840).** O. Rodrigues, *"Des lois géométriques qui régissent les déplacements d'un système solide dans l'espace,"* Journal de Mathématiques Pures et Appliquées, 5:380–440.
- <a id="shepperd1978"></a>**Shepperd (1978).** S. W. Shepperd, *"Quaternion from Rotation Matrix,"* Journal of Guidance and Control, 1(3):223–224. [doi:10.2514/3.55767b](https://doi.org/10.2514/3.55767b)
- <a id="sola2018"></a>**Solà, Deray & Atchuthan (2018).** J. Solà, J. Deray, and D. Atchuthan, *"A Micro Lie Theory for State Estimation in Robotics,"* arXiv:1812.01537. [arXiv](https://arxiv.org/abs/1812.01537)

### Reference software

- <a id="pinocchio"></a>**Pinocchio.** J. Carpentier et al., [GitHub](https://github.com/stack-of-tasks/pinocchio) ([Carpentier et al. 2019](#carpentier2019)). Used as an independent reference implementation in the test suite and benchmarks.
