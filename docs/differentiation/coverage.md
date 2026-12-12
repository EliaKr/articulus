# Coverage

Every derivative below is analytical and exists on the scalar CPU, SIMD and CUDA backends, in single and
double precision, unless the notes say otherwise. The last column is `articulus.torch`, where each
function is a differentiable PyTorch operation supporting both reverse mode (via the VJP) and forward mode
(`torch.autograd.forward_ad`, via the JVP).

| Function | Dense | JVP | VJP | PyTorch | Notes |
|---|:---:|:---:|:---:|:---:|---|
| **Kinematics** | | | | | |
| `frame_kinematics` — pose `(q)` | ✓ | ✓ | ✓ | ✓ | dense: `frame_jacobian` (single or multiple frames) |
| `frame_kinematics` — velocity `(q, v)` | ✓ | ✓ | ✓ | ✓ | dense: `frame_velocity_derivatives` in `LOCAL`, `LOCAL_WORLD_ALIGNED`, or `WORLD` |
| `frame_kinematics` — acceleration `(q, v, a)` | ✓ | ✓ | ✓ | ✓ | dense: `frame_acceleration_derivatives` (spatial acceleration excluding gravity) |
| `frame_jacobian`, `body_jacobian` | | ✓ | ✓ | ✓ | single or multiple frames/bodies; derivative of the Jacobian without the 3-index tensor |
| `center_of_mass` | | ✓ | ✓ | ✓ | dense: `center_of_mass_jacobian`; JVP and VJP support position `(q)`, velocity `(q, v)`, and classical acceleration `(q, v, a)` on scalar, SIMD, CUDA and PyTorch |
| `center_of_mass_jacobian` | | ✓ | ✓ | ✓ | |
| **Dynamics** | | | | | |
| `rnea` (inverse dynamics) | ✓ | ✓ | ✓ | ✓ | the derivative in `a` is the mass matrix |
| `aba` (forward dynamics) | ✓ | ✓ | ✓ | ✓ | the derivative in `tau` is `inverse_mass_matrix` |
| `mass_matvec` ($\boldsymbol{M}(\boldsymbol{q})\,\boldsymbol{x}$) | | ✓ | ✓ | ✓ | itself the JVP of `rnea` in `a`; dense: `crba`; JVP is public in Python/PyTorch (`detail::` helper in C++) |
| `inverse_mass_matvec` ($\boldsymbol{M}(\boldsymbol{q})^{-1}\boldsymbol{x}$) | | ✓ | ✓ | ✓ | dense: `inverse_mass_matrix`; JVP is public in Python/PyTorch (`detail::` helper in C++) |
| `nonlinear_effects`, `generalized_gravity` | | ✓ | ✓ | ✓ | dense: `rnea_derivatives` at `a = 0` |
| `potential_energy`, `kinetic_energy` | | ✓ | ✓ | ✓ | gradients are optional outputs of the functions themselves; standalone JVPs are public in Python, PyTorch, and C++ `articulus::cuda` |
| `coriolis_matrix` | | ✓ | ✓ | ✓ | |
| `coriolis_matvec`, `coriolis_transpose_matvec` | | ✓ | ✓ | ✓ | |
| **Centroidal dynamics** | | | | | |
| `centroidal_momentum` and its time variation | ✓ | ✓ | ✓ | ✓ | dense: `centroidal_dynamics_derivatives` |
| `centroidal_map` and its time variation | | ✓ | ✓ | ✓ | the JVP of the map along `dq` is its time variation at `v = dq`; on CUDA the maps are `centroidal_map_columns` |
| products with the map, its transpose and its time variation | | ✓ | ✓ | ✓ | |
| **Contacts** | | | | | |
| `rnea`, `aba` with contact forces | ✓ | ✓ | ✓ | ✓ | the forces' tangents and cotangents go through `ContactForces` |
| `contact_jacobian_transpose_matvec` ($\boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda}$) | | ✓ | ✓ | ✓ | dense: `contact_jacobian` |
| `contact_acceleration` ($\boldsymbol{J}_c\,\boldsymbol{a} + \dot{\boldsymbol{J}}_c\,\boldsymbol{v}$) | | ✓ | ✓ | ✓ | |
| **Constrained dynamics** | | | | | |
| `constrained_aba` | ✓ | ✓ | ✓ | ✓ | implicit-function derivatives of the converged solution |
| `impulse_dynamics` | ✓ | ✓ | ✓ | ✓ | |
| **Simulation** | | | | | |
| `step`, `constrained_step` (semi-implicit Euler) | ✓ | ✓ | ✓ | ✓ | scalar, SIMD and CUDA; dense: `step_derivatives`, `constrained_step_derivatives` |
| **Configuration operations** | | | | | |
| `integrate`, `difference`, `interpolate` | ✓ | ✓ | ✓ | ✓ | block-diagonal over the joints; no workspace |
| **Model, inertial & placement parameters** | | | | | |
| `rnea`, `aba`, `constrained_aba`, `impulse_dynamics`, `step`, `constrained_step` w.r.t. parameters | | ✓ | ✓ | ✓ | physical `(mass, com, inertia_com)` or standard `inertial_params`, 6D `placements` / 3D link offsets, `gravity`, `armature`, `damping`, `friction`; supports `tangent_group` |
| `joint_torque_regressor`, `rnea_gravity_jacobian`, `rnea_joint_dynamics_jacobian` | ✓ | | | ✓ | $O(N_b\bar{d})$ dense $\partial\boldsymbol{\tau}/\partial\boldsymbol{\pi}$, plus optional placement, gravity, and joint-dynamics Jacobians; in PyTorch these return dense Jacobian tensors directly (detached from autograd) |
| `log_cholesky_to_inertial_params` | | ✓ | ✓ | ✓ | smooth $\mathbb{R}^{10} \to \mathcal{S}_{++}^4$ map with analytical `_jvp`/`_vjp` across C++, Python, and PyTorch ([Log-Cholesky](../concepts/log-cholesky.md)) |
| `inertial_params_to_log_cholesky` | | | | ✓ | inverse map $\mathcal{S}_{++}^4 \to \mathbb{R}^{10}$; differentiable in PyTorch via Cholesky autograd (no standalone C++/Python `_jvp`/`_vjp`) |

The dynamics derivatives include [mimic joints](../concepts/mimic.md),
[armature, damping and friction](../guides/joint-dynamics.md), external forces, and
[per-robot parameters](../guides/parameters.md) on the batched backends.

**Not differentiated:** second-order derivatives; `crba` and `inverse_mass_matrix` themselves (use the
products); `delassus`.

## Python

The scalar module (`articulus`) and `articulus.batch` expose every function of the table under the same
names. `articulus.cuda` exposes host-array NumPy wrappers for every differentiated JVP and VJP in the
table (as well as core dynamics, primal kinematics/Jacobians/COM, and contact products), plus
tensor-native `*_cuda` functions for all primals, dense derivatives, JVPs and VJPs on CUDA tensors. See
[Python bindings](../guides/python.md), [PyTorch](../guides/pytorch.md), and the
[C++ API reference](../reference/index.md).
