# Per-robot parameters

Different physical parameters for every robot of a batch, for domain randomization, system identification
or robust control, without a model per robot. [Tutorial 13](../tutorials/13-parameters.md) is a gentler
start.

| Parameter | Per robot | Upload |
|---|---|---|
| inertias (mass, center of mass, rotational inertia) | one per body | `upload_inertias` |
| body placements (`child_to_parent_at_zero`) | one `SE3` or 3D offset per body | `upload_placements`, `upload_translations` |
| gravity | a 3-vector | `upload_gravity` |
| armature | `nv` values | `upload_armature` |
| damping | `nv` values | `upload_damping` |
| friction and its velocity scale | `nv` values each | `upload_friction` |

- **Not per robot:** joint axes and the tree topology.
- **Everything uses them:** every kinematics, Jacobian, dynamics, derivative, regressor, and center-of-mass
  algorithm of the batch. `total_mass(model)` still reports the model's own value.

## The same values for every robot

=== "Python"

    ```python
    moon = model.with_gravity(np.array([0.0, 0.0, -1.62]))
    heavier = model.with_inertia(body, payload)          # or with_inertias(all of them)
    longer = model.with_placement(body, new_pose_4x4)    # or with_placements(all of them)
    ```

=== "C++"

    ```cpp
    const articulus::Model<double> moon = model.with_gravity({ 0.0, 0.0, -1.62 });
    const articulus::Model<double> heavier = model.with_inertia(body, payload_inertia);
    const articulus::Model<double> longer = model.with_placement(body, new_se3);
    ```

- **A new model,** with everything derived from the inertias recomputed. Build a new `Workspace` or
  `DeviceModel` for it.
- **Why not change the model in place?** A model is shared across workspaces and threads, and the SIMD
  workspace and `DeviceModel` keep their own copies, so a model changed afterwards would silently disagree
  with them.

## Values per robot

=== "Python"

    ```python
    ws.upload_inertias(mass, com, inertia_com)        # (robots, nb), (robots, nb, 3), (robots, nb, 3, 3)
    ws.upload_placements(poses7)                      # (robots, nb, 7) [w, x, y, z, px, py, pz]
    ws.upload_translations(offsets)                   # (robots, nb, 3) translation-only link offsets
    ws.upload_gravity(gravity)                        # (robots, 3)
    ws.upload_armature(armature)                      # (robots, nv)

    ws.upload_gravity(gravity[done], robots=done)     # a reset of some robots; the others keep theirs
    ws.clear_parameter_overrides()                    # back to the model's values
    ```

=== "C++"

    ```cpp
    batch.upload_inertias(inertias);                  // inertias[robot * num_bodies + body]
    batch.upload_placements(placements);              // SE3<T>[robot * num_bodies + body]
    batch.upload_translations(translations);          // Vec3<T>[robot * num_bodies + body]
    batch.upload_gravity(gravity);                    // one Vec3 per robot
    batch.upload_armature(armature);                  // armature[robot * nv + coordinate]

    batch.upload_inertias(robots, some_inertias);     // some_inertias[i * num_bodies + body] for robots[i]
    batch.clear_parameter_overrides();                // back to the model's values; frees the memory
    ```

- **Where:** `BatchWorkspace` and `cu.Batch` (Python); `simd::Batch`, `simd::Workspace` and `cuda::Batch`
  (C++).
- **Layout:** robot-major, one robot's bodies (or coordinates) contiguous. `inertia_com` is about the center
  of mass.
- **Checks:** masses not negative, inertias symmetric (only the upper triangle is kept), everything finite,
  `robots` in the batch and not repeated.
- **Cost:** the derived values are computed on the host, so uploads belong in resets, not in every step.
  The first upload allocates (`ws.parameter_override_bytes` reports how much); a batch without uploads
  allocates nothing. [The benchmarks](../benchmarks/parameters.md) have the costs.
- **CUDA:** a partial upload sends its changed values in one transfer, and returns once they are in place
  on every stream.

## From device memory

=== "Python"

    ```python
    cuda_batch.upload_inertias_cuda(mass, com, inertia_com)   # (count, nb), (count, nb * 3), (count, nb * 9)
    cuda_batch.upload_placements_cuda(poses7)                 # (count, nb * 7) [w, x, y, z, px, py, pz]
    cuda_batch.upload_translations_cuda(offsets)              # (count, nb * 3) translation-only offsets
    cuda_batch.upload_gravity_cuda(gravity, robots=robots)    # robots: a CUDA int32 tensor; all when omitted
    cuda_batch.upload_armature_cuda(armature)                 # also _damping_cuda, _friction_cuda: (count, nv)
    ```

=== "C++"

    ```cpp
    // robots = nullptr: every robot (count = batch size); all device pointers
    batch.upload_inertias_device(mass, com, inertia_com, robots, count, stream);
    batch.upload_placements_device(poses7, robots, count, stream);
    batch.upload_translations_device(translations, robots, count, stream);
    batch.upload_gravity_device(gravity, robots, count, stream);   // gravity[i * 3 + axis]
    batch.upload_armature_device(armature, robots, count, stream); // armature[i * nv + coordinate]
    batch.upload_friction_device(friction, velocity_scale, robots, count, stream);
    ```

- **A device-to-device copy:** the values are copied from your arrays into the batch's per-robot arrays,
  by one small kernel. Gravity, armature, damping and friction are copied row by row; the inertias are
  converted from 13 numbers per body (mass, center, 3x3 inertia) to the 10 the kernels read.
- **After the first upload, no host transfer and no synchronization:** the kernel is ordered on `stream`,
  and can be captured in a CUDA graph.
- **No checks:** the values are not validated, and a robot outside the batch is skipped.
- **The first upload** of any per-robot parameter allocates the batch's arrays and fills them once with the
  model's values, from the host (so perform one upload before capturing a CUDA graph).
- **Not zero-copy:** unlike the state, parameters cannot be bound to your arrays yet. Every change goes
  through an upload.

## Parameter differentiation (JVP & VJP)

All six core dynamics operators (`rnea`, `aba`, `constrained_aba`, `impulse_dynamics`, `step`,
`constrained_step`) and `contact_jacobian_transpose_matvec` support analytical differentiation with
respect to model parameters across scalar CPU, packed SIMD, CUDA, Python, and PyTorch, with zero
overhead when omitted:

- **Physical inertias:** `mass` (`nb`), `com` (`nb, 3`), `inertia_com` (`nb, 6`, upper triangle
  `[xx, xy, xz, yy, yz, zz]` about the CoM).
- **Standard barycentric inertias:** `inertial_params` (`nb, 10`, ordered
  `[m, hx, hy, hz, I_o_xx, I_o_xy, I_o_yy, I_o_xz, I_o_yz, I_o_zz]`, matching Pinocchio and linear in
  the $4\times 4$ pseudo-inertia $\mathbf{J}_i \in \mathcal{S}_{++}^4$). Mutually exclusive with physical
  inertia keys in the same call.
- **Body placements (`child_to_parent_at_zero`):** `placements` (`nb, 6`, right-trivialized $\mathrm{SE}(3)$
  twist $\delta\boldsymbol{\eta}_i$ with $\mathbf{T}_i^0(\varepsilon) = \mathbf{T}_i^0\exp(\varepsilon\widehat{\delta\boldsymbol{\eta}}_i)$)
  or `translations` (`nb, 3`, 3D link-offset perturbation $\delta\mathbf{p}_i^0$).
- **Global & joint dynamics:** `gravity` (`3`), `armature` (`nv`), `damping` (`nv`), `friction` (`nv`).

=== "Python"

    ```python
    # Forward-mode JVP (also supports tangent_group=k)
    a, da = arti.batch.aba_jvp(
        ws, q, v, tau, dq, dv, dtau,
        param_tangents={"mass": dm, "placements": d_eta, "gravity": dg, "armature": d_arm},
    )

    # Reverse-mode VJP: appends a dict of requested parameter cotangents
    a, tau_bar, q_bar, v_bar, param_bars = arti.batch.aba_vjp(
        ws, q, v, tau, a_bar,
        param_grads=["inertial_params", "translations", "gravity", "damping"],
    )
    ```

=== "C++"

    ```cpp
    articulus::ParameterTangents<double> pt { };
    pt.mass = dm.data();
    pt.placements = deta.data();
    pt.gravity = dg.data();
    articulus::aba_jvp(model, ws, jvp_ws, q, v, tau, dq, dv, dtau, pt, a, da);

    articulus::ParameterCotangents<double> pc { };
    pc.inertial_params = pi_bar.data();
    pc.translations = p_bar.data();
    articulus::aba_vjp(model, ws, vjp_ws, q, v, tau, a_bar, a, tau_bar, q_bar, v_bar, pc);
    ```

## Dense RNEA parameter regressors and Jacobians

When solving linear-in-parameters system identification ($\boldsymbol{\tau} = \mathbf{Y}(\mathbf{q},\mathbf{v},\mathbf{a})\boldsymbol{\pi}$)
or Gauss–Newton optimization over all model parameters, the dense regressor computes $\mathbf{Y}$ in
$O(N_b\bar d)$ (matching Pinocchio's `computeJointTorqueRegressor`, with mimic folding
$\mathbf{G}^T\tilde{\mathbf{Y}}$) and optionally emits placement, gravity, and joint-dynamics Jacobians
in the same pass:

=== "Python"

    ```python
    # Standard inertial torque regressor Y: (batch, nv, 10 * nb)
    Y = arti.batch.joint_torque_regressor(ws, q, v, a)

    # All parameter Jacobians in one pass (returns a dict)
    reg = arti.batch.joint_torque_regressor(
        ws, q, v, a, placements=True, gravity=True, joint_dynamics=True
    )
    # reg["inertial_params"]: (B, nv, 10*nb), reg["placements"]: (B, nv, 6*nb),
    # reg["gravity"]: (B, nv, 3), reg["armature"|"damping"|"friction"]: (B, nv)

    # Standalone lightweight O(Nb) gravity Jacobian & O(nv) joint-dynamics diagonals
    Jg = arti.batch.rnea_gravity_jacobian(ws, q)
    d_arm, d_damp, d_fric = arti.batch.rnea_joint_dynamics_jacobian(ws, v, a)
    ```

=== "C++"

    ```cpp
    articulus::joint_torque_regressor(model, ws, q, v, a, Y.data());
    articulus::rnea_gravity_jacobian(model, ws, q, Jg.data());
    articulus::rnea_joint_dynamics_jacobian(model, v, a, d_arm.data(), d_damp.data(), d_fric.data());
    ```

Zero-copy CUDA tensor overloads (`joint_torque_regressor_cuda`, `rnea_gravity_jacobian_cuda`,
`rnea_joint_dynamics_jacobian_cuda`) are available on `articulus.cuda`, batched PyTorch wrappers on
`articulus.torch`, and XLA FFI wrappers on `articulus.jax`.

### Physically-consistent Log-Cholesky parameterization

When optimizing full 10-DoF link inertias $\boldsymbol{\pi}_b \in \mathbb{R}^{10}$, unconstrained
updates can violate positive mass, SPD rotational inertia, or the triangle inequalities. Articulus
natively exposes the smooth Log-Cholesky pseudo-inertia diffeomorphism
$\mathcal{S}_{++}^4 \leftrightarrow \mathbb{R}^{10}$ across C++, Python, PyTorch, and JAX:

=== "Python"

    ```python
    pi_nom = arti.inertial_params_from_inertia(model.inertia(body))
    theta = arti.inertial_params_to_log_cholesky(pi_nom)            # unconstrained R^10
    pi = arti.log_cholesky_to_inertial_params(theta)                # strictly SPD J(pi) > 0
    pi, d_pi = arti.log_cholesky_to_inertial_params_jvp(theta, d_theta)
    theta_bar = arti.log_cholesky_to_inertial_params_vjp(theta, pi_bar)
    ```

=== "C++"

    ```cpp
    double theta[10], pi[10], d_pi[10], theta_bar[10];
    bool ok = articulus::spatial_to_log_cholesky(model.inertia()[body], theta);
    articulus::log_cholesky_to_inertial_params(theta, pi);
    articulus::log_cholesky_to_inertial_params_jvp(theta, d_theta, pi, d_pi);
    articulus::log_cholesky_to_inertial_params_vjp(theta, pi_bar, theta_bar);
    ```

=== "PyTorch"

    ```python
    theta = at.inertial_params_to_log_cholesky(pi_nom).detach().requires_grad_(True)
    pi = at.log_cholesky_to_inertial_params(theta)   # CPU/CUDA, backward, forward_ad, torch.compile
    tau = at.rnea(model, q, v, a, inertial_params=pi)
    ```

=== "JAX"

    ```python
    theta = aj.inertial_params_to_log_cholesky(pi_nom)
    pi = aj.log_cholesky_to_inertial_params(theta)   # CPU SIMD/CUDA, jit, vmap, jvp, grad
    tau = aj.rnea(model, q, v, a, inertial_params=pi)
    ```

See [Physically consistent inertias (Log-Cholesky)](../concepts/log-cholesky.md) for the mathematical
background and [Example 08 — System identification](../examples/08_system_identification.md) for a
side-by-side comparison of linear regressor SysID and Log-Cholesky SPD SysID.

## In PyTorch

```python
ws = at.make_workspace(model, batch_size, device="cuda")
at.upload_gravity(ws, gravity)                   # CUDA tensors stay on the GPU
at.upload_placements(ws, link_offsets)           # (batch, nb, 3) offsets or (batch, nb, 7) / SE3 poses
a = at.aba(model, q, v, tau, workspace=ws)       # constant per-robot parameters

# Or pass differentiable parameter tensors directly:
a = at.aba(model, q, v, tau, inertial_params=pi, placements=link_offsets, gravity=gravity)
a.square().sum().backward()                      # pi.grad, link_offsets.grad, gravity.grad
```

See [PyTorch](pytorch.md#different-parameters-per-robot) and
[PyTorch — Differentiable model parameters](pytorch.md#differentiable-model-parameters-and-dense-regressors).

## In JAX

`articulus.jax` takes per-robot parameters as pure functional keyword arguments (`mass`, `com`,
`inertia_com`, `inertial_params`, `placements`, `gravity`, `armature`, `damping`, `friction`) that compose
directly with `jax.vmap` (domain randomization) and `jax.grad` / `jax.jacfwd` (system identification):

```python
a = aj.aba(model, q, v, tau, inertial_params=pi, placements=link_offsets, gravity=gravity)
```

See [JAX — Functional parameter overrides, domain randomization, and system ID](jax.md#functional-parameter-overrides-domain-randomization-and-system-id).
