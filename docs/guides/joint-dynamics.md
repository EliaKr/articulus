# Armature, damping and friction

Joint effects per velocity coordinate, off by default. With them, inverse dynamics is

$$
\boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q})\,\boldsymbol{a} + \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) + \boldsymbol{K}_a\,\boldsymbol{a} + \boldsymbol{K}_d\,\boldsymbol{v} + \boldsymbol{K}_f\,\frac{\boldsymbol{v}}{\sqrt{\boldsymbol{v}^2 + s^2}}
$$

The diagonal matrices $\boldsymbol{K}_a$, $\boldsymbol{K}_d$, and $\boldsymbol{K}_f$ collect
the per-coordinate parameters. The fraction and square root apply entry by entry.

| Effect | Term | Parameter |
|---|---|---|
| armature (rotor inertia) | $\boldsymbol{K}_a\,\boldsymbol{a}$, added to the mass matrix's diagonal | `armature`, `nv` values |
| viscous damping | $\boldsymbol{K}_d\,\boldsymbol{v}$ | `damping`, `nv` values |
| Coulomb friction, smoothed | $\boldsymbol{K}_f\,\boldsymbol{v} / \sqrt{\boldsymbol{v}^2 + s^2}$ | `friction`, `nv` values, and a velocity scale $s$ |

- **Everything follows:** every dynamics algorithm, derivative, JVP and VJP, on every backend.
- **Forward dynamics** treats damping and friction as torques that oppose the motion.
- **Smoothed friction.** A true sign function has no useful gradient. A smaller scale $s$ is closer to
  Coulomb friction but stiffer: coordinate $k$ has its largest slope $(\boldsymbol{K}_f)_{kk}/s$ at zero speed, which can make gradients large and explicit
  integration unstable.
- **Mimic joints:** the values belong to the independent coordinates in `q` and `v`.

## On the model: every robot

=== "Python"

    ```python
    geared = (model.with_armature(armature)     # nv values each
                   .with_damping(damping)
                   .with_friction(friction, 0.1))   # one scale, or nv
    from_urdf = model.with_joint_info_dynamics(0.1) # the URDF's <dynamics> tags
    ```

=== "C++"

    ```cpp
    const articulus::Model<double> geared = model.with_armature(armature) // nv values each
                                                .with_damping(damping)
                                                .with_friction(friction, 0.1); // one scale, or nv
    const auto from_urdf = model.with_joint_info_dynamics(0.1); // the URDF's <dynamics> tags
    ```

- **No per-robot memory:** values on a model are shared by all robots of a batch.
- **URDF `<dynamics>` tags** fill in `joint_info()` but are not applied until `with_joint_info_dynamics`.

## Per robot

=== "Python"

    ```python
    ws.upload_armature(armature)                      # (robots, nv)
    ws.upload_damping(damping)
    ws.upload_friction(friction, velocity_scale)      # (robots, nv) each
    ws.upload_damping(some_damping, robots=[2, 7])    # (2, nv): only these robots
    ws.clear_parameter_overrides()                    # back to the model's values
    ```

=== "C++"

    ```cpp
    batch.upload_armature(armature);                   // armature[robot * nv + coordinate]
    batch.upload_damping(damping);
    batch.upload_friction(friction, velocity_scale);
    batch.upload_damping(robots, some_damping);        // some_damping[i * nv + coordinate] for robots[i]
    batch.clear_parameter_overrides();                 // back to the model's values; frees the memory
    ```

`batch` is a `simd::Batch`, a `simd::Workspace` or a `cuda::Batch`. See
[Per-robot parameters](parameters.md) for the rest.
