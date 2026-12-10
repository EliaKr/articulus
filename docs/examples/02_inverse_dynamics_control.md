# 02. Inverse-dynamics control

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/02_inverse_dynamics_control.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/02_inverse_dynamics_control.py){ .md-button }

**Robot:** Franka Emika Panda (`panda`, fixed base, $n_q = 8$, $n_v = 8$, unmodelled 1 kg payload on `panda_link7`)

Track sinusoidal joint trajectories on a fixed-base Panda arm carrying an unmodelled 1 kg payload on `panda_link7`, comparing **computed-torque (inverse-dynamics) control** via `rnea` against a model-free **plain joint PD** controller under actuator effort saturation.

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/02_id_control.mp4" type="video/mp4">
</video>

![Computed-torque RNEA vs plain joint PD tracking error](../assets/examples/02_id_vs_pd-light.svg#only-light)
![Computed-torque RNEA vs plain joint PD tracking error](../assets/examples/02_id_vs_pd-dark.svg#only-dark)

## Mathematical formulation

The rigid-body equations of motion with an external payload wrench $\boldsymbol{f}_{\text{ext}}$ acting on body $c$ (`panda_link7`) are:

$$
\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{C}(\boldsymbol{q}, \boldsymbol{v})\boldsymbol{v} + \boldsymbol{g}(\boldsymbol{q}) = \boldsymbol{\tau} + \boldsymbol{J}_c(\boldsymbol{q})^{\mathsf T}\boldsymbol{f}_{\text{ext}}.
$$

A **computed-torque controller** forms a desired joint acceleration $\boldsymbol{a}_{\text{cmd}}$ from the reference $(\boldsymbol{q}_{\text{ref}}, \boldsymbol{v}_{\text{ref}}, \boldsymbol{a}_{\text{ref}})$ and calls RNEA on the *nominal* model (without knowledge of the payload):

$$
\boldsymbol{a}_{\text{cmd}} = \boldsymbol{a}_{\text{ref}} + K_p(\boldsymbol{q}_{\text{ref}} - \boldsymbol{q}) + K_d(\boldsymbol{v}_{\text{ref}} - \boldsymbol{v}), \qquad
\boldsymbol{\tau} = \operatorname{RNEA}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a}_{\text{cmd}}) = \boldsymbol{M}(\boldsymbol{q})\boldsymbol{a}_{\text{cmd}} + \boldsymbol{C}(\boldsymbol{q}, \boldsymbol{v})\boldsymbol{v} + \boldsymbol{g}(\boldsymbol{q}).
$$

Choosing $K_d = 2\sqrt{K_p}$ gives critical damping. Substituting $\boldsymbol{\tau}$ into the plant dynamics cancels $\boldsymbol{C}\boldsymbol{v} + \boldsymbol{g}$ and decouples the inertia matrix $\boldsymbol{M}(\boldsymbol{q})$, leaving the closed-loop error dynamics:

$$
\ddot{\boldsymbol{e}} + K_d\dot{\boldsymbol{e}} + K_p\boldsymbol{e} = -\boldsymbol{M}(\boldsymbol{q})^{-1}\boldsymbol{J}_c(\boldsymbol{q})^{\mathsf T}\boldsymbol{f}_{\text{ext}},
$$

so each joint behaves like a critically damped second-order oscillator disturbed only by the unmodelled 1 kg payload, whereas plain PD ($\boldsymbol{\tau} = K_p \boldsymbol{e} + K_d \dot{\boldsymbol{e}}$) must fight gravity, Coriolis forces, and inertia coupling through its proportional error alone.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `rnea(model, ws, q, v, a, tau_out)` | Recursive Newton–Euler Algorithm in $O(n)$ time; maps $(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a}_{\text{cmd}})$ to joint torques $\boldsymbol{\tau}$. |
| `model.effort_limits()` | Per-DoF actuator torque limits parsed from URDF `<limit effort="..."/>`, used to clamp commanded torques. |
| `forward_kinematics(model, ws, q, poses_out)` | Computes every body's world pose ${}^W\boldsymbol{T}_B = ({}^W\boldsymbol{R}_B, {}^W\boldsymbol{p}_B)$. |
| `SpatialForce<T>` | 6-D spatial wrench `{ moment, force }` expressed in the **body's local frame**. A world gravity force $m\boldsymbol{g}_W$ is rotated into the carrier frame via ${}^W\boldsymbol{R}_c^{\mathsf T}(m\boldsymbol{g}_W)$. |
| `aba(model, ws, q, v, tau, a_out, f_ext)` | Articulated Body Algorithm (called inside `step_dynamics`); computes forward accelerations $\dot{\boldsymbol{v}}$ including the body-frame external wrench array `f_ext`. |
| Separate `Workspace<T>` instances | `controller_workspace`, `plant_workspace`, and `poses_workspace` keep the controller and simulator completely decoupled with zero heap allocation per step. |

### Control & simulation step

=== "Python"

    ```python
    --8<-- "examples/python/02_inverse_dynamics_control.py:control_step"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/02_inverse_dynamics_control.cpp:control_step"
    ```

Note the frame convention on `f_ext` / `load`: Articulus expects external wrenches in **each body's own local frame** (`[moment (3), force (3)]`). In C++, `poses[carrier].rotation.inverse().act(model.gravity() * payload)` rotates the world force into `panda_link7`; in Python, `pose[:3, :3].T @ (model.gravity * args.payload)` does the same.

## Checks

- Inverse-dynamics RMS tracking error after the 1 s transient stays below $2 \times 10^{-2}\,\text{rad}$ despite the unmodelled 1 kg payload.
- Plain PD RMS error is at least $5\times$ worse than computed-torque control.
- Commanded torques stay strictly within `model.effort_limits()` after the initial transient.

## Options

- `--seconds T` — simulation duration (default `6.0`)
- `--payload M` — unmodelled payload mass in kg on `panda_link7` (default `1.0`)
- `--kp K` — position gain; $K_d = 2\sqrt{K_p}$ is set automatically (default `400.0`)
- `--dt DT` — integration step in seconds (default `0.001`)
- `--viewer` — watch the controlled arm live in the browser

## Try it

=== "Python"

    ```sh
    python examples/python/02_inverse_dynamics_control.py
    python examples/python/02_inverse_dynamics_control.py --payload 2.0 --viewer
    ```

=== "C++"

    ```sh
    ./build/articulus_example_02_inverse_dynamics_control
    ./build/articulus_example_02_inverse_dynamics_control --payload 2.0 --viewer
    ```
