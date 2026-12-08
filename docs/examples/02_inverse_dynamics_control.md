# 02. Inverse-dynamics control

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/02_inverse_dynamics_control.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/02_inverse_dynamics_control.py){ .md-button }

## The big picture

The point of this example is a direct comparison: two controllers chase the same reference on the
same plant (which carries a payload neither one is told about), one using RNEA inside the control
loop (computed-torque / inverse-dynamics control) and one a plain model-free joint PD law. Everything
else — the reference, the gains' critical-damping relationship, the effort saturation, the plant
simulation — is shared, so the only variable between the two runs is whether the dynamics model is
used at all.

## Walkthrough

A twice-differentiable reference, in closed form so `a_ref` is exact rather than finite-differenced
— inverse dynamics needs a real acceleration target, not an approximation of one, since RNEA will
otherwise faithfully produce the torque for the *wrong* acceleration:

```cpp
const auto q_ref = [&](double t, int i) { return q0[i] + amplitude(i) * std::sin(omega * t + 0.5 * i); };
const auto v_ref = [&](double t, int i) { return amplitude(i) * omega * std::cos(omega * t + 0.5 * i); };
const auto a_ref = [&](double t, int i) {
    return -amplitude(i) * omega * omega * std::sin(omega * t + 0.5 * i);
};
```

The plant obeys $\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}) = \boldsymbol{\tau}$ (acceleration here is $\dot{\boldsymbol{v}}$, the derivative of the
generalized velocity `v`, which is what `a_ref`/`a_cmd` are in the code below — not literally
$\ddot{\boldsymbol{q}}$, since `q` alone doesn't admit a well-defined second time derivative on every joint type).
If `rnea`'s model of $\boldsymbol{M}$ and $\boldsymbol{h}$ is exact and the commanded torque is exactly
$\boldsymbol{\tau} = \mathrm{RNEA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a}_{\mathrm{cmd}}) = \boldsymbol{M}(\boldsymbol{q})\boldsymbol{a}_{\mathrm{cmd}} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$, substituting back into
the plant equation and cancelling $\boldsymbol{M}(\boldsymbol{q})$ (invertible) gives $\dot{\boldsymbol{v}} = \boldsymbol{a}_{\mathrm{cmd}}$ *exactly*,
regardless of pose — the nonlinear, coupled dynamics disappear completely from the closed loop.
Choosing $\boldsymbol{a}_{\mathrm{cmd}} = \boldsymbol{a}_{\mathrm{ref}} + k_p \boldsymbol{e} + k_d \dot{\boldsymbol{e}}$ (code: `a_cmd = a_ref + kp*e +
kd*ed`) then turns $\dot{\boldsymbol{v}} = \boldsymbol{a}_{\mathrm{cmd}}$ into a linear, decoupled error equation
$\ddot{\boldsymbol{e}} + k_d\dot{\boldsymbol{e}} + k_p \boldsymbol{e} = 0$ per joint — critically damped (no overshoot, fastest non-oscillating
return to zero error) exactly when $k_d = 2\sqrt{k_p}$, which is why the code below derives `kd` from
`kp` that way rather than taking it as an independent parameter. So the law has two steps: an
ordinary PD computes the desired acceleration $\boldsymbol{a}_{\mathrm{cmd}}$, then RNEA turns "this is the
acceleration I want" into "this is the torque that produces it, given the actual current dynamics":

```cpp
for (int i = 0; i < nv; ++i) {
    a_cmd[i] = a_ref(t, i) + kp * e[i] + kd * ed[i];
}
rnea(model, controller_workspace, run.q.data(), run.v.data(), a_cmd.data(), run.tau.data());
```

> **`rnea(model, workspace, q, v, a, tau)`** — inverse dynamics: the torque `tau` needed to realize
> acceleration `a` at state `(q, v)`. Used here as a feedback *element* rather than a one-shot
> calculation — called fresh every control step with the plant's current `(q, v)` and a
> feedback-adjusted `a_cmd`, which is what turns a kinematic acceleration target into a dynamically
> consistent torque command.

The comparison controller skips RNEA entirely — same gains, same reference, but with `tau` set
directly from the position/velocity error, with no model of the arm's dynamics at all:

```cpp
for (int i = 0; i < nv; ++i) {
    run.tau[i] = kp * e[i] + kd * ed[i];
}
```

Both controllers' torques are clamped to the robot's own effort limits — a sanity bound on the task,
not part of either control law:

```cpp
for (int i = 0; i < nv; ++i) {
    const double limit = model.effort_limits()[i];
    run.tau[i] = std::clamp(run.tau[i], -limit, limit);
}
```

> **`model.effort_limits()`** — the per-coordinate maximum generalized force from the URDF, one entry
> per `nv` index; used here only as a saturation bound, since neither controller reads it as part of
> its control law.

The payload's weight is expressed in the carrier body's *own* frame (what `external_forces` expects)
and handed to the plant as an external wrench; the controller's `rnea` call above never receives this
array, which is precisely what makes the payload "unmodelled":

```cpp
forward_kinematics(model, poses_workspace, run.q.data(), poses.data());
std::fill(load.begin(), load.end(), SpatialForce<double>());
load[carrier].force = poses[carrier].rotation.inverse().act(model.gravity() * payload);
step_dynamics(model, plant_workspace, run.q, run.v, run.tau, dt, load.data());
```

> **`forward_kinematics(model, workspace, q, body_poses)`** — body poses only (no frames), the
> minimal call needed here just to get the carrier body's orientation for the world-to-body rotation
> above. **`step_dynamics(..., external)`** (example helper) forwards its trailing `external` array
> straight into `aba`, so the plant's dynamics sees the payload while the controller's own `rnea`
> call, several lines above and with no such array, does not.

## Options

`--robot panda`, `--seconds`, `--payload` (kg, unknown to the controller), `--kp` (`kd` is set to
critical damping, `2√kp`), `--dt`, `--viewer`.

## Try it

=== "C++"

    ```sh
    ./articulus_example_02_inverse_dynamics_control --payload 5.0
    ```

=== "Python"

    ```sh
    python examples/python/02_inverse_dynamics_control.py --payload 5.0
    ```

A heavier unmodelled payload degrades the inverse-dynamics controller too (RNEA is only as good as
its model) — a concrete way to see where this architecture's assumptions start to break down.
