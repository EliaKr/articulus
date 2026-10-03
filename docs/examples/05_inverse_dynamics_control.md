# 05 — inverse_dynamics_control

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

The inverse-dynamics law has two steps: an ordinary PD computes a *desired acceleration*, then RNEA
turns "this is the acceleration I want" into "this is the torque that produces it, given the actual
current dynamics." Because RNEA's model of gravity, Coriolis forces, and inertia coupling between
joints is exact (for the part of the dynamics it knows about), every joint ends up behaving like the
same clean, decoupled second-order system regardless of the arm's pose:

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

```sh
./articulus_example_05_inverse_dynamics_control --payload 5.0
```

A heavier unmodelled payload degrades the inverse-dynamics controller too (RNEA is only as good as
its model) — a concrete way to see where this architecture's assumptions start to break down.
