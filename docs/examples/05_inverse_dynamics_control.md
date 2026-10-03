# 05 — inverse_dynamics_control

Computed-torque control, side by side with plain joint PD, tracking the same reference on a plant
carrying a payload neither controller is told about. Snippets below are C++; the Python port is a
line-for-line translation.

## Walkthrough

A twice-differentiable reference, in closed form so `a_ref` is exact rather than finite-differenced
(inverse dynamics needs a real acceleration target, not an approximation of one):

```cpp
const auto q_ref = [&](double t, int i) { return q0[i] + amplitude(i) * std::sin(omega * t + 0.5 * i); };
const auto v_ref = [&](double t, int i) { return amplitude(i) * omega * std::cos(omega * t + 0.5 * i); };
const auto a_ref = [&](double t, int i) {
    return -amplitude(i) * omega * omega * std::sin(omega * t + 0.5 * i);
};
```

The inverse-dynamics law: PD on acceleration, then RNEA turns "this is the acceleration I want" into
"this is the torque that produces it, given the actual current dynamics" — gravity, Coriolis, and the
inertia coupling between joints all come out of the RNEA call, not from separate hand-tuned terms:

```cpp
for (int i = 0; i < nv; ++i) {
    a_cmd[i] = a_ref(t, i) + kp * e[i] + kd * ed[i];
}
rnea(model, controller_workspace, run.q.data(), run.v.data(), a_cmd.data(), run.tau.data());
```

The comparison controller skips RNEA entirely — same gains, same reference, no model:

```cpp
for (int i = 0; i < nv; ++i) {
    run.tau[i] = kp * e[i] + kd * ed[i];
}
```

Torques are clamped to the robot's own effort limits (both controllers, same limits):

```cpp
for (int i = 0; i < nv; ++i) {
    const double limit = model.effort_limits()[i];
    run.tau[i] = std::clamp(run.tau[i], -limit, limit);
}
```

The payload's weight is expressed in the carrier body's *own* frame and handed to the plant as an
external wrench — the controller's RNEA call above never sees this array, which is the whole point
of calling it "unmodelled":

```cpp
forward_kinematics(model, poses_workspace, run.q.data(), poses.data());
std::fill(load.begin(), load.end(), SpatialForce<double>());
load[carrier].force = poses[carrier].rotation.inverse().act(model.gravity() * payload);
step_dynamics(model, plant_workspace, run.q, run.v, run.tau, dt, load.data());
```

## Options

`--robot panda`, `--seconds`, `--payload` (kg, unknown to the controller), `--kp` (`kd` is set to
critical damping, `2√kp`), `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_05_inverse_dynamics_control --payload 5.0
```

A heavier unmodelled payload degrades the inverse-dynamics controller too (RNEA is only as good as
its model) — a concrete way to see where this architecture's assumptions start to break down.
