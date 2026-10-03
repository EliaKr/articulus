# 06 — gravity_compensation

$g(q) = \mathrm{RNEA}(q, 0, 0)$ is exactly the joint torque that holds a fixed-base arm still against
gravity at configuration `q`. Three phases, same `g(q)` call reused in all of them. Snippets below
are C++; the Python port is a line-for-line translation.

## Walkthrough

Gravity compensation is one RNEA call at zero velocity and acceleration — every Coriolis and inertia
term cancels, leaving only gravity:

```cpp
Workspace<double> workspace(model), plant(model);
Vec g(nv);
const auto gravity_torque
    = [&] { rnea(model, workspace, q.data(), zero.data(), zero.data(), g.data()); };
```

**Hold**: `tau = g(q)` alone, every step — no feedback, no stiffness term. If `g(q)` really is the
gravity-canceling torque, the arm should not drift even without anything holding it to a pose:

```cpp
if (t < hold_end) {
    tau = g;
}
```

**Push**: a velocity kick on the first three joints, then pure joint viscous damping *on top of*
gravity compensation — nothing drives the arm toward a particular pose, so it should simply coast to
a stop wherever the damping leaves it:

```cpp
if (!pushed) {
    v[0] = 0.6;
    v[1] = -0.4;
    v[2] = 0.5;
    pushed = true;
}
for (int i = 0; i < nv; ++i) {
    tau[i] = g[i] - damping * v[i];
}
```

**Regulate**: an ordinary PD law added on top of the gravity term, now actually biased toward a
target — `difference` gives the tangent-space error, the same manifold-correct pattern used
throughout the examples:

```cpp
Vec e(nv);
difference(model, q.data(), q_target.data(), e.data());
for (int i = 0; i < nv; ++i) {
    tau[i] = g[i] + kp * e[i] - kd * v[i];
}
```

All three phases feed `tau` into the same unchanged `step_dynamics` call; only how `tau` is computed
differs.

## Options

`--robot panda`, `--kp` (regulation gain; `kd` is set to a damping ratio of ~0.5 on the heavy joints,
`0.12 * kp`), `--damping` (push-phase joint damping), `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_06_gravity_compensation --damping 0.5 --viewer
```

A much smaller push-phase damping makes the "coast to a stop" phase visibly swing for longer before
the regulate phase takes over.
