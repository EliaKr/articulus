# 6. Gravity compensation

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/06_gravity_compensation.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/06_gravity_compensation.py){ .md-button }

## The big picture

$\boldsymbol{g}(\boldsymbol{q}) = \mathrm{RNEA}(\boldsymbol{q}, 0, 0)$ is exactly the joint torque that holds a fixed-base arm still against
gravity at configuration `q` — RNEA's inertia and velocity-dependent terms both vanish at zero
velocity and acceleration, leaving only the gravity contribution. The example builds three
increasingly complete controllers on top of that single fact, in order: compensate gravity alone and
show the arm doesn't drift (hold); add pure damping and show it coasts to a stop after a push (push);
add a PD term on top and show it now tracks a target (regulate). All three phases call the exact same
`step_dynamics` from example 02 — only the formula for `tau` changes between them.

## Walkthrough

Gravity compensation is one RNEA call at zero velocity and acceleration, wrapped in a lambda since
it's recomputed every step as `q` changes:

```cpp
Workspace<double> workspace(model), plant(model);
Vec g(nv);
const auto gravity_torque
    = [&] { rnea(model, workspace, q.data(), zero.data(), zero.data(), g.data()); };
```

> **`rnea(model, workspace, q, v, a, tau)`** with `v = a = 0` — every Coriolis and inertia term in
> the full RNEA expression is multiplied by `v` or `a` and therefore drops out, leaving `tau` equal to
> exactly the gravity torque `g(q)`. This is the whole example's premise, not an approximation of it.

**Hold**: `tau = g(q)` alone, every step — no feedback, no stiffness term of any kind. If `g(q)`
really is the exact gravity-canceling torque, the arm should not drift even though nothing is holding
it to a pose — this is the strongest and simplest test of the premise above:

```cpp
if (t < hold_end) {
    tau = g;
}
```

**Push**: a velocity kick on the first three joints, then pure joint viscous damping *on top of*
gravity compensation. Substituting $\boldsymbol{\tau} = \boldsymbol{g}(\boldsymbol{q}) - \boldsymbol{c}\boldsymbol{v}$ into $\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}) = \boldsymbol{\tau}$ and using
$\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}) = \boldsymbol{C}(\boldsymbol{q},\boldsymbol{v})\boldsymbol{v} + \boldsymbol{g}(\boldsymbol{q})$ cancels $\boldsymbol{g}(\boldsymbol{q})$ from both sides, leaving $\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{C}(\boldsymbol{q},\boldsymbol{v})\boldsymbol{v} = -\boldsymbol{c}\boldsymbol{v}$ — the
same damped, gravity-free dynamics as example 02's pendulum, just now embedded in a full arm with no
particular pose driving it. So it should simply coast to a stop wherever the damping leaves it:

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
target. `difference` gives the tangent-space error (never a plain subtraction, since some joints'
`q` is not a vector space):

```cpp
Vec e(nv);
difference(model, q.data(), q_target.data(), e.data());
for (int i = 0; i < nv; ++i) {
    tau[i] = g[i] + kp * e[i] - kd * v[i];
}
```

> **`difference(model, q1, q2, out)`** — the tangent vector such that `integrate(q1, out, 1.0)`
> reconstructs `q2`; here it plays the role of `q_target - q` in an ordinary PD law, generalized to
> work on any manifold joint. All three phases feed their resulting `tau` into the same unchanged
> `step_dynamics` call from example 02's walkthrough.

Substituting this `tau` the same way as above leaves $\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{C}(\boldsymbol{q},\boldsymbol{v})\boldsymbol{v} = k_p\boldsymbol{e} - k_d\boldsymbol{v}$ — unlike
example 05's inverse-dynamics law, $\boldsymbol{M}(\boldsymbol{q})$ is never cancelled here (only gravity is), so the closed
loop is *not* the clean decoupled $\ddot{\boldsymbol{e}} + k_d\dot{\boldsymbol{e}} + k_p\boldsymbol{e} = 0$ example 05 achieves; it only
behaves approximately like one, close to the target and at low speed where $\boldsymbol{C}(\boldsymbol{q},\boldsymbol{v})\boldsymbol{v}$ stays small.
That gap between the two control architectures is exactly what example 05 exists to make explicit.

## Options

`--robot panda`, `--kp` (regulation gain; `kd` is set to a damping ratio of ~0.5 on the heavy joints,
`0.12 * kp`), `--damping` (push-phase joint damping), `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_06_gravity_compensation --damping 0.5 --viewer
```

A much smaller push-phase damping makes the "coast to a stop" phase visibly swing for longer before
the regulate phase takes over.
