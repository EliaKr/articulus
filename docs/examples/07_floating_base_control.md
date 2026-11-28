# 7. Floating-base control

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/07_floating_base_control.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/07_floating_base_control.py){ .md-button }

## The big picture

Example 05 showed inverse-dynamics control on a fixed-base arm, where only the joints are actuated.
This example makes the same law work on a floating base by treating the six base coordinates as if
they, too, had an actuator — a single RNEA call over all `nv` coordinates then produces both the leg
torques and the virtual base wrench together, with no separate base controller anywhere in the file.
The other new piece is the reference trajectory itself: unlike example 05's closed-form sinusoid, a
6D base trajectory's velocity and acceleration are obtained by numerical differentiation on the
manifold, since there's no simple closed form for the derivative of, say, a quaternion path.

## Walkthrough

A smooth (twice-differentiable) ramp from 0 to 1 over the first second — zero first and second
derivative at both ends, so the reference doesn't start with an acceleration jump that a real
actuator couldn't track anyway:

```cpp
const double u = std::clamp(t, 0.0, 1.0);
const double ramp = u * u * u * (10 - 15 * u + 6 * u * u);
```

The reference velocity and acceleration come from central differences of `difference` — the
general-purpose way to numerically differentiate *any* reference on the manifold, including one with
a quaternion in it, where no closed-form derivative is convenient to write down:

```cpp
const auto v_ref = [&](double t) {
    const Vec a = q_ref(t - h), b = q_ref(t + h);
    Vec v(nv);
    difference(model, a.data(), b.data(), v.data());
    for (double& x : v) {
        x /= 2 * h;
    }
    return v;
};
const auto a_ref = [&](double t) {
    const Vec a = v_ref(t - h), b = v_ref(t + h);
    Vec acceleration(nv);
    for (int i = 0; i < nv; ++i) {
        acceleration[i] = (b[i] - a[i]) / (2 * h);
    }
    return acceleration;
};
```

> **`difference(model, q1, q2, out)`** — the tangent vector taking `q1` to `q2`; central-differencing
> it in time (`difference(q(t-h), q(t+h)) / 2h`) is a general recipe for "velocity of a path on this
> manifold" that works for `v_ref` here and, one level up, for `a_ref` from `v_ref` the same way,
> without ever needing a joint-type-specific derivative formula.

The same closed-loop derivation from example 05 applies unchanged here, just with $\boldsymbol{v}$, $\boldsymbol{\tau}$, and
the generalized acceleration $\dot{\boldsymbol{v}}$ now spanning all `nv` coordinates — six base ones plus the
legs. Choosing $\boldsymbol{a}_{\mathrm{cmd}} = \boldsymbol{a}_{\mathrm{ref}} + k_p\boldsymbol{e} + k_d\dot{\boldsymbol{e}}$ and commanding
$\boldsymbol{\tau} = \mathrm{RNEA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a}_{\mathrm{cmd}}) = \boldsymbol{M}(\boldsymbol{q})\boldsymbol{a}_{\mathrm{cmd}} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$ gives
$\dot{\boldsymbol{v}} = \boldsymbol{a}_{\mathrm{cmd}}$ exactly (an ideal model), decoupling *every* coordinate's error dynamics
into $\ddot{\boldsymbol{e}}+k_d\dot{\boldsymbol{e}}+k_p\boldsymbol{e}=0$ — including the six base ones, as if the base had its own six-axis
actuator, which is the fiction this example runs with. One error vector, one RNEA call, over every
coordinate including the six base ones — there is nothing distinguishing the base from a leg joint as
far as this call is concerned:

```cpp
difference(model, q.data(), qr.data(), e.data());   // [rotation error; position error; leg errors]
for (int i = 0; i < nv; ++i) {
    a_cmd[i] = ar[i] + kp * e[i] + kd * (vr[i] - v[i]);
}
rnea(model, controller, q.data(), v.data(), a_cmd.data(), tau.data());
// tau[0..5] is the wrench the base actuator must deliver; tau[6..] are the leg joint torques.
```

> **`rnea(model, workspace, q, v, a_cmd, tau)`** — the same inverse-dynamics call as example 05, now
> over the full `nv` including the base's six tangent coordinates. There's no library-level concept
> of "which coordinates are actuated" — `rnea` just returns the generalized force for *every*
> coordinate; it's purely a modeling choice by this example to treat `tau[0:6]` as a deliverable base
> wrench rather than, say, zero it out as unactuated the way example 03 does.

An unknown push is added directly to the plant's external forces, invisible to the controller —
structurally identical to example 05's payload, just applied to the base instead of a payload-bearing
link:

```cpp
if (t >= 2.0 && t < 3.0) {
    external[base].force = poses[base].rotation.inverse().act({ 0, push, 0 });
}
step_dynamics(model, plant, q, v, tau, dt, external.data());
```

## Options

`--robot go2|a1`, `--seconds`, `--kp` (`kd = 2√kp`), `--push` (N, sideways on the base during
`t ∈ [2, 3)`), `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_07_floating_base_control --push 80 --viewer
```

A big enough push eventually overwhelms this gain set's disturbance rejection — a concrete way to
find where that margin runs out.
