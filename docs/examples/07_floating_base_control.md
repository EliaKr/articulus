# 07 — floating_base_control

Whole-body inverse dynamics on a free-flyer whose six base coordinates are treated as actuated: one
RNEA call over all `nv` coordinates gives both the leg torques and the base wrench together.
Snippets below are C++; the Python port is a line-for-line translation.

## Walkthrough

A smooth (twice-differentiable) ramp from 0 to 1 over the first second — zero first and second
derivative at both ends, so the reference doesn't start with an acceleration jump:

```cpp
const double u = std::clamp(t, 0.0, 1.0);
const double ramp = u * u * u * (10 - 15 * u + 6 * u * u);
```

Unlike example 05's closed-form sinusoid, here the reference velocity and acceleration are obtained
by central differences of `difference` — the general-purpose way to differentiate *any* reference on
the manifold, including one with a quaternion in it:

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

One error, one RNEA call, over every coordinate including the six base ones:

```cpp
difference(model, q.data(), qr.data(), e.data());   // [rotation error; position error; leg errors]
for (int i = 0; i < nv; ++i) {
    a_cmd[i] = ar[i] + kp * e[i] + kd * (vr[i] - v[i]);
}
rnea(model, controller, q.data(), v.data(), a_cmd.data(), tau.data());
// tau[0..5] is the wrench the base actuator must deliver; tau[6..] are the leg joint torques.
```

There is no separate base controller — the same RNEA call that produces the leg torques produces the
base wrench, because RNEA does not distinguish a "real" actuator from a virtual one. An unknown push
is added directly to the plant's external forces, invisible to the controller:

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
