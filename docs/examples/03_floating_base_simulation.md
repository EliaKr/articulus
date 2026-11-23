# 3. Floating-base simulation

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/03_floating_base_simulation.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/03_floating_base_simulation.py){ .md-button }

## The big picture

A quadruped's six base degrees of freedom have no motor behind them, so the simulation only works if
*something* external supplies the missing support — this example shows the two unrelated ways to do
that within the same API: a wrench applied directly to a body (`external_forces`, the `--support
gantry` mode) and a contact force turned into generalized joint torques through a Jacobian transpose
(the `--support ground` mode). Both modes share the same leg controller (PD + a gravity
feed-forward computed once) and feed into the same `step_dynamics` call from example 02 — only how
`tau`/`external` are built differs between them.

## Walkthrough

A standing pose: `coordinate_of` maps a body name to its `q` index directly, so the four legs are
set without building any kinematic chain by hand:

```cpp
Vec q_stand(nq);
neutral(model, q_stand.data());
for (int i = 0; i < 4; ++i) {
    q_stand[coordinate_of(model, std::string(legs[i]) + "_hip")] = 0.0;
    q_stand[coordinate_of(model, std::string(legs[i]) + "_thigh")] = 0.8;
    q_stand[coordinate_of(model, std::string(legs[i]) + "_calf")] = -1.6;
}
```

> **`coordinate_of(model, body_name)`** (example helper, `common.hpp`) — looks up a body's name,
> then returns its `q`-index via `model.q_index()`; a convenience over writing out numeric joint
> indices by hand.

With an external wrench, the equation of motion gains a term: $\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}) = \boldsymbol{\tau} + \boldsymbol{\mathcal{F}}_{\mathrm{ext}}$,
where $\boldsymbol{\mathcal{F}}_{\mathrm{ext}}$ is a generalized force already expressed in the same joint-space coordinates
as $\boldsymbol{\tau}$ — no Jacobian needed when the force acts directly on a body's own six degrees of freedom,
which is exactly the base's case.

**`--support gantry`**: one wrench on the base body, expressed in the base's *own* frame (what
`external_forces` expects) — weight support at the center of mass plus a spring-damper pulling the
base back toward a hover pose. The moment includes the lever arm from the base origin to the center
of mass:

```cpp
Vec3<double> com;
center_of_mass(model, workspace, q.data(), &com);
const Vec3<double> velocity = base_pose.rotation.act({ v[3], v[4], v[5] });
const Vec3<double> force = Vec3<double> { 0, 0, weight }
    + (hold - base_pose.translation) * 1000.0 - velocity * 100.0;
const Vec3<double> tilt = base_pose.rotation.inverse().log();
const Vec3<double> moment_body
    = base_pose.rotation.inverse().act((com - base_pose.translation).cross(force))
    + tilt * 40.0 - Vec3<double> { v[0], v[1], v[2] } * 4.0;
external[base] = SpatialForce<double>(moment_body, base_pose.rotation.inverse().act(force));
```

> **`external_forces`** — one `SpatialForce` (`moment`, `force`) per body, including the universe
> (body 0), expressed in *that body's own frame*, not the world frame — which is why every world
> vector above gets passed through `base_pose.rotation.inverse().act(...)` before being stored.
> `SE3::act(vec)` rotates a vector by a pose's rotation (and, for a point, also translates it);
> `.inverse().act(...)` is therefore "world → body." `rnea`/`aba`/`step_dynamics` all accept this same
> array as an optional trailing argument.

**`--support ground`**: a foot contact force is not already in joint-space coordinates — it acts at
a point on the foot, in world coordinates — so it needs a Jacobian to become a generalized force.
The *principle of virtual work* makes the conversion exact: a virtual joint displacement $\delta \boldsymbol{q}$
moves the foot by $\delta \boldsymbol{x} = \boldsymbol{J}(\boldsymbol{q})\,\delta \boldsymbol{q}$ (the same linear map example 01 checked), so the work
a contact force $\boldsymbol{f}$ does is $\boldsymbol{f}^\mathsf{\boldsymbol{T}}\delta \boldsymbol{x} = \boldsymbol{f}^\mathsf{\boldsymbol{T}}\boldsymbol{J}(\boldsymbol{q})\,\delta \boldsymbol{q} = (\boldsymbol{J}(\boldsymbol{q})^\mathsf{\boldsymbol{T}}\boldsymbol{f})^\mathsf{\boldsymbol{T}}\delta \boldsymbol{q}$
— and for that to match the work the equivalent generalized force would do, $\boldsymbol{\tau}_{\mathrm{contact}}^\mathsf{\boldsymbol{T}}\delta \boldsymbol{q}$,
for *every* $\delta \boldsymbol{q}$, the generalized force must be $\boldsymbol{\tau}_{\mathrm{contact}} = \boldsymbol{J}(\boldsymbol{q})^\mathsf{\boldsymbol{T}}\boldsymbol{f}$.
That is the only equation this half of the example runs: `frame_jacobian`'s linear rows do double
duty — the foot's world velocity (`J @ v`, for the contact's damping term) and, transposed, turning
a desired foot force directly into generalized joint forces via $\boldsymbol{J}^\mathsf{\boldsymbol{T}}\boldsymbol{f}$:

```cpp
frame_jacobian(model, workspace, feet[i], J.data(), ReferenceFrame::LocalWorldAligned);
Vec3<double> velocity { 0, 0, 0 };
for (int k = 0; k < nv; ++k) {
    velocity += Vec3<double> { J[6 * k + 3], J[6 * k + 4], J[6 * k + 5] } * v[k];
}
...
for (int k = 0; k < nv; ++k) {   // tau += J_linear^T f
    tau[k] += J[6 * k + 3] * tx + J[6 * k + 4] * ty + J[6 * k + 5] * normal;
}
```

> **`frame_jacobian(model, workspace, q, frame, J, reference_frame)`** — the `6 x nv` Jacobian of a
> frame's spatial velocity (rows 0-2 angular, 3-5 linear, column-major); `LocalWorldAligned` is used
> here so the linear rows map joint velocities directly to the foot's world-frame velocity, and so
> $\boldsymbol{J}_{\mathrm{linear}}^\mathsf{\boldsymbol{T}}\boldsymbol{f}$ above is a world-frame force's generalized force directly, with no
> extra rotation needed. The transpose itself is applied as a three-line loop rather than through a
> dedicated library function, since the virtual-work identity above is all it takes.

The normal force is a one-sided spring-damper (never pulls); friction is a "bristle" spring anchored
to the point the foot last touched down, clamped to the Coulomb cone and dragged along once it
slips — this is the example's own contact model, not a library feature:

```cpp
const double normal = std::max(0.0, contact_k * -p.z - contact_d * velocity.z);
double tx = -contact_stiction * (p.x - anchor[i][0]) - contact_sticking_damping * velocity.x;
double ty = -contact_stiction * (p.y - anchor[i][1]) - contact_sticking_damping * velocity.y;
const double limit = contact_friction * normal, magnitude = std::hypot(tx, ty);
if (magnitude > limit && magnitude > 0) {   // slipping: clamp and drag the anchor along
    tx *= limit / magnitude;
    ty *= limit / magnitude;
    anchor[i][0] = p.x + tx / contact_stiction;
    anchor[i][1] = p.y + ty / contact_stiction;
}
```

Both modes drive the legs with the same PD + gravity feed-forward, where the feed-forward term is
computed *once* at the standing pose rather than every step — valid because `rnea` at zero velocity
and acceleration is purely `g(q)`, and the reference pose it's evaluated at never changes:

```cpp
Vec tau_gravity(nv), zero_v(nv, 0.0), zero_a(nv, 0.0);
rnea(model, scratch, q_stand.data(), zero_v.data(), zero_a.data(), tau_gravity.data());
...
const Vec q_ref = reference(t);
Vec q_error(nv);
difference(model, q.data(), q_ref.data(), q_error.data());
for (int i = 6; i < nv; ++i) {
    tau[i] = kp * q_error[i] - kd * v[i] + tau_gravity[i];
}
std::fill(tau.begin(), tau.begin() + 6, 0.0);   // the base is not actuated
```

> **`difference(model, q1, q2, out)`** — the tangent vector that `integrate(q1, out, 1.0)` would turn
> back into `q2`; the manifold-correct replacement for `q2 - q1`, needed here because the base
> coordinate includes a quaternion that a plain subtraction would corrupt. `tau[0:6]` is left exactly
> zero (not driven by anything) because the base has no actuator in this model — only the legs
> (indices 6 and up) are.

## Options

`--robot go2|a1`, `--support gantry|ground`, `--seconds`, `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_03_floating_base_simulation --support ground --robot a1 --viewer
```

Watch the feet stick and slip in the viewer; a stiffer `contact_stiction` (edit the source) sticks
harder before slipping, and increasing `--dt` eventually destabilizes the normal spring-damper.
