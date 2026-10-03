# 03 — floating_base_simulation

A quadruped's six base degrees of freedom are not actuated, so something external has to hold it up
— either an `external_forces` wrench or generalized forces folded into `tau` through a Jacobian
transpose. Snippets below are C++; the Python port is a line-for-line translation.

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

**`--support ground`**: for each foot, `frame_jacobian`'s linear rows do double duty — the foot's
world velocity (`J @ v`, for the contact's damping term) and, transposed, turning a desired foot
force directly into generalized joint forces:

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

The normal force is a one-sided spring-damper (never pulls); friction is a "bristle" spring anchored
to the point the foot last touched down, clamped to the Coulomb cone and dragged along once it
slips:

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
computed *once* at the standing pose (not every step, since RNEA at zero velocity/acceleration is
just `g(q)` and recomputing it at a fixed reference pose would be wasted work):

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

## Options

`--robot go2|a1`, `--support gantry|ground`, `--seconds`, `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_03_floating_base_simulation --support ground --robot a1 --viewer
```

Watch the feet stick and slip in the viewer; a stiffer `contact_stiction` (edit the source) sticks
harder before slipping, and increasing `--dt` eventually destabilizes the normal spring-damper.
