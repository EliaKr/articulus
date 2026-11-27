# 10. Visualize a robot

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/10_visualize_robot.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/10_visualize_robot.py){ .md-button }

## The big picture

This is the smallest useful way to sanity-check that a URDF loaded the way you expect: animate every
joint with a smooth, deterministic velocity profile, and either watch it in the browser or (headless)
check that the animated configuration never leaves the manifold or the joint limits. There's no
dynamics here at all — just kinematics and the viewer.

## Walkthrough

`q` lives on a manifold, not a vector space — concretely, a quaternion joint's four numbers are
constrained to unit norm, so `q` doesn't admit plain addition the way `v` (a genuine tangent vector)
does. `integrate(q, v, dt)` is the manifold's retraction: for a revolute/prismatic joint it reduces
to ordinary $\boldsymbol{q}+\boldsymbol{v}\,dt$, but for a quaternion joint it means $\boldsymbol{q}\leftarrow \boldsymbol{q}\otimes\exp(\tfrac{1}{2} \boldsymbol{v}\,dt)$
(quaternion multiplication by the exponential of the angular velocity) — a step that stays exactly on
the unit sphere by construction, rather than one that drifts off it and needs renormalizing
afterward. Velocity, not position, is written every frame; `integrate` applies it to `q`, staying
valid for any joint type (a plain `q[i] += v[i] * dt` would silently denormalize a quaternion joint
on a floating base):

```cpp
for (int i = 0; i < nv; ++i) {
    v[i] = 0.5 * std::cos(t * 0.6 + 0.7 * i);
}
integrate(model, q.data(), v.data(), dt, q.data());
```

> **`integrate(model, q, v, dt, q_out)`** — the manifold-correct way to advance a configuration by a
> tangent velocity over a time step; used here purely for animation, with no dynamics behind `v` at
> all (it's just a hand-picked function of time, not the output of `aba`).

`integrate` does not know about joint limits, so each coordinate with a finite limit is clamped
after the fact, and the largest single-step correction is tracked — a large value would mean the
velocity profile is too aggressive for this robot's limits:

```cpp
for (int i = 0; i < nq; ++i) {
    const double clamped = std::clamp(q[i], model.lower_q_limits()[i], model.upper_q_limits()[i]);
    worst_violation = std::max(worst_violation, std::abs(q[i] - clamped));
    q[i] = clamped;
}
```

> **`model.lower_q_limits()`/`model.upper_q_limits()`** — per-coordinate joint limits from the URDF
> (infinite where a joint is unbounded, e.g. a continuous revolute joint or the floating base).

With `--viewer`, `Display::show` pushes `q` to the browser at up to 60 Hz; `--collision` swaps the
visual meshes for the collision geometry, decided once at construction:

```cpp
Display display(robot, args);
...
display.show(t, q.data());
```

> **`Display`** (example helper, wraps `articulus::viz::Viewer`) — `--viewer` opens a WebSocket
> server and serves either `load_urdf_visual_geometry` or `load_urdf_collision_geometry` depending on
> `--collision`; without `--viewer`, `show` is a no-op and the loop runs as fast as possible.

## Options

`--robot go2|a1|g1|panda|talos`, `--floating` (adds a synthesized `SE3` base), `--seconds`,
`--viewer`, `--collision`, `--port`.

## Try it

```sh
./articulus_example_10_visualize_robot --robot talos --viewer --collision
```

Collision geometry is usually much simpler than the visual meshes — a good first check when a URDF's
collision model looks wrong only in the physics, not in renders.
