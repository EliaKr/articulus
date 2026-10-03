# 10 — visualize_robot

Animate every joint of a robot with a smooth velocity profile and watch it in the browser. Snippets
below are C++; the Python port is a line-for-line translation.

## Walkthrough

Velocity, not position, is written every frame; `integrate` applies it to `q`, staying valid for any
joint type (a plain `q[i] += v[i] * dt` would silently denormalize a quaternion joint):

```cpp
for (int i = 0; i < nv; ++i) {
    v[i] = 0.5 * std::cos(t * 0.6 + 0.7 * i);
}
integrate(model, q.data(), v.data(), dt, q.data());
```

`integrate` does not know about joint limits, so each coordinate with a finite limit is clamped
after the fact, and the largest single-step correction is tracked:

```cpp
for (int i = 0; i < nq; ++i) {
    const double clamped = std::clamp(q[i], model.lower_q_limits()[i], model.upper_q_limits()[i]);
    worst_violation = std::max(worst_violation, std::abs(q[i] - clamped));
    q[i] = clamped;
}
```

With `--viewer`, `Display::show` pushes `q` at up to 60 Hz; `--collision` swaps the visual meshes for
the collision geometry, which is how the viewer is told which geometry to load:

```cpp
Display display(robot, args);
...
display.show(t, q.data());
```

## Options

`--robot a1|g1|go2|panda|talos`, `--floating` (adds a synthesized `SE3` base), `--seconds`,
`--viewer`, `--collision`, `--port`.

## Try it

```sh
./articulus_example_10_visualize_robot --robot talos --viewer --collision
```

Collision geometry is usually much simpler than the visual meshes — a good first check when a URDF's
collision model looks wrong only in the physics, not in renders.
