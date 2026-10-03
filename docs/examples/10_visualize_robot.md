# 10 — visualize_robot

Animate every joint of a robot with a smooth velocity profile and watch it in the browser. The
headless run checks the same animation stays on the configuration manifold and inside the joint
limits — a quick way to sanity-check that a URDF loaded the way you expect.

## What it demonstrates

Why `integrate` is the right way to animate a configuration (some joints store `q` as something that
isn't a plain angle, like a unit quaternion) and the `--viewer`/`--collision` inspection workflow.

## Walkthrough

1. **Velocity, not position.** `v[i] = 0.5 cos(0.6t + 0.7i)` is written into the *tangent* space every
   frame; `integrate(q, v, dt)` applies it to `q`, staying valid for any joint type (a plain
   `q[i] += v[i] * dt` would silently denormalize a quaternion joint).
2. **Clamping after the fact.** `integrate` does not know about joint limits, so each coordinate with
   a finite limit is clamped post-hoc, and the largest single-step correction is tracked (large values
   would mean the velocity profile is too aggressive for the limits).
3. **The viewer.** With `--viewer`, `Display.show` pushes `q` at up to 60 Hz; without it, the loop
   runs as fast as possible and only the final checks matter. `--collision` swaps the visual meshes
   for the collision geometry — useful for checking that a URDF's collision shapes are sane.

## Output

Body/frame/`nq`/`nv` counts, then the largest limit correction seen across the whole run.

## Checks

The final configuration is valid (`is_configuration_valid`, which checks e.g. quaternion
normalization) and every coordinate stayed finite.

## Options

`--robot a1|g1|go2|panda|talos`, `--floating` (adds a synthesized `SE3` base), `--seconds`,
`--viewer`, `--collision`, `--port`.

## Try it

```sh
./articulus_example_10_visualize_robot --robot talos --viewer --collision
```

Collision geometry is usually much simpler than the visual meshes (boxes/capsules instead of full
meshes) — a good first check when a URDF's collision model looks wrong only in the physics, not in
renders.
