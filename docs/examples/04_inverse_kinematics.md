# 04 — inverse_kinematics

Newton-Raphson on `SE(3)` targets: measure a pose error, solve a damped least-squares step with the
frame Jacobian, and move the configuration *on the manifold*. No simulation, no dynamics — just the
kinematics and the Jacobian.

## What it demonstrates

The standard pattern for any manifold optimization in Articulus: linearize with a Jacobian, solve in
tangent space, apply the step with `integrate` (never `q += dq`), repeat.

## Walkthrough

1. **The error.** Position error is a plain subtraction; orientation error is the rotation vector of
   `target.rotation * pose.rotation.inverse()` (the SO(3) logarithm, `rotation_log` in Python,
   `SE3::log()` in C++) — a proper tangent-space quantity, not a quaternion difference.
2. **The Jacobian.** `frame_jacobian` in `LocalWorldAligned` coordinates gives rows 0-2 angular, 3-5
   linear, matching the error's `[rotation; position]` layout (or just the position rows with
   `--position-only`).
3. **The damped step.** `dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e` (Levenberg-Marquardt): solved as a small
   `rows × rows` system (`rows` = 3 or 6, not `nv`), not an `nv × nv` one, because the unknowns outnumber
   the error dimensions on most robots. `solve_spd`/`np.linalg.solve` do the solve; `λ = 1e-3` keeps
   the step bounded near a Jacobian singularity.
4. **Applying the step.** `integrate(model, q, dq, 1.0)` moves the configuration along the computed
   tangent vector, then joint limits are clamped coordinate-wise.
5. **Targets.** Each target is the pose of the same frame at a nearby random configuration (interpolated
   70% of the way from neutral), so Newton-Raphson from the neutral pose is a fair, always-reachable
   test — not an adversarial one.

## Output

Each target's position, a few `error` lines from the first target's iterations, then
`converged/did NOT converge after N iterations, error E` per target.

## Checks

All requested targets converge to `1e-9`, and convergence takes fewer than 30 iterations on average
(quadratic convergence near the solution should need far fewer; this catches a regression to linear
convergence).

## Options

`--robot panda`, `--frame NAME` (default `panda_ee`), `--targets N`, `--position-only`, `--seed N`,
`--viewer` (watches each target's iterations).

## Try it

```sh
./articulus_example_04_inverse_kinematics --position-only --targets 3
./articulus_example_04_inverse_kinematics --viewer
```

`--position-only` drops to a 3-row Jacobian and usually converges in fewer iterations (one fewer axis
to fight over); with `--viewer`, each displayed frame is one Newton iteration, paced to 20/s.
