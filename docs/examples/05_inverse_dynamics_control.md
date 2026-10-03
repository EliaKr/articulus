# 05 — inverse_dynamics_control

Computed-torque control, side by side with plain joint PD, tracking the same sinusoidal reference on
a plant carrying a payload neither controller is told about.

## What it demonstrates

Why model-based control (RNEA in the loop) beats a model-free PD law: RNEA cancels gravity, Coriolis,
and the inertia coupling between joints exactly (for the part of the dynamics it *does* know), so
every joint sees the same clean second-order error dynamics regardless of pose.

## Walkthrough

1. **The law.** `a_cmd = a_ref + Kp e + Kd ė` is an ordinary PD *on acceleration*; feeding it to
   `tau = RNEA(q, v, a_cmd)` is what turns "I want this acceleration" into "here is the torque that
   produces it, given the actual current dynamics" — the inertia, Coriolis and gravity terms are
   exact at the controller's own model (the plant's unmodelled payload is the only mismatch).
2. **A twice-differentiable reference.** `q_ref/v_ref/a_ref` are closed-form sine/cosine/−sine of the
   same phase, so `a_ref` is exact, not finite-differenced — inverse dynamics needs a real
   acceleration target.
3. **The comparison controller** (`r == 1`) is `tau = Kp e + Kd ė` with no RNEA call at all: same
   gains, same reference, no model.
4. **The plant.** `load[carrier].force` puts the payload's weight, expressed in the carrier body's own
   frame, directly into `step_dynamics`'s external-force array — the controller never sees this array.
5. **Saturation.** Both controllers' torques are clamped to `model.effort_limits()`; the ratio of
   commanded-to-limit torque is tracked (after the first second, to skip the start-up transient) as a
   sanity check that the task is actually within the robot's capability.

## Output

A `t | |e| inverse dyn. | |e| plain PD` table, then the RMS tracking error of each controller after
the first second and the largest torque/limit ratio.

## Checks

The inverse-dynamics RMS error is small (`2e-2` rad); it beats plain PD by at least 5x; and the
commanded torques never exceeded the effort limits.

## Options

`--robot panda`, `--seconds`, `--payload` (kg, unknown to the controller), `--kp` (`kd` is set to
critical damping, `2√kp`), `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_05_inverse_dynamics_control --payload 5.0
```

A heavier unmodelled payload degrades the inverse-dynamics controller too (RNEA is only as good as
its model) — at some point the 5x-better check starts to fail, which is itself instructive about
where this architecture's assumptions break down.
