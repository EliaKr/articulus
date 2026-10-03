# 03 — floating_base_simulation

A quadruped's six base degrees of freedom are not actuated, so something external has to hold it up.
Two unrelated ways to do that, both ending up as the same thing from ABA's point of view: an
`external_forces` wrench array and/or generalized forces added to `tau`.

## What it demonstrates

How to apply external forces (`--support gantry`) and how to turn a contact model into generalized
joint forces through the foot Jacobian's transpose (`--support ground`), while a plain joint PD
controller (plus a gravity feed-forward computed once by `rnea`) drives the legs in both modes.

## Walkthrough

1. **A standing pose.** Hip/thigh/calf coordinates are set directly on the four legs (`coordinate_of`
   maps a body name to its `q` index); the base height is set so the feet touch `z = 0` (`ground`) or
   the robot hovers (`gantry`).
2. **`gantry`.** One wrench on the base body: a vertical force equal to the robot's weight at the
   center of mass, plus a spring-damper pulling the base back to the hover pose, assembled in the
   *body* frame (`rotation.inverse().act(...)`) because that's what `external_forces`/`rnea`/`aba`
   expect. The moment includes the lever arm from the base origin to the center of mass
   (`(com - base_pose.translation).cross(force)`).
3. **`ground`.** For each foot: `frame_jacobian` gives the linear rows used both to get the foot's
   world velocity (`J @ v`) and, transposed, to turn a desired foot force into `tau` (`tau += Jᵀ f`,
   lines 184-186 of the C++). The normal force is a one-sided spring-damper
   (`max(0, k·penetration - d·v_z)`); friction is a "bristle" spring anchored to the point the foot
   last touched, clamped to the Coulomb cone and dragged along when it slips.
4. **Both modes** drive the legs with the same PD + gravity feed-forward
   (`tau = Kp e - Kd v + tau_gravity`, `e = difference(q, q_ref)`), where `tau_gravity = RNEA(q, v=0,
   a=0)` is computed once at the standing pose, not every step.

## Output

Weight, then a `t | base position | upright | contact fz` table (upright = the base's world `z` axis
dotted with world up, 1.0 = level).

## Checks

The state stayed finite; the base stayed upright (`z`-axis within ~25°); and, mode-specific, either
the base stayed within reach of the hover point (`gantry`) or the body never collapsed and the mean
contact force over the last 2 s matched the robot's weight within 10% (`ground`).

## Options

`--robot go2|a1`, `--support gantry|ground`, `--seconds`, `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_03_floating_base_simulation --support ground --robot a1 --viewer
```

Watch the feet stick and slip in the viewer; a stiffer `contact_stiction` (edit the source) sticks
harder before slipping, and increasing `--dt` eventually destabilizes the normal spring-damper.
