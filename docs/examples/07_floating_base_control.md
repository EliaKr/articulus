# 07 — floating_base_control

Whole-body inverse dynamics on a free-flyer whose six base coordinates are treated as *actuated* (a
hovering platform, or a leg-and-base system controlled as one unit): one RNEA call over all `nv`
coordinates gives both the leg torques and the base wrench in a single, consistent step.

## What it demonstrates

That RNEA does not care whether a coordinate is a "real" actuator or a virtual one — the inverse
dynamics law from example 05 extends unchanged to the base, as long as the reference trajectory is
twice differentiable on the manifold.

## Walkthrough

1. **A 6D base reference.** `q_ref(t)` traces a circle at constant height with a roll/yaw sway, built
   from a smooth ramp (`u³(10 - 15u + 6u²)`, zero first and second derivative at `u = 0, 1`) so the
   first second eases in rather than starting with a jump in acceleration.
2. **Reference derivatives by finite difference of `difference`.** Unlike example 05's closed-form
   sinusoid, here `v_ref`/`a_ref` are central differences of `q_ref`/`v_ref` through `difference` —
   the general-purpose way to numerically differentiate *any* reference on the manifold, including
   one with a quaternion in it (see `docs/examples.md`'s design notes).
3. **One error, one RNEA call.** `e = difference(q, q_ref)` is `[rotation error; position error;
   leg errors]` in one `nv`-vector; `a_cmd = a_ref + Kp e + Kd (v_ref - v)`; `tau = RNEA(q, v, a_cmd)`
   produces `tau[0:6]` (the base wrench) and `tau[6:]` (leg torques) together — there is no separate
   base controller.
4. **An unknown push.** For one second, `external[base].force` adds a sideways force the controller's
   model never sees, exactly like 05's payload.

## Output

A `t | base position error | base orientation error | base wrench magnitude` table.

## Checks

RMS base position/orientation/leg errors after the first second (`2e-2`), and the final tracking
error across *all* coordinates at the last reference point (`5e-3`) — tight, because by the end the
push has stopped and the ramp has long since settled.

## Options

`--robot go2|a1`, `--seconds`, `--kp` (`kd = 2√kp`), `--push` (N, sideways on the base during
`t ∈ [2, 3)`), `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_07_floating_base_control --push 80 --viewer
```

A big enough push will eventually break the final-tracking-error check — a concrete way to see where
this particular gain set's disturbance-rejection margin runs out.
