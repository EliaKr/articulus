# 06 — gravity_compensation

$g(q) = \mathrm{RNEA}(q, 0, 0)$ is exactly the joint torque that holds a fixed-base arm still against
gravity at configuration `q`. Three phases, same `g(q)` call reused in all of them.

## What it demonstrates

RNEA's bias term in isolation (zero velocity and acceleration cancels every Coriolis and inertia
term, leaving only gravity), and how little else is needed to make an arm feel weightless, come to
rest after a push, or hold a target.

## Walkthrough

1. **Hold.** `tau = g(q)` alone, every step — nothing else, no feedback. If `g(q)` really is the
   gravity-canceling torque, the arm should not drift even though there is no stiffness holding it in
   place.
2. **Push.** A velocity kick on the first three joints, then `tau = g(q) - damping * v`: gravity
   compensation plus pure joint viscous damping, nothing driving the arm toward any particular pose —
   it should coast to a stop wherever the damping leaves it.
3. **Regulate.** `tau = g(q) + Kp e - Kd v`, `e = difference(q, q_target)`: an ordinary PD law added on
   top of the gravity term, now actually biased toward a target.
4. All three phases call `step_dynamics` unchanged; only how `tau` is computed differs.

## Output

The initial gravity torques, then a `t | phase | |v| | |q - q_target|` table at ~10 samples.

## Checks

During `hold`, the arm's drift from its start pose stays under `1e-9` rad; during `push`, the speed
right before the `regulate` phase starts is below 5% of the speed right after the kick (damping
actually arrested the motion); and the final distance to the target is small (`2e-3` rad).

## Options

`--robot panda`, `--kp` (regulation gain; `kd` is set to a damping ratio of ~0.5 on the heavy joints,
`0.12 * kp`), `--damping` (push-phase joint damping), `--dt`, `--viewer`.

## Try it

```sh
./articulus_example_06_gravity_compensation --damping 0.5 --viewer
```

A much smaller push-phase damping makes the "coast to a stop" phase visibly swing for longer before
the regulate phase kicks in — the drift check during `hold` is unaffected either way, since it only
exercises the first two seconds.
