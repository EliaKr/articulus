# 02 — fixed_base_simulation

A damped pendulum-like arm, simulated with ABA, whose mechanical energy balance is the check: not
"does it look plausible" but "does kinetic + potential + dissipated energy stay constant to 2%".

## What it demonstrates

The simplest possible simulation loop — `a = ABA(q, v, tau)`, semi-implicit Euler, repeat — and a
physically meaningful way to verify a forward-dynamics integration without a reference trajectory.

## Walkthrough

1. **Start raised.** `neutral(model)` plus three joint offsets gives the arm potential energy to swing
   on; `tau = -damping * v` is pure joint viscous friction, nothing else.
2. **Energy function.** `crba` gives `M(q)` for the kinetic term `0.5 vᵀ M v`; `center_of_mass` gives
   the height for the potential term `-m g·com` (`model.gravity()` points down, so this is `+m g h`
   with the usual sign). `energy()` recomputes both from the *current* `q`/`v` every time it's called.
3. **The loop.** `step_dynamics` (in `common.hpp`) is one call: `a = aba(...)`, `v += dt a`,
   `q = integrate(q, v, dt)`. Dissipated energy is accumulated analytically (`damping * v² * dt`) in
   the same loop, not recovered from the trajectory after the fact.
4. **The check.** `(energy(T) + dissipated - energy(0)) / |energy(0)|` must be small: the energy the
   damping removed plus what's left must equal what you started with.

## Output

A `t | energy | |v|max` table at ~7 sample times, then the initial/final/dissipated energy numbers
and the checks.

## Checks

The relative energy balance (`2e-2`, loose because semi-implicit Euler has first-order energy drift),
that the arm actually moved (`|v|max > 0.1`, guards against a trivial all-zero run), and that the
state stayed finite (ABA has no joint limits of its own).

## Options

`--robot panda` (only robot this example is written for), `--seconds`, `--dt`, `--damping` (N·m·s/rad
on every joint), `--viewer`.

## Try it

```sh
./articulus_example_02_fixed_base_simulation --damping 0.0 --seconds 2
```

With zero damping the energy balance check still has to hold (nothing to dissipate) — a good way to
see semi-implicit Euler's own energy drift in isolation; push `--dt` up and watch the balance degrade.
