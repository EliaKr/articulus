# 01 — basics

Load a URDF and run every core algorithm once, checking each one against an identity or a finite
difference rather than a precomputed reference number — so the example doubles as a self-contained
proof that kinematics, dynamics, and their derivatives agree with each other.

## What it demonstrates

A tour of the scalar API in the order a new user would reach for it: build a model, compute forward
kinematics and a frame Jacobian, run RNEA/ABA/CRBA, and check the three dynamics algorithms and the
dense analytical derivatives against each other.

## Walkthrough

1. **Load and inspect.** `load_robot(name, /*free_floating_base=*/true)` loads one of the five bundled
   URDFs (fixed links merged into frames, mimic joints enforced) with a synthesized `SE3` base, then
   prints `nq`, `nv`, and `total_mass`.
2. **Random state.** `random_configuration` draws a valid `q` (the only draw shared bit-for-bit with
   the Python port, for the same seed); `v`/`a` come from each language's own RNG.
3. **Kinematics.** `forward_frame_kinematics` fills body *and* frame poses in one pass; the example
   prints the world position of one frame (`--frame`, default per robot).
4. **The three dynamics algorithms must agree.** `crba` gives the dense mass matrix `M`; `rnea` at
   `(q, v, a)` and at `(q, v, 0)` gives `tau` and the bias term `h = tau - M a`; the example rebuilds
   `tau` as `M @ a + h` and checks the residual is zero to `1e-9`. `aba(q, v, tau)` must then recover
   the original `a` — forward and inverse dynamics undo each other.
5. **Jacobians against finite differences.** `frame_jacobian` (`LocalWorldAligned`) gives `J`; `J @ v`
   is checked against a central difference of the frame position under `integrate(q, v, ±h)`. The
   Jacobian *time derivative* (`frame_jacobian_time_derivative`) is checked the same way, against a
   finite difference of the Jacobian itself.
6. **Center of mass.** `center_of_mass` with velocity output, checked against `Jcom @ v`.
7. **Analytical derivatives, briefly.** `rnea_derivatives`'s `dtau_dv` is checked one column at a time
   against a central difference of `rnea` in velocity — the same style examples 12-14 use at length
   for the rest of the derivative API.

## Output

Body/frame counts and mass, the queried frame's world position, the center of mass and its velocity,
then one `[ ok ]`/`[FAIL]` line per check with the measured value and tolerance.

## Checks

Every check here is an *identity* (RNEA/CRBA/ABA agreeing with each other) or a finite difference —
there is no precomputed "golden" number anywhere in the file.

## Options

`--robot go2|a1|g1|talos|panda` (default `go2`, floating base), `--frame NAME` (default per robot:
`panda_ee`, `head_link`, `left_sole_link`, or `FL_foot`), `--seed N`.

## Try it

```sh
./articulus_example_01_basics --robot talos --frame left_sole_link
./articulus_example_01_basics --robot panda --seed 7
```

Different robots exercise different joint types (talos/g1 have many revolute joints and a deep tree;
panda is fixed-base) through the exact same code path.
