# 13 — directional_derivatives_jvp

Forward-mode JVPs (`rnea_jvp`, `crba_mvp`, `aba_jvp`, `crba_jvp`): one directional derivative,
computed directly in $O(N_b)$, without ever assembling the dense `nv x nv` Jacobian or mass matrix
the corresponding dense derivative would need.

## What it demonstrates

That a JVP is just "the derivative along one direction," so the same random vector can play several
different roles across the four functions — and that this all still works correctly on a floating
base, where `dq` has length `nv` even though `nq = nv + 1`.

## Walkthrough

1. **One direction, several roles.** A single random vector `dx` is used as `rnea_jvp`'s
   acceleration tangent `da`, `crba_mvp`'s input vector `x`, `aba_jvp`'s torque tangent `dtau`, and
   `crba_jvp`'s input vector `x`. JVPs don't know or care what you call the direction — it's just a
   vector in the tangent space — so reusing it across four unrelated quantities is not a shortcut,
   it's the point.
2. **`rnea_jvp`: `(tau, dtau)` in one pass.** `tau` must equal plain `rnea(q, v, a)` (the JVP computes
   the primal for free); `dtau` is checked against a central finite difference of `rnea` itself, where
   `q` is perturbed with `integrate(q, dq, ±h)` (the manifold-correct way — plain `q ± h·dq` is wrong
   whenever `nq != nv`, which is exactly the case here).
3. **`crba_mvp`: `M(q) @ x`, no `M`.** Checked against the much more expensive path: `crba` to build
   the dense `M`, then an explicit matrix-vector product.
4. **`aba_jvp`: `(qddot, dqddot)`.** `tau` is first made physically consistent with a random `a` via
   `rnea` (so `qddot` from `aba_jvp` has a known answer: it must equal that same `a`, the
   `ABA(RNEA(a)) = a` identity from example 01, now exercised through the JVP path); `dqddot` is
   checked against a finite difference of `aba`.
5. **`crba_jvp`: `M(q)^-1 @ x`, no `Minv`.** Checked against `crba_derivatives`'s dense `Minv` times
   `x` — the JVP never forms `Minv` to get there.

## Output

`nq`/`nv` (showing the floating-base `nq = nv + 1` relationship), then one `[ok]` line per function.

## Checks

Primal `tau` matches `rnea` exactly (`1e-12`); `dtau` matches a finite difference of `rnea` (`1e-5`);
`crba_mvp` matches dense `M @ x` (`1e-9`); primal `qddot` matches the known `a` (`1e-8`); `dqddot`
matches a finite difference of `aba` (`1e-4`, looser because `aba`'s own finite-difference noise floor
is higher than `rnea`'s); `crba_jvp` matches `Minv @ x` (`1e-8`).

## Options

`--robot go2|a1` (floating base, on purpose), `--seed`.

## Try it

```sh
./articulus_example_13_directional_derivatives_jvp --robot a1 --seed 42
```

Different seeds exercise different random configurations and directions; since every check here is a
cross-check against an independent computation (not a fixed reference number), any seed should pass.
