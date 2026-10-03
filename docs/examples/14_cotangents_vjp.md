# 14 — cotangents_vjp

Reverse-mode VJPs (`rnea_vjp`, `aba_vjp`, `crba_mvp_vjp`, `crba_vjp`): given a cotangent on a dynamics
output, get the cotangent on every input in one $O(N_b)$ pass — the building block a differentiable
simulator or a trajectory optimizer needs to backpropagate a loss gradient through the dynamics.

## What it demonstrates

How to seed a VJP from an actual scalar loss's gradient (not an arbitrary vector) and verify the
result the way a machine-learning gradient check works: against a central finite difference of the
loss itself. `crba_mvp_vjp`/`crba_vjp` have no natural scalar loss to attach to the mass matrix
directly, so they're verified against the adjoint identity instead — the same two verification styles
the C++/Python test suites use for these functions.

## Walkthrough

1. **`aba_vjp`: backprop a tracking loss.** `L(q, v, tau) = 0.5 |ABA(q, v, tau) - qddot_target|^2`
   (a "come to rest" objective, `qddot_target = 0`); the cotangent seed is `a_bar = dL/dqddot =
   qddot - qddot_target`. `aba_vjp(q, v, tau, a_bar)` returns `(tau_bar, q_bar, v_bar) = dL/d(tau, q,
   v)` directly. Each is checked against a per-component central finite difference of `L` itself —
   `tau`/`v` perturbed with plain `±h`, `q` perturbed with `integrate(q, e_i, ±h)` on the manifold
   (trivial here since panda is fixed-base, `nq == nv`, but written the general way on purpose).
2. **`rnea_vjp`: backprop an effort loss.** `L(q, v, a) = 0.5 |RNEA(q, v, a)|^2`; since `dL/dtau =
   tau` for this `L`, the cotangent seed is just `tau` itself. `rnea_vjp(q, v, a, tau_bar=tau)` returns
   `(q_bar, v_bar, a_bar) = dL/d(q, v, a)`, checked the same way.
3. **`crba_mvp_vjp`/`crba_vjp`: the adjoint identity.** For `y = M(q) @ x`, the identity
   $\bar y\cdot\delta y=\bar q\cdot\delta q+\bar x\cdot\delta x$ must hold for *any* tangent direction
   `(δq, δx)`. There's no scalar loss to differentiate here, so `δy` itself comes from a central
   finite difference of `crba_mvp` (`(M(q+h·δq) @ (x+h·δx) - M(q-h·δq) @ (x-h·δx)) / 2h`); both sides
   of the identity are then compared directly. `crba_vjp` is checked the same way against
   `crba_derivatives`'s `Minv`.

## Output

One `[ok]` line per function/check — this example has no simulation loop, so there's no running
table.

## Checks

Each VJP's three outputs against a finite-difference gradient (`1e-5` for `tau`/`v`-direction
gradients, `1e-4` for the `q`-direction ones, which pick up the extra `integrate` roundoff); the two
adjoint identities to `1e-4` (finite-difference-of-`δy` precision, matching the test suite's own
tolerance for these exact checks).

## Options

`--robot panda` (fixed base: `nq == nv`, so the finite differences are plain vector arithmetic),
`--seed`.

## Try it

Swap `qddot_target` for something other than zero (a target acceleration profile, e.g. from a
reference trajectory) to see `aba_vjp` produce the gradient of a real tracking objective rather than
a "come to rest" one — the check against the finite difference of `L` still has to hold regardless of
what `L` is, since `aba_vjp` never looks at `qddot_target` itself, only at the cotangent you hand it.
