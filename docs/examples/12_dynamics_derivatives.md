# 12 — dynamics_derivatives

The dense analytical derivatives (`rnea_derivatives`, `aba_derivatives`, `crba_derivatives`) used for
something, rather than only checked against finite differences in isolation the way example 01 does
in passing. Three phases, all at the *same* found configuration `q*`.

## What it demonstrates

That `dtau_dq` is a real Newton-method Jacobian you can plug into a root solve, that
`aba_derivatives`'s three matrices are a genuine local linear model of the forward dynamics (not just
numbers that happen to match a finite difference), and that `aba_derivatives`'s `ddq_dtau` and
`crba_derivatives`'s `Minv` are the *same* mathematical quantity, computed by two different fused
recursions that never go through a dense `M`.

## Walkthrough

1. **The problem.** $g(q) = \mathrm{RNEA}(q, 0, 0)$ is the gravity torque at `q`. The example starts
   away from any equilibrium and looks for the configuration `q*` where gravity exactly balances a
   constant commanded torque: $g(q^*) = \tau_{\mathrm{cmd}}$ (not just zero — a nonzero commanded
   torque on one joint, so the found equilibrium isn't the trivial "arm hangs straight down" case).
2. **Newton-Raphson with `rnea_derivatives`.** At $v=a=0$, `dtau_dq` from `rnea_derivatives` is
   exactly $\partial g/\partial q$. Because it's square but not symmetric, the step is the square
   Gauss-Newton normal equations $(J^\mathsf{T}J+\lambda^2 I)\,\delta = J^\mathsf{T}r$ — for
   invertible $J$ this $\delta$ is exactly $J^{-1}r$, the plain Newton step, computed with only an SPD
   solve (C++ has no general dense solver; Python uses `np.linalg.solve` directly, matching example
   04's own pattern). The step is applied with `integrate`, convergence is quadratic (residual drops
   to machine precision in about 6 iterations).
3. **Linearizing with `aba_derivatives`.** At `(q*, v=0, tau_cmd)`, `aba_derivatives` returns
   `(ddq_dq, ddq_dv, ddq_dtau)` *and*, through its optional trailing output, the primal acceleration —
   which must be (near) zero, since that is what "equilibrium" means. A random small perturbation
   `(dq, dv, dtau)` is used to predict `qddot` linearly (`predicted = h·(ddq_dq@dq + ddq_dv@dv +
   ddq_dtau@dtau)`) and compared against nonlinear `aba` at the perturbed state, at two step sizes `h`
   and `2h`. The error should be $O(h^2)$ — dropping the linearization's own higher-order terms — so
   doubling `h` should roughly quadruple the error; the example checks the ratio directly, not just
   that the error is "small."
4. **Closing the loop.** `ddq_dtau` (from the fused ABA-derivatives pass) and `crba_derivatives`'s
   `Minv` (a dedicated, cheaper-than-`crba`+solve recursion) must be numerically identical — they are
   the same $M(q)^{-1}$, computed two different ways. `crba`'s dense `M` times either one must be the
   identity.

## Output

Newton iteration count and final residual; the linearized-prediction error at `h` and `2h` with the
observed ratio (printed so you can see it land near 4, not just pass/fail).

## Checks

`g(q*) = tau_cmd` to `1e-9`; convergence in under 15 iterations; the equilibrium acceleration is
(near) zero; the linearized prediction error at `h` is small and its ratio between `h` and `2h` lands
in `(2.5, 6.0)` (a loose band around the expected 4, robust to the two languages' different random
perturbation directions); `ddq_dtau` matches `crba_derivatives`'s `Minv`; `M @ Minv = I`.

## Options

`--robot panda` (only robot this example is written for — gravity-sensitive coordinates are needed
for the equilibrium search), `--seed` (the random perturbation direction only; `q_start`/`tau_cmd` are
fixed for reproducibility).

## Try it

Edit `tau_cmd`'s index in the source: the panda's last coordinate is a mimic-constrained gripper
finger whose gravity torque is structurally zero for *every* `q` (the two fingers' contributions
cancel), so commanding a nonzero torque there has no solution — a instructive way to see Newton's
method fail to converge (the residual floors instead of going to zero) rather than diverge.
