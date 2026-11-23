# 12. Dynamics derivatives

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/12_dynamics_derivatives.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/12_dynamics_derivatives.py){ .md-button }

## The big picture

The dense analytical derivatives (`rnea_derivatives`, `aba_derivatives`, `inverse_mass_matrix`) are
usually introduced as "closed-form Jacobians of the dynamics," which doesn't say *why* you'd want
one. This example answers that by using them for something concrete, in one continuous story at a
single found configuration `q*`: first, `dtau_dq` is a real Newton-method Jacobian that *solves for*
an equilibrium; then `aba_derivatives`'s three matrices build a local linear model that *predicts*
nonlinear dynamics to measurable accuracy; finally, two independently-derived ways of getting
`M(q)^-1` are shown to agree, closing the loop back to `crba`'s own dense `M`.

## Walkthrough

The problem: find the configuration where gravity exactly balances a constant commanded torque,
$\boldsymbol{g}(\boldsymbol{q}^*) = \boldsymbol{\tau}_{\mathrm{cmd}}$, starting away from any equilibrium and commanding a nonzero torque on
one joint (not just zero, which would make the found equilibrium the trivial "hangs straight down"
case):

```cpp
Vec q(nq);
neutral(model, q.data());
q[1] = -0.5;
q[3] = -2.0;
Vec tau_cmd(nv, 0.0);
tau_cmd[1] = 0.5;
```

At $\boldsymbol{v}=\boldsymbol{a}=0$, `rnea_derivatives`'s `dtau_dq` is exactly $\partial \boldsymbol{g}/\partial \boldsymbol{q}$ — the Jacobian a
Newton solver needs for the root-finding problem $\boldsymbol{g}(\boldsymbol{q})-\boldsymbol{\tau}_{\mathrm{cmd}}=0$:

```cpp
rnea(model, workspace, q.data(), zero.data(), zero.data(), g.data());
residual[i] = tau_cmd[i] - g[i];
...
rnea_derivatives(model, workspace, derivatives, q.data(), zero.data(), zero.data(),
    dtau_dq.data(), dtau_dv.data());
```

> **`rnea_derivatives(model, workspace, derivatives, q, v, a, dtau_dq, dtau_dv)`** — the dense,
> closed-form (not finite-differenced, not autodiff) Jacobians $\partial\boldsymbol{\tau}/\partial \boldsymbol{q}$ and
> $\partial\boldsymbol{\tau}/\partial \boldsymbol{v}$ of `rnea`'s own output at the given state; needs its own
> `DerivativeWorkspace` scratch object, constructed once and reused like `Workspace`. Only `dtau_dq`
> is used here (at `v=0`, `dtau_dv` isn't needed for this particular equilibrium condition).

This is Newton's method for the root-finding problem $\boldsymbol{g}(\boldsymbol{q})-\boldsymbol{\tau}_{\mathrm{cmd}}=0$: linearizing
$\boldsymbol{g}(\boldsymbol{q}+\delta)\approx \boldsymbol{g}(\boldsymbol{q}) + \boldsymbol{J}\delta$ with $\boldsymbol{J}=$ `dtau_dq` (the tangent-space differential, which is
exactly why the step below is applied with `integrate` rather than plain addition), the step that
would zero the linearized residual solves $\boldsymbol{J}\delta = \boldsymbol{r}$, $\boldsymbol{r}=\boldsymbol{\tau}_{\mathrm{cmd}}-\boldsymbol{g}(\boldsymbol{q})$. `dtau_dq` is
square but not symmetric, so that system is instead formed as the square Gauss-Newton normal
equations $(\boldsymbol{J}^\mathsf{\boldsymbol{T}}\boldsymbol{J}+\boldsymbol{\lambda}^2 \boldsymbol{\mathcal{I}})\,\delta = \boldsymbol{J}^\mathsf{\boldsymbol{T}}\boldsymbol{r}$ — for invertible $\boldsymbol{J}$ this $\delta$ is
exactly $\boldsymbol{J}^{-1}\boldsymbol{r}$, the plain Newton step, obtained using only a symmetric-positive-definite
solve rather than a general linear solve the library doesn't provide:

```cpp
for (int r = 0; r < nv; ++r) {
    for (int c = 0; c < nv; ++c) {
        double sum = 0;
        for (int k = 0; k < nv; ++k) {
            sum += dtau_dq[k * nv + r] * dtau_dq[k * nv + c];
        }
        A[r * nv + c] = sum;
    }
    A[r * nv + r] += damping * damping;
    for (int k = 0; k < nv; ++k) {
        rhs[r] += dtau_dq[k * nv + r] * residual[k];
    }
}
const Vec delta = solve_spd(A, rhs);
integrate(model, q.data(), delta.data(), 1.0, q.data());
```

The loop repeats until the residual is tiny; convergence is quadratic (a handful of iterations) once
near the solution, the hallmark of a correctly-implemented Newton step.

At `(q*, v=0, tau_cmd)`, `aba_derivatives` returns the three Jacobians of the forward dynamics *and*,
through its optional trailing output, the primal acceleration — which should be (near) zero, since
that is what "equilibrium" means, a free correctness check on the Newton solve above:

```cpp
Vec ddq_dq(nv * nv), ddq_dv(nv * nv), ddq_dtau(nv * nv), a_star(nv);
aba_derivatives(model, workspace, derivatives, q.data(), zero.data(), tau_cmd.data(),
    ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(), a_star.data());
```

> **`aba_derivatives(model, workspace, derivatives, q, v, tau, ddq_dq, ddq_dv, ddq_dtau, [a])`** —
> $\partial\dot{\boldsymbol{v}}/\partial \boldsymbol{q}$, $\partial\dot{\boldsymbol{v}}/\partial \boldsymbol{v}$, and $\partial\dot{\boldsymbol{v}}/\partial\boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q})^{-1}$
> for the acceleration `aba` would produce at this state, all from one fused traversal
> (calling `aba`, `rnea_derivatives`, and `inverse_mass_matrix` separately would repeat the underlying
> kinematics and articulated-body pass); the optional trailing `a` pointer returns that primal
> acceleration too, at no extra cost.

The linear model built from those three matrices predicts the acceleration after a small
perturbation `(dq, dv, dtau)`; it's compared against nonlinear `aba` at the perturbed state, at two
step sizes, specifically to see the error scale like $O(\boldsymbol{h}^2)$ — the signature of a linearization
that's actually correct, as opposed to one that merely happens to match at a single arbitrary `h`:

```cpp
const auto linearized_prediction_error = [&](double h) {
    Vec predicted(nv, 0.0);
    for (int i = 0; i < nv; ++i) {
        for (int j = 0; j < nv; ++j) {
            predicted[i] += h
                * (ddq_dq[i * nv + j] * dq[j] + ddq_dv[i * nv + j] * dv[j]
                    + ddq_dtau[i * nv + j] * dtau[j]);
        }
    }
    Vec q_perturbed(nq), v_perturbed(nv), tau_perturbed(nv), actual(nv);
    integrate(model, q.data(), dq.data(), h, q_perturbed.data());
    for (int i = 0; i < nv; ++i) {
        v_perturbed[i] = h * dv[i];
        tau_perturbed[i] = tau_cmd[i] + h * dtau[i];
    }
    aba(model, workspace, q_perturbed.data(), v_perturbed.data(), tau_perturbed.data(), actual.data());
    ...
};
const double error_h = linearized_prediction_error(h);
const double error_2h = linearized_prediction_error(2 * h);
```

Finally, `ddq_dtau` (from the fused ABA-derivatives pass above) and `inverse_mass_matrix`'s `Minv` (its
own dedicated, cheaper-than-`crba`+solve recursion) are the same $\boldsymbol{M}(\boldsymbol{q})^{-1}$ computed two completely
different ways — a cross-check between two independent implementations of the same mathematical
object:

```cpp
inverse_mass_matrix(model, workspace, q.data(), Minv.data());
// ddq_dtau and Minv are numerically the same matrix here
crba(model, workspace, q.data(), M.data());
// M @ Minv should be the identity
```

> **`inverse_mass_matrix(model, workspace, q, Minv)`** — $\boldsymbol{M}(\boldsymbol{q})^{-1}$ directly, via Featherstone's
> articulated-body recursion; it never forms, factorizes, or solves against the dense `M` that
> `crba` builds.

## Options

`--robot panda` (only robot this example is written for — gravity-sensitive coordinates are needed
for the equilibrium search), `--seed` (the random perturbation direction only; `q_start`/`tau_cmd`
are fixed for reproducibility).

## Try it

Edit `tau_cmd`'s index in the source: the panda's last coordinate is a mimic-constrained gripper
finger whose gravity torque is structurally zero for *every* `q` (the two fingers' contributions
cancel), so commanding a nonzero torque there has no solution — Newton's residual floors instead of
going to zero, a instructive way to see the method fail to converge rather than diverge.
