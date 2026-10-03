# 12 — dynamics_derivatives

The dense analytical derivatives (`rnea_derivatives`, `aba_derivatives`, `crba_derivatives`) used for
something real, rather than only checked against finite differences in isolation. Three phases, all
at the same found configuration `q*`. Snippets below are C++; the Python port is a line-for-line
translation (using `np.linalg.solve` where C++ uses `solve_spd`, since Python already depends on
numpy for linear algebra).

## Walkthrough

The problem: find the configuration where gravity exactly balances a constant commanded torque,
$g(q^*) = \tau_{\mathrm{cmd}}$, starting away from any equilibrium and commanding a nonzero torque on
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

At $v=a=0$, `rnea_derivatives`'s `dtau_dq` is exactly $\partial g/\partial q$:

```cpp
rnea(model, workspace, q.data(), zero.data(), zero.data(), g.data());
residual[i] = tau_cmd[i] - g[i];
...
rnea_derivatives(model, workspace, derivatives, q.data(), zero.data(), zero.data(),
    dtau_dq.data(), dtau_dv.data());
```

`dtau_dq` is square but not symmetric, so the Newton step is formed as the square Gauss-Newton
normal equations $(J^\mathsf{T}J+\lambda^2 I)\,\delta = J^\mathsf{T}r$ — for invertible $J$ this
$\delta$ is exactly $J^{-1}r$, the plain Newton step, using only an SPD solve:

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

The loop repeats until the residual is tiny; convergence is quadratic (a handful of iterations).

At `(q*, v=0, tau_cmd)`, `aba_derivatives` returns the three Jacobians of the forward dynamics *and*,
through its optional trailing output, the primal acceleration — which should be (near) zero, since
that is what "equilibrium" means:

```cpp
Vec ddq_dq(nv * nv), ddq_dv(nv * nv), ddq_dtau(nv * nv), a_star(nv);
aba_derivatives(model, workspace, derivatives, q.data(), zero.data(), tau_cmd.data(),
    ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(), a_star.data());
```

The linear model built from those three matrices predicts the acceleration after a small
perturbation `(dq, dv, dtau)`; it's compared against nonlinear `aba` at the perturbed state, at two
step sizes, specifically to see the error scale like $O(h^2)$ (not just "be small" at one `h`):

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

Finally, `ddq_dtau` (from the fused ABA-derivatives pass) and `crba_derivatives`'s `Minv` (a
dedicated, cheaper-than-`crba`+solve recursion) are the same $M(q)^{-1}$ computed two different ways:

```cpp
crba_derivatives(model, workspace, q.data(), Minv.data());
// ddq_dtau and Minv are numerically the same matrix here
crba(model, workspace, q.data(), M.data());
// M @ Minv should be the identity
```

## Options

`--robot panda` (only robot this example is written for — gravity-sensitive coordinates are needed
for the equilibrium search), `--seed` (the random perturbation direction only; `q_start`/`tau_cmd`
are fixed for reproducibility).

## Try it

Edit `tau_cmd`'s index in the source: the panda's last coordinate is a mimic-constrained gripper
finger whose gravity torque is structurally zero for *every* `q` (the two fingers' contributions
cancel), so commanding a nonzero torque there has no solution — Newton's residual floors instead of
going to zero, a instructive way to see the method fail to converge rather than diverge.
