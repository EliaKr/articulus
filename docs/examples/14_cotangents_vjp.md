# 14 — cotangents_vjp

Reverse-mode VJPs (`rnea_vjp`, `aba_vjp`, `crba_mvp_vjp`, `crba_vjp`): given a cotangent on a
dynamics output, get the cotangent on every input in one $O(N_b)$ pass — the building block a
differentiable simulator or trajectory optimizer needs to backpropagate a loss gradient through the
dynamics. Snippets below are C++; the Python port is a line-for-line translation.

## Walkthrough

**`aba_vjp`**: a tracking loss, $L(q, v, \tau) = \tfrac12|\mathrm{ABA}(q,v,\tau) - \dot v_{\mathrm{target}}|^2$
(a "come to rest" objective, target zero). The cotangent seed is $\partial L/\partial\ddot q$:

```cpp
Vec qddot(nv), a_bar(nv);
aba(model, workspace, q.data(), v.data(), tau.data(), qddot.data());
for (int i = 0; i < nv; ++i) {
    a_bar[i] = qddot[i] - qddot_target[i];   // dL/dqddot
}
Vec qddot_out(nv), tau_bar(nv), q_bar(nv), v_bar(nv);
aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
    qddot_out.data(), tau_bar.data(), q_bar.data(), v_bar.data());
```

`(tau_bar, q_bar, v_bar) = dL/d(tau, q, v)` comes out directly. Checked against a per-component
central finite difference of `L` itself — `tau`/`v` perturbed with plain `±h`, `q` perturbed with
`integrate(q, e_i, ±h)` on the manifold (trivial here since panda is fixed-base, but written the
general way on purpose):

```cpp
Vec tau_plus = tau, tau_minus = tau;
tau_plus[i] += h;
tau_minus[i] -= h;
grad_tau_fd[i] = (tracking_loss(q, v, tau_plus) - tracking_loss(q, v, tau_minus)) / (2 * h);
...
Vec e(nv, 0.0), q_plus(nq), q_minus(nq);
e[i] = 1.0;
integrate(model, q.data(), e.data(), h, q_plus.data());
integrate(model, q.data(), e.data(), -h, q_minus.data());
grad_q_fd[i] = (tracking_loss(q_plus, v, tau) - tracking_loss(q_minus, v, tau)) / (2 * h);
```

**`rnea_vjp`**: an effort loss, $L(q, v, a) = \tfrac12|\mathrm{RNEA}(q,v,a)|^2$. Since
$\partial L/\partial\tau = \tau$ for this `L`, the cotangent seed is just `tau` itself:

```cpp
const Vec tau_bar_seed = tau;   // dL/dtau = tau for L = 1/2 |tau|^2
Vec tau_out(nv), q_bar2(nv), v_bar2(nv), a_bar2(nv);
rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar_seed.data(),
    tau_out.data(), q_bar2.data(), v_bar2.data(), a_bar2.data());
```

**`crba_mvp_vjp`/`crba_vjp`**: for `y = M(q) @ x`, there's no scalar loss to differentiate, so the
adjoint identity $\bar y\cdot\delta y=\bar q\cdot\delta q+\bar x\cdot\delta x$ is checked directly,
with `δy` itself coming from a central finite difference of `crba_mvp`:

```cpp
Vec y(nv), q_bar3(nv), x_bar3(nv);
crba_mvp_vjp(model, workspace, vjp, q.data(), x.data(), y_bar.data(), y.data(),
    q_bar3.data(), x_bar3.data());

const auto mass_matvec = [&](const Vec& qi, const Vec& xi) {
    Vec Mi(nv * nv), result(nv, 0.0);
    crba(model, workspace, qi.data(), Mi.data());
    for (int i = 0; i < nv; ++i) {
        for (int j = 0; j < nv; ++j) {
            result[i] += Mi[i * nv + j] * xi[j];
        }
    }
    return result;
};
const Vec y_plus = mass_matvec(q_plus, x_plus);
const Vec y_minus = mass_matvec(q_minus, x_minus);
dy_fd[i] = (y_plus[i] - y_minus[i]) / (2 * h);
// mvp_lhs = dot(y_bar, dy_fd); mvp_rhs = dot(q_bar3, dq) + dot(x_bar3, dx);
```

`crba_vjp` is checked the identical way against `crba_derivatives`'s `Minv @ x`.

## Options

`--robot panda` (fixed base: `nq == nv`, so the finite differences are plain vector arithmetic),
`--seed`.

## Try it

Swap `qddot_target` for something other than zero (e.g. a target acceleration from a reference
trajectory) to see `aba_vjp` produce the gradient of a real tracking objective instead of a "come to
rest" one — `aba_vjp` never looks at `qddot_target` itself, only at the cotangent you hand it, so the
finite-difference check still has to hold regardless of what `L` is.
