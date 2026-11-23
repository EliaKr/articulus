# 14. Cotangents (VJP)

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/14_cotangents_vjp.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/14_cotangents_vjp.py){ .md-button }

## The big picture

Examples 12 and 13 moved *forward*: a direction on the inputs produced a direction on the
outputs. VJPs run the other way — a cotangent on an *output* produces the cotangent on every
*input*, which is exactly what backpropagating a scalar loss through the dynamics needs (the
"differentiable simulator" use case: a trajectory optimizer or a learned controller wants
$\partial L/\partial(\boldsymbol{q},\boldsymbol{v},\boldsymbol{\tau})$, not $\partial(\text{output})/\partial(\text{input})$). This example
builds two real scalar losses — a tracking loss through `aba_vjp` and an effort loss through
`rnea_vjp` — and checks each gradient the way a machine-learning framework's gradient check works:
against a central finite difference of the loss itself. `mass_matvec_vjp`/`inverse_mass_matvec_vjp` have no natural
scalar loss (they're linear maps, not something you'd minimize), so those two are checked instead
against the adjoint identity $\bar{\boldsymbol{y}}\cdot\delta \boldsymbol{y}=\bar{\boldsymbol{q}}\cdot\delta \boldsymbol{q}+\bar{\boldsymbol{x}}\cdot\delta \boldsymbol{x}$, with
`δy` itself obtained from a finite difference — the same methodology the test suite already uses
for these two functions, now shown directly in example code.

## Walkthrough

**`aba_vjp`**: a tracking loss, $L(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau}) = \tfrac{1}{2}|\mathrm{ABA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{\tau}) - \dot{\boldsymbol{v}}_{\mathrm{target}}|^2$
(a "come to rest" objective, target zero). The cotangent seed is $\partial L/\partial\dot{\boldsymbol{v}}$,
computed by hand since `L`'s only output-side dependence is through `aba_a`:

```cpp
Vec aba_a(nv), a_bar(nv);
aba(model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
for (int i = 0; i < nv; ++i) {
    a_bar[i] = aba_a[i] - a_target[i]; // dL/da
}
Vec a_out(nv), tau_bar(nv), q_bar(nv), v_bar(nv);
aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
    a_out.data(), tau_bar.data(), q_bar.data(), v_bar.data());
```

> **`VjpWorkspace<T>(model)`** — scratch storage shared by all VJP functions below, paired with
> `model` and constructed once, like `Workspace`/`JvpWorkspace`.
>
> **`aba_vjp(model, workspace, vjp, q, v, tau, a_bar, a, tau_bar, q_bar, v_bar)`** — given a
> cotangent `a_bar` on `aba`'s output, returns the cotangents on all three inputs,
> `(tau_bar, q_bar, v_bar) = dL/d(tau, q, v)` for whatever scalar `L` `a_bar` came from, in one
> extra $O(N_b)$ reverse pass; `a` (the primal output, named `aba_a` in the snippet above only to
> avoid shadowing the file's own `a`) comes back too, at no extra cost, same as the
> primal-for-free pattern in `rnea_jvp`.

`(tau_bar, q_bar, v_bar)` is checked against a per-component central finite difference of `L`
itself — `tau`/`v` perturbed with plain `±h` (both already live in `Rⁿᵛ`), `q` perturbed with
`integrate(q, e_i, ±h)` on the manifold (trivial here since panda is fixed-base and `e_i`/`q` share
a space, but written the general way on purpose, matching examples 12/13):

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

Three independent `report.small` calls (one per gradient component `tau_bar`/`v_bar`/`q_bar`)
confirm `aba_vjp`'s analytical gradient matches this finite-difference one to within `1e-5`/`1e-4`.

**`rnea_vjp`**: an effort loss, $L(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a}) = \tfrac{1}{2}|\mathrm{RNEA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a})|^2$. Since
$\partial L/\partial\boldsymbol{\tau} = \boldsymbol{\tau}$ for this particular `L` (the gradient of $\tfrac{1}{2}|\boldsymbol{\tau}|^2$ with
respect to `tau` is `tau` itself), the cotangent seed needs no extra computation — it's just `tau`:

```cpp
const Vec tau_bar_seed = tau;   // dL/dtau = tau for L = 1/2 |tau|^2
Vec tau_out(nv), q_bar2(nv), v_bar2(nv), a_bar2(nv);
rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar_seed.data(),
    tau_out.data(), q_bar2.data(), v_bar2.data(), a_bar2.data());
```

> **`rnea_vjp(model, workspace, vjp, q, v, a, tau_bar, tau, q_bar, v_bar, a_bar)`** — the mirror
> image of `aba_vjp`: given a cotangent `tau_bar` on `rnea`'s output, returns
> `(q_bar, v_bar, a_bar) = dL/d(q, v, a)`, plus the primal `tau` for free.

Same finite-difference check as above, this time perturbing `(q, v, a)` and comparing against
`effort_loss`; same three `report.small` calls, same tolerances.

**`mass_matvec_vjp`/`inverse_mass_matvec_vjp`**: for `y = M(q) @ x`, there's no scalar loss to differentiate — `y` is
a vector, not a number — so instead of a loss gradient check, the adjoint identity itself is
verified directly. A VJP's defining property, for any map $\boldsymbol{y}=\boldsymbol{f}(\boldsymbol{q},\boldsymbol{x})$ with Jacobian
$\boldsymbol{J}=[\partial \boldsymbol{y}/\partial \boldsymbol{q}\ \ \partial \boldsymbol{y}/\partial \boldsymbol{x}]$, is that it returns $(\bar{\boldsymbol{q}},\bar{\boldsymbol{x}})=\boldsymbol{J}^\mathsf{\boldsymbol{T}}\bar{\boldsymbol{y}}$;
substituting $\delta \boldsymbol{y} = \boldsymbol{J}(\delta \boldsymbol{q},\delta \boldsymbol{x})$ (the first-order Taylor expansion) into
$\bar{\boldsymbol{y}}\cdot\delta \boldsymbol{y}$ and using $\bar{\boldsymbol{y}}^\mathsf{\boldsymbol{T}}\boldsymbol{J}=(\boldsymbol{J}^\mathsf{\boldsymbol{T}}\bar{\boldsymbol{y}})^\mathsf{\boldsymbol{T}}$ gives
$\bar{\boldsymbol{y}}\cdot\delta \boldsymbol{y} = \bar{\boldsymbol{q}}\cdot\delta \boldsymbol{q}+\bar{\boldsymbol{x}}\cdot\delta \boldsymbol{x}$ for *every* $(\delta \boldsymbol{q},\delta \boldsymbol{x})$ —
not an approximation, an algebraic identity that must hold exactly. That is what's checked below,
with $\delta \boldsymbol{y}$ obtained from a central finite difference of the same dense-`M`-plus-matvec
computation examples 12/13 already used, rather than from $\boldsymbol{J}(\delta \boldsymbol{q},\delta \boldsymbol{x})$ directly, since no
dense $\boldsymbol{J}$ is ever formed:

```cpp
Vec y(nv), q_bar3(nv), x_bar3(nv);
mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(), y_bar.data(), y.data(),
    q_bar3.data(), x_bar3.data());

const auto apply_mass_matrix = [&](const Vec& qi, const Vec& xi) {
    Vec Mi(nv * nv), result(nv, 0.0);
    crba(model, workspace, qi.data(), Mi.data());
    for (int i = 0; i < nv; ++i) {
        for (int j = 0; j < nv; ++j) {
            result[i] += Mi[i * nv + j] * xi[j];
        }
    }
    return result;
};
const Vec y_plus = apply_mass_matrix(q_plus, x_plus);
const Vec y_minus = apply_mass_matrix(q_minus, x_minus);
dy_fd[i] = (y_plus[i] - y_minus[i]) / (2 * h);
// mvp_lhs = dot(y_bar, dy_fd); mvp_rhs = dot(q_bar3, dq) + dot(x_bar3, dx);
```

> **`mass_matvec_vjp(model, workspace, vjp, q, x, y_bar, y, q_bar, x_bar)`** — given a cotangent `y_bar`
> on `M(q) @ x`, returns `(q_bar, x_bar)` such that the adjoint identity above holds for every
> tangent direction; `y` (the primal `M(q) @ x`) comes back too. Declared in `mass_matvec_vjp.hpp` despite
> the `mvp` name, alongside `inverse_mass_matvec_vjp` itself.
>
> **`inverse_mass_matvec_vjp(model, workspace, vjp, q, x, z_bar, z, q_bar, x_bar)`** — the same adjoint relationship
> for `z = M(q)^{-1} @ x` instead of `M(q) @ x`; checked the identical way below against a finite
> difference of `inverse_mass_matvec` (built from `inverse_mass_matrix`'s `Minv`, the same helper
> pattern as example 12).

`report.small` on `mvp_lhs - mvp_rhs` (and the analogous `vjp_lhs - vjp_rhs` for `inverse_mass_matvec_vjp`)
confirms both sides of the identity agree to within `1e-4` — note this is one check per function,
not three, since the identity bundles `q_bar` and `x_bar` together into a single scalar comparison
rather than checking each gradient component separately.

## Options

`--robot panda` (fixed base: `nq == nv`, so the finite differences are plain vector arithmetic, no
`integrate` subtlety beyond what's already shown), `--seed`.

## Try it

```sh
./articulus_example_14_cotangents_vjp --seed 7
```

Swap `a_target` for something other than zero (e.g. a target acceleration from a reference
trajectory) to see `aba_vjp` produce the gradient of a real tracking objective instead of a "come to
rest" one — `aba_vjp` never looks at `a_target` itself, only at the cotangent you hand it, so the
finite-difference check still has to hold regardless of what `L` is.
