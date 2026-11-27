# 13. Directional derivatives (JVP)

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/13_directional_derivatives_jvp.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/13_directional_derivatives_jvp.py){ .md-button }

## The big picture

When only one directional derivative is needed — not the full `nv x nv` Jacobian or mass matrix —
computing it directly with a JVP is cheaper than building the dense object and contracting it. The
example makes that concrete by reusing a *single* random direction across four unrelated-looking
quantities, since a JVP is nothing more than "the derivative along one direction": the same vector
plays the acceleration tangent for `rnea_jvp`, the input vector for `mass_matvec`, the torque tangent
for `aba_jvp`, and the input vector for `inverse_mass_matvec` again. A floating base is used throughout
specifically to prove the tangent-length convention holds even when `nq != nv`.

## Walkthrough

Formally, a JVP evaluates the directional derivative of a map $\boldsymbol{f}$ at $\boldsymbol{x}$ along a direction
$\delta \boldsymbol{x}$:
$$
\mathrm{d}\boldsymbol{f}(\boldsymbol{x})[\delta \boldsymbol{x}] = \left.\frac{d}{d\varepsilon}\right|_{\varepsilon=0} \boldsymbol{f}(\boldsymbol{x}+\varepsilon\,\delta \boldsymbol{x}) = \boldsymbol{J}\boldsymbol{f}(\boldsymbol{x})\,\delta \boldsymbol{x},
$$
computed without ever forming the Jacobian $\boldsymbol{J}\boldsymbol{f}$ — only the (cheap) one-sided limit along one
direction. The four functions below are four different $\boldsymbol{f}$'s sharing this one definition, all fed
the same random $\delta \boldsymbol{x} = (d\boldsymbol{q}, d\boldsymbol{v}, d\boldsymbol{x})$:

```cpp
Vec q(nq), v(nv), a(nv), dq(nv), dv(nv), dx(nv);
random_configuration(model, rng, q.data());
for (int i = 0; i < nv; ++i) {
    v[i] = uniform(rng);
    a[i] = uniform(rng);
    dq[i] = uniform(rng);
    dv[i] = uniform(rng);
    dx[i] = uniform(rng);
}
JvpWorkspace<double> jvp(model);
```

> **`JvpWorkspace<T>(model)`** — scratch storage shared by all four JVP functions below, paired with
> `model` and reused across calls like `Workspace`, constructed once outside any loop.

**`rnea_jvp`**: `tau` and its directional derivative along `(dq, dv, da = dx)` in one call — `tau`
comes out equal to plain `rnea(q, v, a)` for free, since the primal result falls out of the same
tree pass that computes the derivative:

```cpp
Vec tau(nv), dtau(nv);
rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(), dv.data(),
    dx.data(), tau.data(), dtau.data());
```

> **`rnea_jvp(model, workspace, jvp, q, v, a, dq, dv, da, tau, dtau)`** — the directional derivative
> of `rnea`'s output along tangent direction `(dq, dv, da)`, computed in one extra `O(N_b)` tree
> pass over `rnea` itself — never building the dense `dtau_dq`/`dtau_dv` that
> `rnea_derivatives` would need for the same information.

`dtau` is checked against a central finite difference of `rnea` itself, perturbing `q` with
`integrate(q, dq, ±h)` — the manifold-correct way, since `q ± h·dq` would be wrong whenever
`nq != nv` (exactly the case here, on a floating base):

```cpp
integrate(model, q.data(), dq.data(), h, q_plus.data());
integrate(model, q.data(), dq.data(), -h, q_minus.data());
rnea(model, workspace, q_plus.data(), v_plus.data(), a_plus.data(), tau_plus.data());
rnea(model, workspace, q_minus.data(), v_minus.data(), a_minus.data(), tau_minus.data());
dtau_fd[i] = (tau_plus[i] - tau_minus[i]) / (2 * h);
```

**`mass_matvec`**: `M(q) @ x`, with `x = dx`, never assembling `M` — the special case of `rnea_jvp`
with `dq = dv = 0`, `da = x` (RNEA is affine in its acceleration argument), but implemented as its
own cheaper recursion rather than literally calling `rnea_jvp` that way:

```cpp
Vec Mx(nv);
mass_matvec(model, workspace, jvp, q.data(), dx.data(), Mx.data());
```

> **`mass_matvec(model, workspace, jvp, q, x, Mx)`** — `M(q) @ x` directly, skipping both the
> then-provably-zero velocity tangent and the primal `rnea` pass that `rnea_jvp` would otherwise do;
> it needs only `q` and `x`.

**`aba_jvp`**: `tau` is first made physically consistent with a random `a` via `rnea`, so the primal
output of `aba_jvp` has a known answer — it must equal that same `a` (the `ABA(RNEA(a)) = a`
identity from example 01, now exercised through the JVP path rather than the plain scalar one).
Named `aba_a` in the snippet only to avoid shadowing the file's own `a` (the random acceleration
`rnea` was fed above), not because the function itself has a different output name:

```cpp
Vec tau_consistent(nv);
rnea(model, workspace, q.data(), v.data(), a.data(), tau_consistent.data());
Vec aba_a(nv), da(nv);
aba_jvp(model, workspace, jvp, q.data(), v.data(), tau_consistent.data(), dq.data(),
    dv.data(), dx.data(), aba_a.data(), da.data());
```

> **`aba_jvp(model, workspace, jvp, q, v, tau, dq, dv, dtau, a, da)`** — the directional
> derivative of `aba`'s output along `(dq, dv, dtau)`; internally built from `rnea_jvp` plus a
> matrix-free application of $\boldsymbol{M}(\boldsymbol{q})^{-1}$ that *reuses* (not recomputes) the articulated-inertia
> factorization `aba` itself leaves behind — never building a dense `Minv`.

**`inverse_mass_matvec`**: `M(q)^-1 @ x`, with `x = dx`, never assembling `Minv` — `aba_jvp`'s own chain rule
with `dq = dv = 0`, so no primal `aba`/`rnea` pass runs at all:

```cpp
Vec Minv_x(nv);
inverse_mass_matvec(model, workspace, jvp, q.data(), dx.data(), Minv_x.data());
```

> **`inverse_mass_matvec(model, workspace, jvp, q, x, Mx)`** — `M(q)^{-1} @ x` directly, using only the
> position-only articulated-inertia factorization `inverse_mass_matrix` itself already builds, followed
> by the same matrix-free solve `aba_jvp` uses.

## Options

`--robot go2|a1` (floating base, on purpose, to exercise the `dq`/`v` tangent-length convention),
`--seed`.

## Try it

```sh
./articulus_example_13_directional_derivatives_jvp --robot a1 --seed 42
```

Every check in this example is a cross-check against an independent computation, not a fixed
reference number, so any seed/robot combination it accepts should pass.
