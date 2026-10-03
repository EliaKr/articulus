# 13 — directional_derivatives_jvp

Forward-mode JVPs (`rnea_jvp`, `crba_mvp`, `aba_jvp`, `crba_jvp`): one directional derivative,
computed directly in $O(N_b)$, without ever assembling the dense Jacobian or mass matrix the
corresponding dense derivative would need. Snippets below are C++; the Python port is a line-for-line
translation.

## Walkthrough

A single random vector `dx` plays several different roles below — JVPs don't know or care what you
call the direction, only that it's a vector in the tangent space:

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

**`rnea_jvp`**: `tau` and its directional derivative along `(dq, dv, da = dx)` in one call —`tau`
comes out equal to plain `rnea(q, v, a)` for free:

```cpp
Vec tau(nv), dtau(nv);
rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(), dv.data(),
    dx.data(), tau.data(), dtau.data());
```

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

**`crba_mvp`**: `M(q) @ x`, with `x = dx`, never assembling `M`:

```cpp
Vec Mx(nv);
crba_mvp(model, workspace, jvp, q.data(), dx.data(), Mx.data());
```

**`aba_jvp`**: `tau` is first made physically consistent with a random `a` via `rnea`, so the primal
`qddot` from `aba_jvp` has a known answer — it must equal that same `a` (the
`ABA(RNEA(a)) = a` identity from example 01, now exercised through the JVP path):

```cpp
Vec tau_consistent(nv);
rnea(model, workspace, q.data(), v.data(), a.data(), tau_consistent.data());
Vec qddot(nv), dqddot(nv);
aba_jvp(model, workspace, jvp, q.data(), v.data(), tau_consistent.data(), dq.data(),
    dv.data(), dx.data(), qddot.data(), dqddot.data());
```

**`crba_jvp`**: `M(q)^-1 @ x`, with `x = dx`, never assembling `Minv`:

```cpp
Vec Minv_x(nv);
crba_jvp(model, workspace, jvp, q.data(), dx.data(), Minv_x.data());
```

## Options

`--robot go2|a1` (floating base, on purpose, to exercise the `dq`/`v` tangent-length convention),
`--seed`.

## Try it

```sh
./articulus_example_13_directional_derivatives_jvp --robot a1 --seed 42
```

Every check in this example is a cross-check against an independent computation, not a fixed
reference number, so any seed/robot combination it accepts should pass.
