# 02 — fixed_base_simulation

## The big picture

The goal is the simplest possible closed-loop simulation — release an arm under gravity with joint
damping and let it swing — verified not by eyeballing a trajectory but by a physical invariant: the
mechanical energy at any instant, plus whatever the damping has removed so far, must equal the energy
at the start. That means the example needs three things wired together every step: a way to measure
energy from `(q, v)` alone, a control law (`tau = -damping * v`), and the forward-dynamics
integrator that advances the state. Snippets below are C++; the Python port is a line-for-line
translation.

## Walkthrough

Start raised, away from the bottom of the swing, so there's potential energy to convert:

```cpp
Vec q(model.nq()), v(nv, 0.0), tau(nv, 0.0);
neutral(model, q.data());
q[0] += 0.8;
q[1] += 0.6;
q[3] += 0.4;
```

> **`neutral(model, q)`** — fills `q` with the model's reference configuration (every joint at its
> zero/identity position); a plain starting point to offset from.

The energy function is called at `t = 0`, then again at the end, so it needs to recompute both terms
from whatever `(q, v)` happen to be at the time — nothing is cached between calls:

```cpp
const auto energy = [&] {
    crba(model, energy_workspace, q.data(), M.data());
    double kinetic = 0;
    for (int i = 0; i < nv; ++i) {
        for (int j = 0; j < nv; ++j) {
            kinetic += 0.5 * v[i] * M[i * nv + j] * v[j];
        }
    }
    Vec3<double> com;
    center_of_mass(model, energy_workspace, q.data(), &com);
    return kinetic - mass * model.gravity().dot(com);
};
```

> **`crba(model, workspace, q, M)`** — the dense joint-space mass matrix $M(q)$ (row-major, `nv x
> nv`); here it supplies the kinetic-energy quadratic form $\tfrac12 v^\mathsf{T}Mv$.
> **`center_of_mass(model, workspace, q, com)`** — the world-frame center of mass (position only,
> since velocity/acceleration aren't needed for potential energy); `model.gravity()` points down, so
> `-mass * gravity.dot(com)` works out to $+mgh$ with the usual sign convention.

The control law is pure joint viscous damping — nothing else acts on the arm, which is exactly what
makes the energy balance a clean check (every joule lost has one explicit, analytically-tracked
cause):

```cpp
for (int i = 0; i < nv; ++i) {
    tau[i] = -damping * v[i];
    dissipated += damping * v[i] * v[i] * dt;
}
```

`dissipated` accumulates the energy the damping removes in the same loop that applies it, rather
than being inferred from the trajectory afterward. The one physics call per step is
`step_dynamics`, an example-local helper (not part of the library) that bundles the whole
semi-implicit Euler update:

```cpp
inline void step_dynamics(const Model<double>& model, Workspace<double>& workspace, Vec& q,
    Vec& v, const Vec& tau, double dt, const SpatialForce<double>* external = nullptr)
{
    Vec a(v.size());
    aba(model, workspace, q.data(), v.data(), tau.data(), external, a.data());
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] += dt * a[i];
    }
    integrate(model, q.data(), v.data(), dt, q.data());
}
```

> **`step_dynamics(model, workspace, q, v, tau, dt, external)`** (example helper, `common.hpp`) —
> `a = aba(q, v, tau)` (forward dynamics: the acceleration produced by `tau`), then
> semi-implicit Euler: `v += dt * a` first, then `q = integrate(q, v, dt)` using the *already
> updated* `v` — this ordering is what keeps the scheme's energy drift bounded rather than growing
> without limit, unlike the plain (explicit) Euler ordering.

The quantity worth looking at afterward is `energy(T) + dissipated - energy(0)`: what's left plus
what the damping removed should equal what you started with. Semi-implicit Euler doesn't conserve
energy exactly (it has a known first-order drift), which is why this check uses a tolerance rather
than requiring an exact match.

## Options

`--robot panda` (only robot this example is written for), `--seconds`, `--dt`, `--damping` (N·m·s/rad
on every joint), `--viewer`.

## Try it

```sh
./articulus_example_02_fixed_base_simulation --damping 0.0 --seconds 2
```

With zero damping there's nothing to dissipate, so `energy(T) - energy(0)` in isolation shows
semi-implicit Euler's own energy drift; push `--dt` up and watch it grow.
