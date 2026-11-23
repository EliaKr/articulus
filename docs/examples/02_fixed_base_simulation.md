# 2. Fixed-base simulation

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/02_fixed_base_simulation.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/02_fixed_base_simulation.py){ .md-button }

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

The equation of motion being integrated is $\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}) = \boldsymbol{\tau}$, with $\boldsymbol{\tau}$ set below to
pure joint damping. Multiplying both sides by $\boldsymbol{v}^\mathsf{\boldsymbol{T}}$ and using the standard identity
$\boldsymbol{v}^\mathsf{\boldsymbol{T}}(\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})) = \frac{d}{dt}\big(\tfrac{1}{2} \boldsymbol{v}^\mathsf{\boldsymbol{T}}\boldsymbol{M}(\boldsymbol{q})\boldsymbol{v} + \boldsymbol{\mathcal{V}}(\boldsymbol{q})\big)$ (kinetic
plus potential energy — the Coriolis/centrifugal part of $\boldsymbol{h}$ does no net work, by construction) gives
$\dot{\boldsymbol{E}} = \boldsymbol{v}^\mathsf{\boldsymbol{T}}\boldsymbol{\tau}$: the mechanical energy's rate of change is exactly the power the
generalized force delivers. That is the one identity this whole example checks numerically. The
energy function is called at `t = 0`, then again at the end, so it needs to recompute both terms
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

> **`crba(model, workspace, q, M)`** — the dense joint-space mass matrix $\boldsymbol{M}(\boldsymbol{q})$ (row-major, `nv x
> nv`); here it supplies the kinetic-energy quadratic form $\tfrac{1}{2} \boldsymbol{v}^\mathsf{\boldsymbol{T}}\boldsymbol{M}\boldsymbol{v}$.
> **`center_of_mass(model, workspace, q, com)`** — the world-frame center of mass (position only,
> since velocity/acceleration aren't needed for potential energy); `model.gravity()` points down, so
> `-mass * gravity.dot(com)` works out to $+m\boldsymbol{g}\boldsymbol{h}$ with the usual sign convention.

The control law is pure joint viscous damping, $\boldsymbol{\tau} = -\boldsymbol{c} \boldsymbol{v}$ — nothing else acts on the arm, which
is exactly what makes the energy balance a clean check. Substituting into $\dot{\boldsymbol{E}} = \boldsymbol{v}^\mathsf{\boldsymbol{T}}\boldsymbol{\tau}$
gives $\dot{\boldsymbol{E}} = -\boldsymbol{c}\,\boldsymbol{v}^\mathsf{\boldsymbol{T}}\boldsymbol{v} \le 0$: the energy is monotonically non-increasing, and its exact
rate of loss is the same quantity accumulated on the right below, so integrating $-\dot{\boldsymbol{E}}$ over the
run should reproduce `dissipated` to within the integrator's own error:

```cpp
for (int i = 0; i < nv; ++i) {
    tau[i] = -damping * v[i];
    dissipated += damping * v[i] * v[i] * dt;
}
```

`dissipated` accumulates $\boldsymbol{c}\,\boldsymbol{v}^\mathsf{\boldsymbol{T}}\boldsymbol{v}\,dt$ — a forward-Euler approximation of $\int -\dot{\boldsymbol{E}}\,dt$
— in the same loop that applies the torque, rather than being inferred from the trajectory
afterward. The one physics call per step is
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

The quantity worth looking at afterward is `energy(T) + dissipated - energy(0)`: by the power-balance
identity above, this should be zero in continuous time — what's left plus what the damping removed
should equal what you started with. Semi-implicit Euler doesn't satisfy $\dot{\boldsymbol{E}} = \boldsymbol{v}^\mathsf{\boldsymbol{T}}\boldsymbol{\tau}$
exactly at any finite `dt` (it has a known first-order energy-drift error, the price of being an
explicit, symplectic-like scheme rather than an implicit one), which is why this check uses a
tolerance rather than requiring an exact match.

## Options

`--robot panda` (only robot this example is written for), `--seconds`, `--dt`, `--damping` (N·m·s/rad
on every joint), `--viewer`.

## Try it

```sh
./articulus_example_02_fixed_base_simulation --damping 0.0 --seconds 2
```

With zero damping there's nothing to dissipate, so `energy(T) - energy(0)` in isolation shows
semi-implicit Euler's own energy drift; push `--dt` up and watch it grow.
