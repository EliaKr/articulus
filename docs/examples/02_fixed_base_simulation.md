# 02 — fixed_base_simulation

A damped arm simulated with ABA and semi-implicit Euler. Snippets below are C++; the Python port is
a line-for-line translation.

## Walkthrough

Start raised, away from the bottom of the swing, so there's potential energy to convert:

```cpp
Vec q(model.nq()), v(nv, 0.0), tau(nv, 0.0);
neutral(model, q.data());
q[0] += 0.8;
q[1] += 0.6;
q[3] += 0.4;
```

The mechanical energy at the current `(q, v)`: `crba` gives the mass matrix for the kinetic term,
`center_of_mass` gives the height for the potential term. `model.gravity()` points down, so
`-mass * gravity.dot(com)` is `+mgh` with the usual sign:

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

The control law is pure joint viscous damping — nothing else acts on the arm:

```cpp
for (int i = 0; i < nv; ++i) {
    tau[i] = -damping * v[i];
    dissipated += damping * v[i] * v[i] * dt;
}
```

`dissipated` accumulates the energy the damping removes analytically, in the same loop, rather than
being recovered from the trajectory after the fact. `step_dynamics` (`common.hpp`/`common.py`) is the
loop's one physics call — `a = aba(q, v, tau)`, `v += dt a`, `q = integrate(q, v, dt)`:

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

The quantity worth looking at afterward is `energy(T) + dissipated - energy(0)`: what's left plus
what the damping removed should equal what you started with. Semi-implicit Euler doesn't conserve
energy exactly (it has a known first-order drift), which is why this is a tolerance check rather than
an exact one.

## Options

`--robot panda` (only robot this example is written for), `--seconds`, `--dt`, `--damping` (N·m·s/rad
on every joint), `--viewer`.

## Try it

```sh
./articulus_example_02_fixed_base_simulation --damping 0.0 --seconds 2
```

With zero damping there's nothing to dissipate, so `energy(T) - energy(0)` in isolation shows
semi-implicit Euler's own energy drift; push `--dt` up and watch it grow.
