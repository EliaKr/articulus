# 1. Basics

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/01_basics.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/01_basics.py){ .md-button }

## The big picture

This example is a tour of the scalar API in the order a new user would reach for it, and its design
goal is to need *no* reference data: every quantity it computes is checked against another quantity
computed a different way (an algebraic identity, or a finite difference), so the example proves the
API is internally consistent rather than asking you to trust a hard-coded number. The flow is: load a
model → kinematics → the three dynamics algorithms cross-checked against each other → Jacobians
cross-checked against finite differences of the kinematics → center of mass → the
dense analytical derivatives (`dtau_dv` checked column-by-column). Snippets below are C++; the Python port
(`examples/python/01_basics.py`) is a line-for-line translation.

## Walkthrough

Load a URDF with a synthesized floating base (fixed links merged into frames, mimic joints
enforced):

```cpp
Robot robot = load_robot(name, true);
const Model<double>& model = robot.model;
const int nq = model.nq(), nv = model.nv();
```

> **`load_robot(name, free_floating_base)`** (example helper, `common.hpp`) — wraps
> `articulus::urdf::load_file` with the options every example shares (merge fixed links,
> enforce mimic joints) and optionally synthesizes an `SE(3)` root. `model.nq()`/`model.nv()` are the
> configuration and tangent (velocity/acceleration/force) dimensions — equal for an all-revolute
> robot, but `nq = nv + 1` here because the floating base's quaternion has 4 numbers for 3 degrees of
> freedom.

A random valid state. `random_configuration` is the one draw that is bit-for-bit identical between
the C++ and Python ports for the same seed; `v`/`a` come from each language's own RNG, since there is
no equivalent "valid velocity" concept to sample from — any real vector is a valid tangent:

```cpp
std::mt19937_64 rng(static_cast<unsigned>(seed));
std::uniform_real_distribution<double> uniform(-1.0, 1.0);
Vec q(nq), v(nv), a(nv), tau(nv);
random_configuration(model, rng, q.data());
for (int i = 0; i < nv; ++i) {
    v[i] = uniform(rng);
    a[i] = uniform(rng);
}
```

> **`random_configuration(model, rng, q)`** — fills `q` with a uniformly random configuration that
> respects every joint's limits and manifold structure (e.g. a properly normalized unit quaternion
> for the floating base, not a random 4-vector).

Now that there's a state, the next step is to see where the robot actually is. `forward_kinematics`
would give body poses only; this example also wants one named frame, so it uses the combined call
that fills both in a single tree pass:

```cpp
const int frame = model.frame_index(frame_name);
std::vector<SE3<double>> body_poses(model.num_bodies()), frame_poses(model.num_frames());
forward_frame_kinematics(model, workspace, q.data(), body_poses.data(), frame_poses.data());
```

> **`forward_frame_kinematics(model, workspace, q, body_poses, frame_poses)`** — propagates body
> poses down the kinematic tree from `q`, then transforms every registered frame from its parent
> body; either output pointer may be `nullptr` if not needed. `model.frame_index(name)` looks up a
> frame's integer index once, so the hot path never does a string lookup.

Every dynamics call from here on evaluates or inverts one equation, the joint-space equations of
motion:
$$
\boldsymbol{M}(\boldsymbol{q})\dot{\boldsymbol{v}} + \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) = \boldsymbol{\tau},\qquad \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}) = \boldsymbol{C}(\boldsymbol{q},\boldsymbol{v})\boldsymbol{v} + \boldsymbol{g}(\boldsymbol{q}),
$$
where $\boldsymbol{h}$ bundles the velocity-dependent Coriolis/centrifugal terms and gravity, and $\boldsymbol{M}(\boldsymbol{q})$ is the
joint-space mass matrix. `rnea(q, v, a)` evaluates the left-hand side at a *given* acceleration — it
returns $\boldsymbol{M}(\boldsymbol{q})\boldsymbol{a} + \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$ — which is affine in `a`, so calling it once with the real `a` and once with
`a = 0` cleanly separates $\boldsymbol{M}(\boldsymbol{q})\boldsymbol{a}$ from $\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$ without needing `M` itself. With poses available, the
three dynamics algorithms are run and cross-checked against each other — not against a reference
library, against *each other*. `crba` gives the dense mass matrix $\boldsymbol{M}(\boldsymbol{q})$ directly; `rnea` called
twice (once with the real acceleration, once at zero) separates the inertia term from everything else
(gravity, Coriolis, centrifugal):

```cpp
Vec M(nv * nv), Minv(nv * nv), bias(nv), rebuilt(nv), a_forward(nv);
crba(model, workspace, q.data(), M.data());
inverse_mass_matrix(model, workspace, q.data(), Minv.data());
rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
const Vec zero(nv, 0.0);
rnea(model, workspace, q.data(), v.data(), zero.data(), bias.data());   // gravity + Coriolis
```

> **`crba(model, workspace, q, M)`** — the composite-rigid-body algorithm: the dense joint-space mass
> matrix $\boldsymbol{M}(\boldsymbol{q})$, row-major, `nv x nv`. It only reads `q` (no `v`, `a`, or `tau`).
> **`inverse_mass_matrix(model, workspace, q, Minv)`** — a *separate*, dedicated recursion that returns
> $\boldsymbol{M}(\boldsymbol{q})^{-1}$ directly; it never forms, factorizes, or solves against the dense `M` above — the two
> functions compute related but independently-derived quantities, which is exactly what the next
> check verifies.
> **`rnea(model, workspace, q, v, a, tau)`** — inverse dynamics: the generalized force `tau` needed to
> produce acceleration `a` at state `(q, v)`. It is affine in `a`, which is why calling it twice (once
> with the real `a`, once with zero) cleanly separates `M @ a` from everything else.

`tau` is rebuilt from `M @ a + bias` and compared against the `tau` RNEA returned directly for the
real `a` — two unrelated code paths that must produce the same number. Solving the equation of
motion above for the acceleration gives $\dot{\boldsymbol{v}} = \boldsymbol{M}(\boldsymbol{q})^{-1}(\boldsymbol{\tau} - \boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}))$ — that is exactly what
`aba` computes, via an $O(N_b)$ recursion that never forms $\boldsymbol{M}(\boldsymbol{q})^{-1}$ explicitly, rather than by
building `M`/`Minv` and multiplying. So `aba` is checked as the exact inverse of `rnea`: feeding its
own output `tau` back in must reproduce the original `a`:

```cpp
aba(model, workspace, q.data(), v.data(), tau.data(), a_forward.data());
```

> **`aba(model, workspace, q, v, tau, a)`** — the articulated-body algorithm: forward dynamics, the
> acceleration `a` produced by generalized force `tau` at state `(q, v)`. It is the mathematical
> inverse of `rnea` for the acceleration argument: `aba(q, v, rnea(q, v, a)) == a`.

`crba`'s `M` and `inverse_mass_matrix`'s `Minv` get one more cross-check, `M @ Minv = I` (not shown here
— see the source), closing the loop between the two independent recursions.

Next, a different equation entirely — pure kinematics, no mass or force anywhere. A frame's spatial
velocity is *linear* in the joint velocity, $\dot{\boldsymbol{x}} = \boldsymbol{J}(\boldsymbol{q})\boldsymbol{v}$, which is both the definition of the
Jacobian and the thing the next check verifies by computing $\dot{\boldsymbol{x}}$ two unrelated ways: once as
`J @ v`, and once as a finite difference of the kinematics themselves (`integrate` and
`forward_frame_kinematics` again, no dynamics involved):

```cpp
Vec J(6 * nv), Jdot(6 * nv);
frame_jacobian(model, workspace, q.data(), frame, J.data(), ReferenceFrame::LocalWorldAligned);
...
const double h = 1e-6;
Vec q_plus(nq), q_minus(nq);
integrate(model, q.data(), v.data(), h, q_plus.data());
integrate(model, q.data(), v.data(), -h, q_minus.data());
Workspace<double> other(model);
forward_frame_kinematics(model, other, q_plus.data(), no_bodies, fp.data());
forward_frame_kinematics(model, other, q_minus.data(), no_bodies, fm.data());
```

> **`frame_jacobian(model, workspace, q, frame, J, reference_frame)`** — the `6 x nv` Jacobian of one
> frame's spatial velocity, column-major (rows 0-2 angular, 3-5 linear). `ReferenceFrame::
> LocalWorldAligned` expresses it in world-aligned axes located at the frame's current origin, so
> `J @ v` is directly the frame origin's velocity in world coordinates.
> **`integrate(model, q, v, dt, q_out)`** — applies the tangent vector `v` to `q` for a (signed) time
> `dt`, staying on the configuration manifold (e.g. renormalizing a quaternion) — the only correct way
> to perturb a configuration; plain `q + h*v` is wrong whenever a joint's `nq != nv` (the floating
> base here).

`J @ v` is compared to the central difference `(fp - fm) / (2h)` of the frame's world position.
Differentiating $\dot{\boldsymbol{x}} = \boldsymbol{J}(\boldsymbol{q})\boldsymbol{v}$ once more in time gives the frame's spatial *acceleration*,
$\ddot{\boldsymbol{x}} = \boldsymbol{J}(\boldsymbol{q})\dot{\boldsymbol{v}} + \dot{\boldsymbol{J}}(\boldsymbol{q},\boldsymbol{v})\boldsymbol{v}$ — a second term, $\dot{\boldsymbol{J}} \boldsymbol{v}$, that has no counterpart in the
velocity equation and exists only because $\boldsymbol{J}$ itself changes as the tree moves ($\boldsymbol{x}$ is an ordinary
Euclidean quantity, so $\ddot{\boldsymbol{x}}$ is a literal second time derivative here; $\dot{\boldsymbol{v}}$, not $\ddot{\boldsymbol{q}}$, is
the generalized acceleration, since `q` itself only admits a well-defined second time derivative when
every joint's `nq == nv`). That $\dot{\boldsymbol{J}}$ is checked one level up from the velocity check, the same
finite-difference idea applied to `frame_jacobian` itself rather than to the kinematics:

```cpp
frame_jacobian_time_derivative(model, workspace, q.data(), v.data(), frame, Jdot.data(),
    ReferenceFrame::LocalWorldAligned);
```

> **`frame_jacobian_time_derivative(model, workspace, q, v, frame, Jdot, reference_frame)`** —
> $\dot{\boldsymbol{J}}$, such that $\boldsymbol{J}\boldsymbol{a}+\dot{\boldsymbol{J}}\boldsymbol{v}$ is the frame's spatial acceleration; needs `v` in addition to `q`
> because the Jacobian's own rate of change depends on how fast the tree is moving.

Center of mass, with its own Jacobian cross-check:

```cpp
Vec3<double> com, vcom, acom;
center_of_mass(model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
Vec Jcom(3 * nv);
center_of_mass_jacobian(model, workspace, q.data(), Jcom.data());
```

> **`center_of_mass(model, workspace, q, v, a, com, vcom, acom)`** — the world-frame center of mass
> and (through the optional trailing output pointers) its velocity and *classical* acceleration (no
> gravity offset folded in). **`center_of_mass_jacobian(model, workspace, q, Jcom)`** — the `3 x nv`
> Jacobian such that `Jcom @ v` is the center of mass velocity, checked against `vcom` above.

Finally, a preview of what examples 12-14 do at length for the rest of the derivative API: the dense
analytical velocity derivative `dtau_dv`, checked column-by-column against central finite differences of
`rnea` in velocity:

```cpp
DerivativeWorkspace<double> derivatives(model);
Vec dtau_dq(nv * nv), dtau_dv(nv * nv);
rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
    dtau_dq.data(), dtau_dv.data());
```

> **`rnea_derivatives(model, workspace, derivatives, q, v, a, dtau_dq, dtau_dv)`** — the dense
> analytical Jacobians $\partial\boldsymbol{\tau}/\partial \boldsymbol{q}$ and $\partial\boldsymbol{\tau}/\partial \boldsymbol{v}$ at the given state,
> computed in closed form (not finite-differenced, not autodiff). It needs its own
> `DerivativeWorkspace` scratch object, constructed once and reused like `Workspace`.

## Options

`--robot go2|a1|g1|talos|panda` (default `go2`, floating base), `--frame NAME` (default per robot:
`panda_ee`, `head_link`, `left_sole_link`, or `FL_foot`), `--seed N`.

## Try it

```sh
./articulus_example_01_basics --robot talos --frame left_sole_link
./articulus_example_01_basics --robot panda --seed 7
```

Different robots exercise different joint types and tree structures (`talos`/`g1` have deep humanoid trees,
`panda` adds prismatic and mimic-constrained gripper joints) through the exact same code path.
