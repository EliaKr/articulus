# 01 — basics

A tour of the scalar API in the order a new user would reach for it: load a model, run kinematics,
Jacobians, center of mass, and the three dynamics algorithms, cross-checking each against an
identity or a finite difference instead of a precomputed number. Snippets below are C++; the Python
port (`examples/python/01_basics.py`) is a line-for-line translation.

## Walkthrough

Load a URDF with a synthesized floating base (fixed links merged into frames, mimic joints
enforced):

```cpp
Robot robot = load_robot(name, true);
const Model<double>& model = robot.model;
const int nq = model.nq(), nv = model.nv();
```

A random valid state. `random_configuration` is the one draw that is bit-for-bit identical between
the C++ and Python ports for the same seed; `v`/`a` come from each language's own RNG:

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

Forward kinematics fills body *and* frame poses in one pass:

```cpp
const int frame = model.frame_index(frame_name);
std::vector<SE3<double>> body_poses(model.num_bodies()), frame_poses(model.num_frames());
forward_frame_kinematics(model, workspace, q.data(), body_poses.data(), frame_poses.data());
```

The three dynamics algorithms, cross-checked against each other: `crba` gives the dense mass matrix,
`rnea` at `(q, v, a)` and at `(q, v, 0)` gives `tau` and the pure bias term `h = tau - M a`:

```cpp
Vec M(nv * nv), Minv(nv * nv), bias(nv), rebuilt(nv), a_forward(nv);
crba(model, workspace, q.data(), M.data());
crba_derivatives(model, workspace, q.data(), Minv.data());
rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
const Vec zero(nv, 0.0);
rnea(model, workspace, q.data(), v.data(), zero.data(), bias.data());   // gravity + Coriolis
```

`tau` is rebuilt as `M @ a + bias` and compared against the `tau` RNEA returned directly — the same
quantity, two different ways of getting there. `aba` is then checked as the exact inverse: feeding
its own `tau` back in must reproduce the original `a`:

```cpp
aba(model, workspace, q.data(), v.data(), tau.data(), a_forward.data());
```

`crba`'s `M` and `crba_derivatives`'s `Minv` are checked against each other too (`M @ Minv = I`, not
shown here — see the source).

The frame Jacobian (`LocalWorldAligned`: world axes at the frame origin, so `J @ v` is the frame
origin's world-frame velocity) against a finite difference of the kinematics themselves:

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

`J @ v` is compared to `(fp - fm) / (2h)`. The Jacobian *time derivative* is checked the same way, one
level up: `frame_jacobian_time_derivative` against a finite difference of `frame_jacobian` itself at
`q_plus`/`q_minus`.

Center of mass with velocity, checked against the COM Jacobian:

```cpp
Vec3<double> com, vcom, acom;
center_of_mass(model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
Vec Jcom(3 * nv);
center_of_mass_jacobian(model, workspace, q.data(), Jcom.data());
```

Finally, one column of the dense analytical derivative `dtau_dv`, checked against a central
difference of `rnea` in velocity — a preview of what examples 12-14 do at length for the rest of the
derivative API:

```cpp
DerivativeWorkspace<double> derivatives(model);
Vec dtau_dq(nv * nv), dtau_dv(nv * nv);
rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
    dtau_dq.data(), dtau_dv.data());
```

## Options

`--robot go2|a1|g1|talos|panda` (default `go2`, floating base), `--frame NAME` (default per robot:
`panda_ee`, `head_link`, `left_sole_link`, or `FL_foot`), `--seed N`.

## Try it

```sh
./articulus_example_01_basics --robot talos --frame left_sole_link
./articulus_example_01_basics --robot panda --seed 7
```

Different robots exercise different joint types (talos/g1 have many revolute joints and a deep tree;
panda is fixed-base) through the exact same code path.
