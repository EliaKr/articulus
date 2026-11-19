# Python bindings

`articulus` (module `articulus._core`, built with [nanobind](https://github.com/wjakob/nanobind)) exposes the
scalar algorithms and the packed-SIMD batch algorithms to Python with numpy arrays. Models exist in `float64`
(`Model`) and `float32` (`Model32`); every function accepts either and works in the precision of its model.
The CUDA batch backend is available as `articulus.cuda` when a CUDA plugin is installed or the package is
built with CUDA.

## A tour

```python
import numpy as np
import articulus as arti

model = arti.load_urdf("go2.urdf", free_floating_base=True)      # float64; see also arti.parse_urdf(text)
q = arti.random_configuration(model, seed=0)                     # valid configuration, shape (nq,)
v = np.zeros(model.nv); a = np.zeros(model.nv)

tau = arti.rnea(model, q, v, a)                                  # inverse dynamics (gravity from model.gravity)
a2 = arti.aba(model, q, v, tau)                                  # forward dynamics
M = arti.crba(model, q); Minv = arti.inverse_mass_matrix(model, q) # (nv, nv)
dq, dv = arti.rnea_derivatives(model, q, v, a)                   # analytical, (nv, nv) each
ddq, ddv, ddtau, acc = arti.aba_derivatives(model, q, v, tau)

calf = model.body_index("FL_calf"); foot = model.frame_index("FL_foot")   # fixed links merged: the foot is a frame
J = arti.body_jacobian(model, q, calf, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)   # (6, nv)
Jf = arti.frame_jacobian(model, q, foot)                                        # (6, nv), at the frame origin
dJ = arti.frame_jacobian_time_derivative(model, q, v, foot)
com, vcom, acom = arti.center_of_mass(model, q, v, a)            # world frame
Jcom = arti.center_of_mass_jacobian(model, q)                    # (3, nv)
h = arti.nonlinear_effects(model, q, v)                          # rnea(q, v, 0)
g = arti.generalized_gravity(model, q)                           # rnea(q, 0, 0); _jvp and _vjp as well
V, dV = arti.potential_energy_vjp(model, q)                     # dV is g(q); energy_bar=1 scales it
T, dT_dq, dT_dv = arti.kinetic_energy_vjp(model, q, v)          # 1/2 v^T M v, dT_dv = M v
C = arti.coriolis_matrix(model, q, v)                            # (nv, nv), dM/dt - 2C skew-symmetric
hg = arti.centroidal_momentum(model, q, v)                       # 6 values, angular first
hg, dhg = arti.centroidal_momentum_time_variation(model, q, v, a)  # no gravity
Ag = arti.centroidal_map(model, q)                               # (6, nv), angular rows first
Ag, Ig, hg = arti.centroidal_map(model, q, v)                    # with the (6, 6) inertia at the COM
dAg = arti.centroidal_map_time_variation(model, q, v)            # dhg = Ag a + dAg v
C, dC = arti.coriolis_matrix_jvp(model, q, v, dq, dv)           # its tangent along (dq, dv)
q_bar, v_bar = arti.coriolis_matrix_vjp(model, q, v, C_bar)      # C_bar (nv, nv)
q_bar = arti.centroidal_map_vjp(model, q, Ag_bar.T)              # cotangents on (6, nv) maps are (nv, 6)
(Ag, Ig, hg), (dAg, dIg, dhg) = arti.centroidal_map_jvp(model, q, dq, v, dv)   # with v: map, inertia, momentum
q_bar, v_bar = arti.centroidal_map_vjp(model, q, Ag_bar.T, v, inertia_bar=Ig_bar, momentum_bar=hg_bar)
dAg, ddAg = arti.centroidal_map_time_variation_jvp(model, q, v, dq, dv)
q_bar, v_bar = arti.centroidal_map_time_variation_vjp(model, q, v, dAg_bar.T)
poses = arti.forward_kinematics(model, q)                        # (num_bodies, 4, 4)
```

Building a model by hand:

```python
model = arti.Model()
model.add_root()
I = arti.Inertia(1.0, np.array([0.5, 0, 0]), 0.01 * np.eye(3))    # mass, center of mass, inertia about it
T = np.eye(4); T[0, 3] = 1.0                                     # child-to-parent pose at q = 0
upper = model.add_body("upper", 0, arti.Joint.revolute(np.array([0, 0, 1.0])), np.eye(4), I,
                       position_limits=(-2.0, 2.0))
lower = model.add_body("lower", upper, arti.Joint.revolute(np.array([0, 1.0, 0])), T, I)
model.add_frame("tip", lower, T)
follower = model.add_mimic_body("finger", upper, arti.Joint.prismatic(np.array([1.0, 0, 0])), T,
                                source_body=lower, multiplier=0.5, offset=0.0, inertia=I)
```

Joint families: `Joint.revolute`, `continuous`, `prismatic`, `screw`, `cylindrical`, `translation3`, `so2`, `so3`,
`se2`, `se3`, `fixed`. `add_free_floating_base()` adds the universe and an SE(3) base. A mimic joint owns no
coordinates ($n_q$, $n_v$ and every array exclude it); its columns are folded onto its source.

## Conventions

| Topic | Convention |
|---|---|
| Arrays | numpy arrays (`float64` for `Model`, `float32` for `Model32`; other dtypes and strides are converted). Lists are rejected (`TypeError`). |
| Returned arrays | New arrays, or the `out=` buffer when given (it must have the exact dtype, shape and layout, and is returned; a wrong shape raises `ValueError`). |
| Spatial vectors, Jacobian rows | `[angular; linear]`. Spatial accelerations are the derivative of the spatial velocity, not the classical acceleration (the center-of-mass acceleration is the classical one). |
| Poses | `(…, 4, 4)` homogeneous matrices. Inputs may also be `(3, 4)`. |
| Jacobians | $(6,n_v)$ (or $(3,n_v)$), returned Fortran-ordered (the library's native column-major layout). |
| Reference frames | `ReferenceFrame.LOCAL` (target axes and origin), `LOCAL_WORLD_ALIGNED` (world axes, target origin), `WORLD` (world axes and origin). |
| Configuration vs tangent | $q$ has $n_q$ entries (quaternions for SO(3)/SE(3)); $v$, $a$, $\tau$ and every derivative use the tangent, $n_v$ entries. Use `integrate` / `difference`, never $q+\delta q$. |
| External forces | `(num_bodies, 6)`, moment then force, in each body's frame (the universe included). |
| Errors | The C++ library's exceptions: `ValueError` for invalid arguments (e.g. a malformed model), `IndexError` for `std::out_of_range`, `RuntimeError` for state errors (a second root, ...). Sizes of input arrays (`q`, `v`, `external_forces`, a batch's `(robots, dim)`, ...) and frame/body indices are checked only in a build with `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` (`arti.has_runtime_validation`), so the default build adds no per-call cost; `out=` shapes are always checked. |
| Fixed universe | Body $0$ carries no mass in `total_mass`/`center_of_mass`; mass welded to it by fixed joints is not part of the moving robot (merge fixed joints when comparing with other libraries). |

## Workspaces and threads

Every call uses a default workspace that the `Model` creates on first use (and drops whenever the model is
modified). It is **not** thread-safe: give each thread its own `arti.Workspace(model)` and pass it as
`workspace=`. Scalar calls are short and hold the GIL. Passing `out=` (and a `workspace`) avoids allocation in
control loops. This applies to pose and spatial-motion results too: `forward_kinematics`,
`forward_velocities`, and `forward_accelerations` write directly into the supplied contiguous NumPy
array; without `out=`, each result is allocated once as a NumPy array.

**Batch and CUDA calls release the GIL** while the native code runs, so other Python threads (I/O, a GUI, other
batches) keep working. Every `articulus.batch` and `articulus.cuda` function that computes, uploads, downloads or
waits takes a keyword-only `release_gil=True`; pass `release_gil=False` to keep the GIL (for example when calling
with tiny batches, where the release costs more than it saves). Arguments are validated and outputs allocated
before the release. Each `BatchWorkspace` / CUDA `Batch` has a lock, so two threads sharing one are serialized
instead of racing, but the intended use is **one workspace or batch per thread**; a lock never protects arrays
you modify from another thread while a call is running.

## Cached state: Jacobian caches and cached-state queries

Every function above that takes `q` recomputes its kinematics from `q`. When several quantities are needed for
the same state, fill the workspace once and query it: these are the cached-state variants of the C++ API, and they
take the workspace instead of `q` (the model's default workspace is used when `workspace=` is omitted).

```python
ws = arti.Workspace(model)                                   # or omit workspace= to use the model's default one

arti.forward_kinematics(model, q, workspace=ws)              # poses -> ws
arti.compute_jacobians(model, workspace=ws)                  # world-frame column of every joint -> ws (cache)
J_a = arti.body_jacobian(model, body_a, workspace=ws)        # only transforms the support path
J_b = arti.frame_jacobian(model, frame_b, arti.ReferenceFrame.WORLD, workspace=ws)
Jcom = arti.center_of_mass_jacobian(model, workspace=ws)

arti.forward_velocities(model, q, v, workspace=ws)           # poses + velocities -> ws (drops the Jacobian cache)
arti.compute_jacobians_time_derivative(model, workspace=ws)  # joint columns and their time derivatives -> ws
dJ_a = arti.body_jacobian_time_derivative(model, body_a, workspace=ws)
dJ_b = arti.frame_jacobian_time_derivative(model, frame_b, workspace=ws)
dJcom = arti.center_of_mass_jacobian_time_derivative(model, workspace=ws)

arti.compute_jacobians(model, q, workspace=ws)               # the overloads with q compute the poses first
arti.compute_jacobians_time_derivative(model, q, v, workspace=ws)
```

The two `compute_*` functions build caches; the cached-state queries work without them (they then assemble
from the poses and velocities), but with them each query only applies its target-dependent part, which is what
pays off when many targets (every foot of a legged robot) are queried for one state. Rules, as in C++: a query on a
workspace that lacks the state it needs raises `RuntimeError` in a build with runtime validation (the derivatives need velocities, poses alone are not
enough); recomputing the poses, velocities or accelerations invalidates the caches; `Workspace` exposes
`has_body_poses`, `has_body_velocities`, `has_body_accelerations`, `has_jacobians` and `has_jacobian_rates` to inspect
what it holds. `articulus.batch` has the same functions on a `BatchWorkspace`.

## Cost

Measured on the i7-10700K used for the benchmarks (Go2 with a floating base, 18 DoF), one call from Python
without `out=`: `rnea` 1.3 µs, `crba` 1.2 µs, `frame_jacobian` 0.7 µs, `center_of_mass` 0.9 µs, `aba` 3.2 µs. That is the
C++ algorithm plus a fixed cost per call of about 0.4-0.7 µs, so the
scalar calls are worth using for a few robots or for prototyping, and the batch calls are the way to evaluate many: 256
Go2 robots take 88 µs for `rnea` (0.34 µs per robot), 250 µs for `crba` (0.98 µs), 64 µs for `body_jacobian`
(0.25 µs), 47 µs for `center_of_mass` (0.19 µs) and 55 µs for a cached Jacobian derivative (0.22 µs per robot);
forward kinematics is 0.49 µs per robot because the poses are converted to 4x4 matrices. Use the C++ API directly when
the last factor of two matters.

Where the time goes, per call, against the C++ API (same machine, both compiled `-O3 -march=native`, no runtime
validation; Go2, one robot, results written with `out=` and an explicit `workspace=`; the batch rows are per robot for
1024 robots, serial):

| Operation | C++ | Python | Difference |
|---|---|---|---|
| `rnea` | 0.70 µs | 1.12 µs | +0.42 |
| `crba` | 0.84 µs | 1.10 µs | +0.26 |
| `aba` | 2.58 µs | 3.00 µs | +0.42 |
| `frame_jacobian` | 0.25 µs | 0.51 µs | +0.26 |
| `center_of_mass` | 0.35 µs | 1.01 µs | +0.66 |
| batch `rnea` (per robot) | 0.350 µs | 0.339 µs | -3 % |
| batch `aba` | 1.175 µs | 1.171 µs | 0 % |
| batch `crba` | 1.151 µs | 1.164 µs | +1 % |
| batch `frame_jacobian` | 0.285 µs | 0.307 µs | +8 % |

The difference of a scalar call is a constant, not proportional to the algorithm. A bare call costs 0.07 µs, and each
array argument about 0.1 µs: a C-contiguous array of the model's dtype (which is what numpy gives you) is read in place
through the buffer protocol, and only other dtypes, strided views and the like go through nanobind's slower conversion
(which copies them). This is one shared conversion (`FastIn` and its type caster in `python/src/common.hpp`) used by
every scalar, SIMD and CUDA function, and the same fast path reads a writable `out=` buffer. Omitting `out=` costs
another 0.12 µs, the creation of the returned numpy array (through `numpy.empty`; wrapping a C++ buffer cost 0.3 µs). For a batch the fixed cost (about 3 µs per call) is spread
over the robots, so it disappears: the batch algorithms run at the C++ speed.

CUDA, kernels only (RTX 3080, 16384 Go2 robots, one launch as part of 20 back-to-back launches followed by one
synchronization, `download=False`, so no transfers and no allocation), C++ against Python:

| Algorithm | C++ | Python | Per robot |
|---|---|---|---|
| `rnea` | 431 µs | 424 µs | 26 ns |
| `aba` | 1857 µs | 1855 µs | 113 ns |
| `crba` | 627 µs | 625 µs | 38 ns |
| `frame_jacobian` | 132 µs | 131 µs | 8 ns |
| `center_of_mass` | 34.8 µs | 34.9 µs | 2.1 ns |
| `forward_kinematics` | 146 µs | 145 µs | 9 ns |
| `rnea_derivatives` | 4435 µs | 4443 µs | 271 ns |
| `aba_derivatives` | 8751 µs | 8772 µs | 534 ns |

The device time is the same in both languages, as it must be: the kernels are the same code. What differs is the host
cost of issuing a launch, measured with 200 back-to-back launches: about 1.3 µs in C++ and 1.6-1.8 µs from Python
(1.5-1.7 µs with `release_gil=False`), so Python launches cost about 0.4 µs more. That only matters when the kernel itself
takes about that long: at 256 robots `center_of_mass` takes 6.4 µs of device time, still larger than either launch cost.
Releasing the GIL costs about 0.1-0.2 µs per launch.

Including transfers (the first version of this section, which times whole calls with their host allocations, so treat it as
indicative), 4096 Go2 robots from Python take 151 µs for `rnea` on the device (37 ns per robot) and 363 µs when the
result is downloaded (89 ns per robot), 722 µs for `aba` with the download, 2.6 ms for `crba` with the download (the
download of 324 matrix entries per robot dominates), and 347 µs to upload `q`, `v` and `a`. Transfers therefore
matter more than the kernels: upload once, chain algorithms with `download=False`, and download only what you need.

## Layout of the bindings

`python/src/` holds the nanobind sources (`viz.cpp` is the optional viewer module `_viz`; `cuda.cpp` is the optional
`articulus._cuda` extension described above): `common.hpp` (the model wrapper, array helpers and `out=` handling),
`model.cpp` (joints, inertia, `Model`, `Workspace`), `urdf.cpp`, `scalar.cpp` (the scalar algorithms, instantiated for
both precisions by one template), `simd.cpp` (`articulus.batch`) and `manifold.cpp` (`articulus.manifold`, the
model-free SE(3) pose algebra behind `articulus.torch`). To expose a new algorithm, add it to
`bind_precision<T>` in `scalar.cpp` (and `bind_batch_precision<T>` in `simd.cpp`, and `bind_cuda_precision<T>` in
`cuda.cpp` when the algorithm has a CUDA backend), then add a test that checks an
identity or a finite difference in `python/tests`. The type stubs `_core.pyi` are generated at build time (nanobind
does not currently generate stubs for a submodule's own members, so `batch`'s and `manifold`'s functions are
untyped there, same as today).
