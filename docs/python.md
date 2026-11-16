# Python bindings

`articulus` (module `articulus._core`, built with [nanobind](https://github.com/wjakob/nanobind)) exposes the
scalar algorithms and the packed-SIMD batch algorithms to Python with numpy arrays. Models exist in `float64`
(`Model`) and `float32` (`Model32`); every function accepts either and works in the precision of its model.
The CUDA batch backend is available as `articulus.cuda` when a CUDA plugin is installed or the package is
built with CUDA.

## Installing and building

Wheels on PyPI (Linux x86-64 with AVX2, CPython 3.10-3.14):

```sh
pip install articulus             # CPU: scalar and packed-SIMD batch algorithms
pip install articulus[cuda13]     # + articulus.cuda, CUDA 13 (NVIDIA driver 580 or newer)
pip install articulus[cuda12]     # + articulus.cuda, CUDA 12 (NVIDIA driver 525 or newer)
```

The CUDA plugins carry native code for Ampere, Ada, Hopper and Blackwell GPUs (compute capability 8.0 and
newer) and need no CUDA toolkit; older GPUs need a source build with `ARTICULUS_BUILD_CUDA=ON`.

From source:

```sh
pip install .                       # scikit-build-core; fetches TinyXML2 and SLEEF when they are missing
pip install . -Ccmake.define.ARTICULUS_DEPENDENCY_MODE=PREBUILT \
              -Ccmake.define.ARTICULUS_PREBUILT_PREFIX=/path/to/prefix     # offline, prebuilt static libraries
```

For development, configure the repository with `-DARTICULUS_BUILD_PYTHON=ON` (it forces position-independent
code), build the `_core` target (and `_core_stub` for the type stubs), and run the tests against the build tree:

```sh
cmake -S . -B build-python -DCMAKE_BUILD_TYPE=Release -DARTICULUS_BUILD_PYTHON=ON -DARTICULUS_BUILD_TESTS=OFF
cmake --build build-python --target _core -j
PYTHONPATH=build-python/python python -m pytest python/tests
```

With CUDA available, add `-DARTICULUS_BUILD_CUDA=ON` (or `-Ccmake.define.ARTICULUS_BUILD_CUDA=ON` for pip) to also build
the `articulus._cuda` extension; without it, `articulus.cuda` comes from the plugin package `articulus_cuda13`
or `articulus_cuda12` (the newer one when both are installed), and is `None` when neither is.

The package files are copied next to the extension at configure time, so re-run CMake after editing
`python/articulus/*.py`.

Core numerical bindings generally follow the C++ API: array sizes, shapes, body and frame indices and workspace/model
pairing are the caller's responsibility, and a wrong one is undefined behaviour, as it is in C++ (an array too short
for the model is read out of bounds). The optional viewer binding is different where browser protocol safety requires
it: it validates its own pose and geometry inputs and raises `ValueError` for malformed shapes, non-finite values and
invalid dimensions. For all bindings, numpy arrays of the model's dtype are accepted (other dtypes are converted,
lists are rejected with `TypeError`), and C++ library errors are mapped to exceptions. The library's optional runtime
validation follows the project option
`ARTICULUS_ENABLE_RUNTIME_VALIDATION`, off by default as in C++ builds; turn it on for debugging with
`-Ccmake.define.ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` (pip) or `-DARTICULUS_ENABLE_RUNTIME_VALIDATION=ON`
(CMake). It then catches, among others, a workspace of another model, non-finite parameters, an uncomputed cached
state (`RuntimeError`) and a non-positive ABA inertia; `arti.has_runtime_validation` tells which build you have (the
tests that need it are skipped without it). It does not make undersized arrays safe: the library only receives
pointers.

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
| Returned arrays | New arrays, or the `out=` buffer when given (it must have the exact dtype, shape and layout, and is returned). |
| Spatial vectors, Jacobian rows | `[angular; linear]`. Spatial accelerations are the derivative of the spatial velocity, not the classical acceleration (the center-of-mass acceleration is the classical one). |
| Poses | `(…, 4, 4)` homogeneous matrices. Inputs may also be `(3, 4)`. |
| Jacobians | $(6,n_v)$ (or $(3,n_v)$), returned Fortran-ordered (the library's native column-major layout). |
| Reference frames | `ReferenceFrame.LOCAL` (target axes and origin), `LOCAL_WORLD_ALIGNED` (world axes, target origin), `WORLD` (world axes and origin). |
| Configuration vs tangent | $q$ has $n_q$ entries (quaternions for SO(3)/SE(3)); $v$, $a$, $\tau$ and every derivative use the tangent, $n_v$ entries. Use `integrate` / `difference`, never $q+\delta q$. |
| External forces | `(num_bodies, 6)`, moment then force, in each body's frame (the universe included). |
| Errors | The C++ library's exceptions: `ValueError` for invalid arguments (e.g. a malformed model), `IndexError` for `std::out_of_range`, `RuntimeError` for state errors (a second root, ...). Sizes and indices of the arrays passed to algorithms are not checked (see above). |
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

## Batches (packed SIMD)

```python
import articulus.batch as batch

ws = batch.BatchWorkspace(model, batch_size=256, threads=4)      # threads: 1 = serial, 0 = hardware concurrency
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(256)], axis=1)   # (nq, batch)
tau = batch.rnea(ws, Q, V, A)                                     # (nv, batch)
M = batch.crba(ws, Q)                                             # (nv, nv, batch)
J = batch.frame_jacobian(ws, Q, foot)                             # (6, nv, batch)
```

**The batch is the last axis.** State arrays are `(dim, batch)`: `q` is `(nq, batch)`, `v`, `a` and `tau` are
`(nv, batch)`. That is the library's own layout (coordinate-major, robot-fastest, so that one SIMD pack holds one
coordinate of several robots), which makes the arrays C-contiguous and lets the bindings read inputs in place and
return outputs as zero-copy views of freshly allocated buffers (each call returns a new array), with no packing or unpacking.
Use `Q = np.stack(qs, axis=1)` to build a batch, and `Q[:, i]` for robot `i`. (`articulus.torch` takes robot-major
`(batch, dim)` tensors instead, and its dynamics ops read them in place.)
An array in another layout, such as a transposed `(batch, nq)` one, is a strided view: it is converted with a copy,
and the shape is not checked (the batch is the last axis).

External-force arrays use the same component-major, batch-last convention as the state arrays:
`(num_bodies, 6, batch)`. Their flat storage is
`external_forces[(body * 6 + component) * batch + robot]`, so a C-contiguous NumPy array is passed
to the SIMD kernels zero-copy. As with all inputs, a different dtype or layout is converted by the
array caster.

Outputs follow the same rule: matrices are `(n, n, batch)`, Jacobians `(rows, cols, batch)` (strided views),
poses `(num_bodies, 4, 4, batch)` (converted from the library's pose structs, so this one is a copy), spatial
motions `(num_bodies, 6, batch)`, center of mass `(3, batch)`. External forces are inputs in the
`(num_bodies, 6, batch)` layout described above.
Available: `forward_kinematics`, `forward_velocities`, `forward_accelerations`, `body_jacobian`, `frame_jacobian`, the
two `*_time_derivative`, `center_of_mass`, `center_of_mass_jacobian` (+ its derivative), the cached-state
functions above, `nonlinear_effects`, `generalized_gravity`, `potential_energy` and `kinetic_energy` (energies are
`(batch,)`), `coriolis_matrix`, `centroidal_map`, `centroidal_map_time_variation`,
`centroidal_dynamics_derivatives`, their matrix-free products as in the C++ API (`coriolis_matvec`,
`centroidal_momentum`, `centroidal_map_transpose_matvec`, ... with their `_jvp` and `_vjp`; 6-vectors are `(6, batch)`), `rnea`, `aba`, `crba`, `inverse_mass_matrix`, `rnea_derivatives`, `aba_derivatives`, `integrate`,
`difference`, `interpolate` (each with `_jvp`, `_vjp` and `_derivatives`, see "Configuration derivatives" below),
`distance`, `random_configuration`, `is_configuration_valid` (`rnea`, `aba` and the derivatives accept
`external_forces`). `BatchWorkspace32` is the float32 version.

### Configuration derivatives

`integrate`, `difference` and `interpolate` have JVPs, VJPs and dense Jacobians on the scalar module and on
`articulus.batch`, with tangents and cotangents of a configuration in the layout of `v` (`nv` entries per robot):

```python
q_next, dq_next = arti.integrate_jvp(model, q, v, dt, dq, dv)
q_bar, v_bar = arti.integrate_vjp(model, q, v, dt, q_next_bar)
r, dr = arti.difference_jvp(model, q0, q1, dq0, dq1)
q0_bar, q1_bar = arti.difference_vjp(model, q0, q1, r_bar)
q, dq = arti.interpolate_jvp(model, q0, q1, alpha, dq0, dq1, dalpha)
q0_bar, q1_bar, alpha_bar = arti.interpolate_vjp(model, q0, q1, alpha, q_bar)
dr_dq0, dr_dq1 = arti.difference_derivatives(model, q0, q1)          # (nv, nv) each, block-diagonal
dq_dq, dq_dv = arti.integrate_derivatives(model, q, v, dt)
dq_dq0, dq_dq1, dq_dalpha = arti.interpolate_derivatives(model, q0, q1, alpha)

q_next, dq_next = arti.batch.integrate_jvp(workspace, q, v, dt, dq, dv)   # (nq, batch), (nv, batch)
```

The batch versions take `(dims, batch)` arrays, `dt` and `alpha` shared by the batch, and return `alpha_bar` per robot
and the Jacobians as `(nv, nv, batch)`. On CUDA they are `integrate_cuda`, `difference_cuda`, `interpolate_cuda` and
their `_jvp_cuda`, `_vjp_cuda` and `_derivatives_cuda` forms on `(batch, dims)` tensors (see "Tensors in, tensors
out" below). `difference` is discontinuous where a joint's relative rotation reaches $\pi$; the derivatives there are
those of the branch returned. For autograd, use `at.integrate`, `at.difference` and `at.interpolate` (below).

## CUDA batches

```python
import articulus as arti
cu = arti.cuda                                                     # None when built without CUDA
assert cu is not None and cu.is_available()

device = cu.DeviceModel(model)                                     # copies the model to the GPU (a snapshot)
batch = cu.Batch(device, model, batch_size=4096)                   # DeviceModel32 / Batch32 for float32 models
batch.upload(q=Q, v=V, a=A)                                        # (nq, batch), (nv, batch): host -> device

tau = cu.rnea(batch)                                               # runs on the GPU, downloads (nv, batch)
batch.upload(tau=tau)
a = cu.aba(batch)
M = cu.crba(batch)                                                 # (nv, nv, batch)
com, vcom, acom = cu.center_of_mass(batch, velocity=True, acceleration=True)   # (3, batch) each
J = cu.body_jacobian(batch, body, arti.ReferenceFrame.WORLD)       # (6, nv, batch)

# keep results on the device between steps: download=False, then fetch what you need
cu.rnea(batch, download=False)
cu.crba(batch, download=False)
tau, M = batch.download_tau(), batch.download_mass_matrix()
```

The arrays follow the same conventions as `articulus.batch` (the batch is the last axis, which is also the device
layout; matrices `(n, n, batch)`, Jacobians `(rows, cols, batch)`, poses `(num_bodies, 4, 4, batch)`, motions
`(num_bodies, 6, batch)`). The functions are `forward_kinematics`, `forward_velocities`, `forward_accelerations`,
`body_jacobian`, `frame_jacobian`, the two `*_time_derivative`, `center_of_mass`, `center_of_mass_jacobian` (+ its
derivative), `rnea`, `aba`, `crba`, `inverse_mass_matrix`, `rnea_derivatives` and `aba_derivatives`. The nonlinear
effects, Coriolis, centroidal and configuration (`integrate_cuda`, `difference_cuda`, `interpolate_cuda` and their
derivatives) functions are `*_cuda`, on tensors: they read what `upload_cuda`,
`upload_tangents_cuda` and `upload_cotangents_cuda` hold (`x` in `a`, `dx` in `da`, `y_bar` in `tau_bar`). The Jacobian
caches are `compute_jacobians` and `compute_jacobians_time_derivative`: they cache every joint column (and its rate)
on the device, and later Jacobian calls on the same state reuse them; like the C++ API, a call reuses the poses and
velocities the batch already holds and recomputes them from `q`, `v` after an upload.

**Tensors in, tensors out.** Every compute function also has a `*_cuda` form on CUDA PyTorch tensors that never goes
through the host: `batch.upload_cuda(q=, v=, a=, tau=)` takes `(batch, dims)` tensors, and the call returns fresh
`(batch, dims)` tensors, enqueued on `stream=` (PyTorch's `torch.cuda.current_stream().cuda_stream` to order them with
PyTorch's own work). That includes the dense ones: `crba_cuda`, `inverse_mass_matrix_cuda`, `rnea_derivatives_cuda`
(`dtau/dq`, `dtau/dv`), `aba_derivatives_cuda` (`da/dq`, `da/dv`, `da/dtau`, `a`), each matrix `(batch, nv * nv)`
row-major per robot, and `frame_`/`body_`/`center_of_mass_jacobian_time_derivative_cuda` and `contact_jacobian_cuda`,
`(batch, nv * rows)` with columns contiguous, and the body states: `forward_kinematics_cuda`, `(batch, num_bodies *
12)`, each body's rotation row-major then its translation, and `forward_velocities_cuda`/`forward_accelerations_cuda`
with `reference=`, `(batch, num_bodies * 6)`, angular first. `frame_jacobian_cuda` and `body_jacobian_cuda` take
`reference=` too (`(batch, nv * 6)` with columns contiguous), and their tangents along the uploaded `dq` are separate
functions, as everywhere: `frame_jacobian_jvp_cuda` and `body_jacobian_jvp_cuda` return `(J, dJ)` of the LOCAL
Jacobian, and every `*_jvp_cuda` returns the primal with its tangent. `centroidal_map_cuda(batch, velocity=True)`
returns `(map, inertia, momentum)` as `centroidal_map(q, v)` does, and `center_of_mass_cuda(batch, velocity=True, acceleration=True)` returns the velocity and
acceleration of the uploaded `v` and `a` as well. Every `*_cuda` call takes `out=`: a tensor for a call with one output, or
a tuple with an entry per output (`None` for one it should allocate), each a contiguous CUDA tensor of the batch's
device and dtype with `batch * dims` values and the batch first, so `(batch, nv, nv)` serves a matrix. The call writes
into it and returns it:

```python
f64 = dict(dtype=torch.float64, device="cuda")              # a Batch32 takes float32 tensors
dq, dv, dtau = (torch.empty(4096, nv, nv, **f64) for _ in range(3))
a = torch.empty(4096, nv, **f64)
batch.upload_cuda(q=q, v=v, tau=tau)
cu.aba_derivatives_cuda(batch, out=(dq, dv, dtau, a))      # nothing allocated: writes into the four tensors
```

A batch allocates its device arrays once, when it is built or at a call's first use of them, and never again: the
per-robot parameter uploads stage through one buffer, the calls' scratch (the transposes between the batch's and
PyTorch's layouts, the host calls' device results) is kept per batch, and with `out=` a `*_cuda` call allocates nothing
at all, which also lets a loop of them be captured in a CUDA graph. The scratch is the batch's, like its state, so a
batch serves one stream at a time. A contact set's arrays are kept when the set changes and grow only for a set larger
than any the batch has held; `batch.upload_contacts(contacts, reallocate=True)` frees them and allocates them for this
set, to give back what a larger earlier one took.

The state lives on the device. `batch.upload(q=, v=, a=, tau=)` transfers the arrays given (the others keep their
last values, zero at first; uploading `q`, `v` or `a` invalidates every computed result), and
`upload_external_forces((num_bodies, 6, batch))` / `clear_external_forces()` set the body wrenches used by `rnea`, `aba`
and the forward dynamics. Algorithms are asynchronous; `download=True` (the default) synchronizes and returns the result,
`download=False` returns `None` and leaves it on the device for the `batch.download_*` methods
(`download_tau`, `download_accelerations`, `download_mass_matrix`, `download_jacobian`, `download_body_poses`, the
center-of-mass ones, ...), and `cu.synchronize()` waits explicitly. Fetching a result that was not computed, or was
invalidated by an upload, raises `RuntimeError`. Body and frame indices are not checked.

`DeviceModel` is a snapshot of the model at construction. `Batch(..., threads_per_block=0)` chooses the block size by
occupancy (`0`) or uses the given one. `cu.device_count()` and `cu.is_available()` report the devices. Not exposed yet:
the configuration operations (`integrate`, `random_configuration`, ...) and frame-level motion downloads. `Model` does
not change once it is in use: `model.gravity` is read-only, and `model.with_gravity(g)`, `with_inertia(body, inertia)`
and `with_inertias(inertias)` return a new model.

### Armature, damping and friction

These are off by default. `model.with_armature(armature)`, `model.with_damping(damping)` and
`model.with_friction(friction, velocity_scale)` return a model that applies them to every robot, with no per-robot
memory; each takes `nv` values, and `velocity_scale` is one number or `nv`. Inverse dynamics is then

```text
tau = M(q) a + C(q, v) + g(q) + armature a + damping v + friction v / sqrt(v^2 + velocity_scale^2)
```

and everything else follows from it, including every derivative. A smaller `velocity_scale` is closer to true Coulomb
friction but stiffer: the largest slope is `friction / velocity_scale`. `model.with_joint_info_dynamics(velocity_scale)`
applies the damping and friction of a URDF's `<dynamics>` tags, which are otherwise only descriptive.

For values per robot, `BatchWorkspace` and `cu.Batch` have `upload_armature(armature)`, `upload_damping(damping)` and
`upload_friction(friction, velocity_scale)`, each array `(nv, batch)`, with the same `robots=` and
`clear_parameter_overrides()` as the uploads below.

### Different parameters per robot

`BatchWorkspace` and `cu.Batch` can give each robot its own inertias and gravity, without changing the model. The
arrays have the batch as their last axis:

```python
masses = np.array([model.inertia(body).mass for body in range(model.num_bodies)])
mass = masses[:, None] * rng.uniform(0.8, 1.2, (model.num_bodies, batch_size))       # (num_bodies, batch)
com = ...                                                                            # (num_bodies, 3, batch)
inertia_com = ...                                                                    # (num_bodies, 3, 3, batch)

ws.upload_inertias(mass, com, inertia_com)
ws.upload_gravity(gravity)                                                           # (3, batch)

# Reset some robots: the batch axis is then len(robots), and the others keep their values.
ws.upload_gravity(gravity[:, robots], robots=robots)

ws.clear_parameter_overrides()                                                       # back to the model's values
```

Uploads check their shapes and values: masses must not be negative, inertias must be symmetric, everything must be
finite, and `robots` must be in the batch and must not repeat. `inertia_com` is about the center of mass. The first
upload allocates (`ws.parameter_override_bytes` reports how much), and the derived values are computed on the host,
so these uploads belong in resets rather than every step. On CUDA they wait for the device on every stream, and a
partial upload sends its changed values in one transfer. A `cu.Batch` also takes them from CUDA tensors, batch first,
on the device: `upload_inertias_cuda(mass, com, inertia_com)` ((count, num_bodies), (count, num_bodies * 3),
(count, num_bodies * 9)), `upload_gravity_cuda` ((count, 3)), `upload_armature_cuda`, `upload_damping_cuda` and
`upload_friction_cuda` ((count, nv)), each with `robots=` a CUDA int32 tensor (all robots when omitted) and `stream=`.
They are enqueued on the stream with no host transfer and no synchronization, and their values are not checked.

`arti.manifold`'s pose algebra (below) also has a raw CUDA counterpart, independent of `Batch`/`DeviceModel` and of
`articulus.torch` -- one free function per primal/JVP/VJP, same names as the CPU ones plus a `_cuda` suffix
(`se3_exp_cuda`, `se3_exp_jvp_cuda`, `se3_exp_vjp_cuda`, `se3_gram_schmidt_cuda` + its jvp/vjp, and the `so3_`/`se2_`
equivalents -- 18 functions total, float32 and float64 each). Each takes CUDA tensors directly (no `Batch` object) and
returns a CUDA tensor on that same device, with the same `(batch, dims)` shapes as the table in "Differentiable SE(3)
poses" below:

```python
value = cu.se3_exp_cuda(xi)                         # xi: CUDA (batch, 6) -> CUDA (batch, 7)
cotangent = cu.se3_exp_vjp_cuda(xi, tau_bar)        # (batch, 6), (batch, 6) cotangent -> (batch, 6) cotangent
```

`stream=` (default `0`, the default stream) takes a raw CUDA stream handle as an integer (e.g.
`torch.cuda.current_stream().cuda_stream`) -- the same convention as the dynamics ops' own `stream=`. This is exactly
what `articulus.torch`'s `SE3`/`SO3`/`SE2` dispatch to when every input is already CUDA (see "Differentiable SE(3)
poses" and its "CUDA" note); it takes and returns plain `torch.Tensor`s (no autograd wiring of its own), so calling
it directly only makes sense when you don't need PyTorch's autograd, e.g. because you already have `dxi`/`tau_bar`
some other way.

## Contacts

A `ContactSet` lists contacts at frames, each a point force (3 values) or a wrench (6, torque first), in `LOCAL`,
`LOCAL_WORLD_ALIGNED` (the default) or `WORLD` coordinates. The dynamics take it with `contacts=` and the forces with
`contact_forces=`, those the environment applies, so `rnea` returns `M a + h - Jc^T lambda`:

```python
K, R = arti.ContactKind, arti.ReferenceFrame
contacts = arti.ContactSet(model, [("left_foot", K.POINT), ("right_foot", K.POINT), ("hand", K.WRENCH, R.LOCAL)])
lam = np.zeros(contacts.force_dimension)                     # the contacts' values in order (contacts.offsets)

tau = arti.rnea(model, q, v, a, contacts=contacts, contact_forces=lam)
a = arti.aba(model, q, v, tau, contacts=contacts, contact_forces=lam)
tau, q_bar, v_bar, a_bar, lam_bar = arti.rnea_vjp(model, q, v, a, tau_bar, contacts=contacts, contact_forces=lam)
Jc = arti.contact_jacobian(model, contacts, q)               # (force_dimension, nv)
y = arti.contact_jacobian_transpose_matvec(model, contacts, q, lam)   # Jc^T lambda, without Jc
r = arti.contact_acceleration(model, contacts, q, v, a)      # the contact residual
```

Every RNEA and ABA function takes them, with their derivatives and `nonlinear_effects`; the JVPs also take
`contact_force_tangents=`, and the VJPs return `lam_bar` last when given contacts. Omitted forces are zero. The residual
is the classical acceleration of each point contact and the time derivative of each wrench contact's twist, in their
coordinates; it is `Jc a + dJc v` except for a point contact in `LOCAL` axes, which adds `w x (Jc v)`, zero at rest.
`ContactSet32` goes with a `Model32`.

`arti.batch` takes the same keywords and functions, with forces of shape `(force_dimension, batch)`. On CUDA the set
and forces are batch state, as the external forces are:

```python
b.upload_contacts(contacts)
b.upload_contact_forces(lam_batch)                            # (force_dimension, batch)
tau = cu.rnea(b)                                              # includes the contacts
cu.rnea_vjp(b); lam_bar = b.download_contact_force_bar()
r = cu.contact_acceleration(b)
b.clear_contacts()
```

## Constrained dynamics

`constrained_aba` solves the forward dynamics under a contact set, the accelerations and the forces together
(`M a + h - Jc^T lambda = tau` with `contact_acceleration` zero), and returns a `ConstraintResult` last:

```python
S = arti.ConstraintSolver
a, lam, result = arti.constrained_aba(model, contacts, q, v, tau)        # result.iterations, result.residual
settings = arti.ConstraintSettings(solver=S.DIRECT, Kp=100.0, Kd=20.0)   # mu, tolerance, mu_min: None = defaults
a, lam, _ = arti.constrained_aba(model, contacts, q, v, tau, settings=settings, references=refs)
# refs: 7 values per contact, a unit quaternion (w, x, y, z) and a position, as a free-flyer configuration

a, lam, da, dlam, _ = arti.constrained_aba_jvp(model, contacts, q, v, tau, dq, dv, dtau)
a, lam, q_bar, v_bar, tau_bar, _ = arti.constrained_aba_vjp(model, contacts, q, v, tau, a_bar, lambda_bar=lam_bar)
da_dq, da_dv, da_dtau, dl_dq, dl_dv, dl_dtau, a, lam, _ = arti.constrained_aba_derivatives(model, contacts, q, v, tau)
v_plus, impulse, _ = arti.impulse_dynamics(model, contacts, q, v, restitution=0.2)   # also _jvp, _vjp, _derivatives
G = arti.delassus(model, contacts, q, damping=1e-6)                      # (force_dimension, force_dimension)

a, lam, result = arti.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam)   # warm start, e.g. last step's
```

`ConstraintSettings` is one class for `Model` and `Model32`: `mu`, `tolerance` and `mu_min` left as `None` take the
precision's defaults (float64 `1e-4`, `1e-10`, `1e-9`; float32 `1e-3`, `1e-5`, `1e-5`). A residual above the tolerance
means the solve did not converge, and its derivatives are those of the last iterate. `arti.batch` has the same
functions with `(dim, batch)` arrays, references `(7 * contacts, batch)` and dense outputs `(rows, nv, batch)`; its
result is the largest over the batch. On CUDA, `cu.constrained_aba_cuda(b, settings=..., references=...)` and the other
`*_cuda` functions take and return CUDA `(batch, dim)` tensors on the batch's attached set and state, the dense outputs
`(batch, rows * nv)`; `b.download_constraint_status()` gives each robot's refinements and residual. `lambda_guess=`
(`impulse_guess=` for the impulses), in the shape of the forces, warm-starts the recursive solver of `constrained_aba`,
`impulse_dynamics` and their `_jvp` and `_vjp`, on every backend; the direct solver ignores it.

`arti.batch.step` and `constrained_step` advance the batch by one semi-implicit Euler step, `v' = v + dt a` and
`q' = integrate(q, v', dt)` with `a` from `aba` or `constrained_aba`, with their `_jvp` and `_vjp` (see "Semi-implicit
Euler steps" in [usage.md](usage.md)):

```python
q_next, v_next = B.step(ws, q, v, tau, dt, external_forces=w_body, contacts=contacts, contact_forces=f)  # optional
q_next, v_next, dq_next, dv_next = B.step_jvp(ws, q, v, tau, dq, dv, dtau, dt)
q_bar, v_bar, tau_bar = B.step_vjp(ws, q, v, tau, dt, v_next, q_next_bar=qb, v_next_bar=vb)  # [, f_bar] with forces
q_next, v_next, lam, result = B.constrained_step(ws, contacts, q, v, tau, dt, settings=settings,
                                                 external_forces=w_body,                    # body wrenches
                                                 applied=wrenches, applied_forces=w)        # tau + J_a^T w
```

`external_forces` are body-local wrenches, `(num_bodies, 6, batch)` in both layouts, as for `aba`; the constrained
dynamics (`constrained_aba`, its `_jvp`, `_vjp` and `_derivatives`, on every surface) take them too. Their cotangent is
not returned: it is `J_i(q) tau_bar` per body, the bodies' local velocities at `v = tau_bar` (`forward_velocities`).

`q_next_bar` and `q_bar` are in the tangent layout of `v`. On CUDA, `cu.step_cuda(b, dt)`, `step_jvp_cuda`,
`step_vjp_cuda(b, dt, v_next, q_next_bar=..., v_next_bar=...)` and the `constrained_step*_cuda` functions take the
uploaded state (and the batch's contact set) and return CUDA `(batch, dim)` tensors, with `out=`; body wrenches are the
batch's uploaded ones (`upload_external_forces_cuda(forces, tangents)`, `(batch, num_bodies * 6)` tensors, `None`
clears them), and applied forces go into the uploaded `tau` (`contact_jacobian_transpose_matvec_cuda` on a batch
holding their set).

> [!TIP]
> **Pick `S.DIRECT` for the dense `_derivatives`.** They factor the constraint matrix whatever the solver (one solve per
> column), and with the direct solver the primal comes from those factors too. With the default recursive solver the
> iterative solve runs first, so that the primal matches `constrained_aba` or `impulse_dynamics` exactly, which costs
> one extra solve. For one direction, `_jvp`, `_vjp` and `articulus.torch` are much cheaper than a dense matrix, with
> either solver.

> [!WARNING]
> **Redundant contacts.** When the contacts are redundant (for example four foot wrenches on flat ground, or a wrench
> and a point on the same frame) the accelerations are unique and the forces are not.
>
> - **Forces:** both solvers return the forces of **least norm in the contacts' frames** (for `WORLD` wrenches this is
>   not the least-norm `lam` in their coordinates). With `lambda_guess` the recursive solver returns those **nearest the
>   guess** instead.
> - **Gradients:** the tangents of `lam` are the least-norm solution of the linearized system, and the VJPs (and
>   `backward` in `articulus.torch`) **project the cotangent of `lam`** onto what can change the least-norm forces. The
>   accelerations' derivatives are exact.
> - **Accuracy:** the forces' error is about `tolerance` over the Delassus matrix's smallest nonzero eigenvalue; float32
>   resolves condition numbers well below `1e5` only, and does not converge at a kinematic singularity (check
>   `result.residual`).
> - **Finite differences:** the recursive solver's values carry a roundoff of about `epsilon / mu` of their size, which
>   central differences divide by their step. `gradcheck` of it needs `mu=1e-2` (and a step around `1e-5`); the
>   analytic gradients do not depend on it.

## PyTorch quick start

`articulus.torch` (`import articulus.torch as at`) needs PyTorch installed separately
(`pip install torch`) -- it is not a dependency of `articulus` itself, and the rest of the
package works without it. The fastest path from zero to a gradient, for a fixed-base robot (no
`so3`/`se2`/`se3` joint, so `q` is a plain tensor -- see "Differentiable dynamics" below for a
floating base):

```python
import numpy as np
import torch
import articulus as arti
import articulus.torch as at

model = arti.load_urdf("panda.urdf")                             # nq == nv == 8, fixed base
nv = model.nv
batch = 4

q = torch.tensor(np.tile(arti.random_configuration(model, seed=0), (batch, 1)),
                 dtype=torch.float64, requires_grad=True)
v = torch.zeros(batch, nv, dtype=torch.float64)
tau = torch.zeros(batch, nv, dtype=torch.float64, requires_grad=True)

a = at.aba(model, q, v, tau)      # forward dynamics, (batch, nv), differentiable in q/v/tau
loss = a.square().sum()
loss.backward()                   # q.grad, tau.grad: ordinary PyTorch
```

What to expect: `a` is a plain `torch.Tensor`, indistinguishable from any other PyTorch op's
output, so it composes with `torch.optim`, `nn.Module`, an unrolled rollout, etc. like anything
else (example 16 trains a small policy this way). Calling `at.aba`/`at.rnea`/etc. repeatedly
(e.g. once per training step) is the expected usage, not an anti-pattern -- the underlying
`BatchWorkspace` is created once and cached per `(model, batch size, threads)`, not rebuilt on
every call. The cache does not keep a model alive: once nothing else holds a model, its cached
workspaces (CPU and CUDA, and the CUDA batches of its contact sets) are released at the next call
that needs a new one, so a process that loads one model after another, one per experiment, does
not accumulate them.

With a CUDA build and a CUDA-enabled PyTorch, the exact same code runs on the GPU by passing
CUDA tensors instead of CPU ones -- same function, same shapes, nothing else changes:

```python
a = at.aba(model, q.cuda(), v.cuda(), tau.cuda())    # identical call, now GPU-resident end to end
```

If `model` has a floating base or any `so3`/`se2`/`se3` joint, a plain tensor is the wrong
*shape* for `q`'s own gradient (a quaternion has four numbers but only a three-dimensional
angular tangent) -- `at.Configuration` is the wrapper that supplies the right one; see
"Differentiable dynamics" below. If a script creates a `Model`/`Workspace`/`Batch` at module
scope and prints `nanobind: leaked ... instances!` on exit, that is not a real leak -- see the
note under "Differentiable dynamics" below.

See `examples/python/15_pytorch_se3.py`, `16_pytorch_policy_training.py` and
`17_pytorch_cuda_dynamics.py` for complete, self-checking programs built on this: fitting two
unknown SE(3) poses, training a small policy through `aba`, and the CUDA path's own
correctness/gradient/speed checks (`docs/examples.md` has the full index).

## Differentiable SE(3) poses (PyTorch)

`arti.manifold` is a model-free submodule of batched pose algebra for `SE3` (`se3_exp`,
`se3_gram_schmidt`, `se3_log6`, `se3_compose`, `se3_inverse`, `se3_act`, `se3_adjoint`), `SO3`
(the same set, prefixed `so3_`, with `so3_log3` in place of `se3_log6`) and `SE2` (prefixed
`se2_`, with `se2_log`) -- each the primal operation plus its analytic, matrix-free JVP/VJP
(`*_jvp`/`*_vjp`, and `*_adjoint_transpose`), over a `(batch, dims)` array per the table below
(float32 and float64; no `Model` is involved). All of them also have a raw CUDA counterpart on `arti.cuda`, with the
same names plus `_cuda`, on `(batch, dims)` CUDA tensors:

| | pose | tangent/cotangent | point |
| --- | --- | --- | --- |
| `SE3` | `(batch, 7)` = `(quaternion[w,x,y,z], translation[3])` | `(batch, 6)` angular-first | `(batch, 3)` |
| `SO3` | `(batch, 4)` = `quaternion[w,x,y,z]` | `(batch, 3)` | `(batch, 3)` |
| `SE2` | `(batch, 3)` = `(angle, translation[2])` | `(batch, 3)` angular-first | `(batch, 2)` |

`se3_log6(pose)`/`so3_log3(pose)`/`se2_log(pose)` is the plain logarithm; with a second pose
`other`, the relative logarithm `log(other^-1 pose)` instead (`log6(p) == log6(p, identity)`,
and likewise for the other two) -- in C++, all three are the same overloaded `log()` per type,
named `log6`/`log3`/`log` only at this outer boundary, where overloading on argument count isn't
available (see `docs/core.md`'s naming note, and "Differentiating geometric operations" in
`articulus_math.pdf`). `SO3`'s is `log3`, not
`log`, because that name is reserved for the rotation-only case (Pinocchio's own `log3`/`log6`
convention); `SE2`'s has no reserved name of its own, so it is just `log`.

`articulus.torch` (imported separately; requires PyTorch, which is not a dependency of the rest
of the package) builds a differentiable `SE3` type on top of it:

```python
import torch
import articulus.torch as at

xi1, xi2, xi3 = torch.randn(4, 6, requires_grad=True), torch.randn(4, 6, requires_grad=True), \
    torch.randn(4, 6, requires_grad=True)
a, b, c = at.SE3.exp(xi1), at.SE3.exp(xi2), at.SE3.exp(xi3)   # exponential-coordinate decoder

r = at.log6(a @ b, c)          # six-dimensional residual log(c^-1 (a @ b))
loss = r.square().sum()
loss.backward()                # xi1.grad, xi2.grad, xi3.grad: ordinary PyTorch
```

`SE3.value` (the `(..., 7)` pose storage) never gets a PyTorch gradient -- the mathematical
object differentiated is always the pose's intrinsic six-dimensional body tangent, carried
through `.backward()` by a same-shaped `(..., 6)` "carrier" tensor whose own forward numerical
contents are irrelevant (see the module docstring in `python/articulus/torch.py`, and the
"Derivation of the SE(3) exponential and its Jacobians" and "Differentiating geometric operations"
sections of `articulus_math.pdf`). `SE3.exp(xi)`
(exponential coordinates, `(..., 6)`) and `SE3.from_gram_schmidt(z)` (`(..., 9)` raw Gram-Schmidt coordinates `(a,b,t)`,
degenerate when `a` is near zero or `a`,`b` are nearly collinear) each decode an unconstrained NN
output into an `SE3`; `.compose()`/`@`, `.inverse()` and `.act()` operate on `SE3`s;
`SE3.from_value(pose)` wraps a constant (non-differentiable) pose. `p.integrate(xi)` is
`p @ SE3.exp(xi)` -- the semi-implicit Euler update of a floating base, `base.integrate(dt * v[:, :6])` --
with the same values and gradients, as one autograd node instead of two (see "Cost of
`articulus.torch`" below).

### CUDA

`.exp()` and `.from_gram_schmidt()` dispatch to CUDA automatically when their input is a CUDA
tensor, for `SE3`, `SO3` and `SE2` alike -- the value and carrier they return are then CUDA
tensors too, with no host round trip:

```python
pose = at.SE3.exp(xi.cuda())    # value, carrier: both CUDA, computed by cu.se3_exp_cuda
```

This is `arti.cuda`'s raw `se3_exp_cuda`/`se3_gram_schmidt_cuda` (and `so3_`/`se2_`) functions
underneath (see "CUDA batches" above) -- `.backward()` likewise calls the matching `*_vjp_cuda`.
`.compose()`/`@`, `.integrate()`, `.inverse()`, `.act()` and `log6()`/`log3()`/`se2_log()` run the same way on CUDA poses, with no host
round trip, and forward mode (`torch.autograd.forward_ad`) reaches the closed-form JVPs on both devices. All of a call's
poses and points must be on one device (`ValueError` otherwise); `pose.to(device)` moves a pose, differentiably.

## Differentiable dynamics (PyTorch)

`at.aba`/`at.rnea`/`at.mass_matvec`/`at.inverse_mass_matvec` are `articulus.batch`'s dynamics
(forward, inverse, `M(q) @ x`, `M(q)^-1 @ x`), each `(batch, nv) -> (batch, nv)` and
differentiable in every argument, built the same carrier way as `SE3`: a plain tensor is the
wrong *shape* for `q`'s gradient whenever a joint's ambient and tangent dimensions differ (a
floating base's quaternion has four numbers but only a three-dimensional angular-velocity
cotangent). `at.Configuration` removes the bookkeeping this would otherwise force on the caller:

```python
config = at.Configuration(model)
config[0] = at.SE3.exp(xi)      # body 0: an se3 (floating) base, xi (batch, 6)
config[1] = angle               # body 1: a revolute joint, angle (batch, 1)
a = at.aba(model, config, v, tau)
a.square().sum().backward()     # xi.grad, angle.grad: ordinary PyTorch
```

`Configuration(model)` reads `model.joint_kinds` once and, per body, automatically treats an
`se3`/`so3`/`se2` joint's block as an `SE3`/`SO3`/`SE2` (so its carrier threads straight back
into whatever `.exp`/`.from_gram_schmidt`/`.compose` produced it) and every other kind as a
plain tensor (ambient and tangent coincide 1:1 for all of them). Bodies are set by index or name
(`config["base"] = ...`); every joint-owning body must be set before `aba`/etc. read it, and
assigning the wrong wrapper for a body's kind (or a plain tensor for a manifold one) raises
`TypeError`. For a model with no `so3`/`se2`/`se3` joint at all, a plain `(batch, nv)` tensor
works directly in place of a `Configuration`.

`Configuration.from_blocks(model, *blocks)` builds the same `q` from whole blocks in coordinate
order instead: each `se3`/`so3`/`se2` joint is an `SE3`/`SO3`/`SE2` of its own, and each run of
consecutive other joints is one plain tensor of their coordinates. For a floating-base robot whose
other joints all have one coordinate, that is the base and one `(batch, nq - 7)` tensor:

```python
q = at.Configuration.from_blocks(model, base, joints)   # base an at.SE3, joints (batch, nq - 7)
a = at.aba(model, q, v, tau)
base, joints = q.blocks()                               # the same blocks back
```

Gradients reach the blocks exactly as through the per-body form, and the blocks are checked once,
when it is built (a wrong count raises `ValueError`, a wrong wrapper `TypeError`). It is the form
to use in a loop: per body, a G1 `q` is 24 blocks, so assembling it costs a concatenation of 24
tensors and 23 slices in the backward pass; from blocks it is a concatenation of two. `blocks()`
also works on a `Configuration` filled per body, slicing its blocks out of the assembled `q`.

`SO3` (a `(..., 4)` quaternion value plus a `(..., 3)` carrier) and `SE2` (a `(..., 3)`
`(angle, translation[2])` value plus a `(..., 3)` carrier) work exactly like `SE3`, scaled down:
`.exp`, `.from_gram_schmidt`, `.compose`/`@`, `.integrate()`, `.inverse()`, `.act()`, and `log3()`/`se2_log()` (the
SE(3)-style `log(p, other=None)` -- `so3`'s own two-rotation residual is named `log3`, not `log`,
since that name is reserved: see `docs/core.md`'s naming note). `SO3.from_gram_schmidt(z)` takes
`(..., 6)` raw coordinates `(a,b)` (SE(3)'s decoder with the translation trimmed off);
`SE2.from_gram_schmidt(z)` takes `(..., 4)` raw coordinates `(a,t)` (no second direction vector or
Q-correction is needed in 2D, since SO(2) is abelian).

`threads=` (default `0`, PyTorch's own threads; see "PyTorch's threads" below) selects the underlying `BatchWorkspace`,
cached per `(model, batch size, threads)` the same way the C++/plain-batch API caches its own workspaces.

On the CPU, the dynamics ops read `(batch, dim)` tensors in place through the robot-major SIMD algorithms
(`simd::robot_major` in C++), with no transpose or whole-array copy. The backward pass reads the same
tensors, so changing one in place between forward and backward raises PyTorch's usual
"modified by an inplace operation" error.

### PyTorch's threads

By default (`threads=0`), the CPU dynamics ops attach to PyTorch's own OpenMP threads, at the count
`torch.get_num_threads()` gives when the call is made, and start no threads of their own. `torch.set_num_threads(1)`
therefore makes them serial as well.

If they cannot attach, for example because PyTorch was built without OpenMP, they raise one `RuntimeWarning` per process
and use a thread pool of their own. `threads=N` always uses a pool of `N` threads of their own.

**Beware of clashes with a pool of our own.** After a parallel operation, such as summing a loss, PyTorch's threads keep
spinning for a while and compete with the pool, which can slow both down considerably. Setting `OMP_WAIT_POLICY=passive`
before Python starts removes most of this, but it can slow a network in the same loop.

### Nonlinear effects, Coriolis and centroidal dynamics

These are differentiable in reverse and forward mode through the closed forms, on CPU and CUDA tensors, for a plain
tensor `q` or a `Configuration`, using each robot's own parameters with a `workspace` that has them:

```python
h = at.nonlinear_effects(model, q, v)                         # (batch, nv), rnea at a = 0
g = at.generalized_gravity(model, q)                          # (batch, nv), rnea at v = a = 0
V = at.potential_energy(model, q)                             # (batch,)
T = at.kinetic_energy(model, q, v)                            # (batch,), 1/2 v^T M v
C = at.coriolis_matrix(model, q, v)                           # (batch, nv, nv)
y = at.coriolis_matvec(model, q, v, x)                        # (batch, nv), C x without forming C
y = at.coriolis_transpose_matvec(model, q, v, x)              # C^T x
hg = at.centroidal_momentum(model, q, v)                      # (batch, 6), angular first
dhg = at.centroidal_momentum_time_variation(model, q, v, a)   # (batch, 6), no gravity
Ag = at.centroidal_map(model, q)                              # (batch, 6, nv)
Ag, Ig, hg = at.centroidal_map(model, q, v)                   # with the (batch, 6, 6) inertia at the COM, one node
hx = at.centroidal_map_matvec(model, q, x)                    # (batch, 6)
y = at.centroidal_map_transpose_matvec(model, q, f)           # (batch, nv)
dAg = at.centroidal_map_time_variation(model, q, v)           # (batch, 6, nv)
hx = at.centroidal_map_time_variation_matvec(model, q, v, x)  # (batch, 6)
y = at.centroidal_map_time_variation_transpose_matvec(model, q, v, f)  # (batch, nv)
```

The products cost one or two passes over the tree, derivatives included. The derivatives of the dense
`coriolis_matrix`, `centroidal_map` and `centroidal_map_time_variation` cost one forward and one backward pass in either
mode, more than a product's but not one per column, so a loss that only needs `C x` or `A_G x` is still cheaper through
the product.

### Contacts

`at.rnea` and `at.aba` take `contacts=` (an `articulus.ContactSet`) and `contact_forces=`, a `(batch, force_dimension)`
tensor, and are differentiable in the forces as in `q`, `v` and `a` or `tau`, in reverse and forward mode, on CPU and
CUDA:

```python
forces = torch.zeros(batch, contacts.force_dimension, requires_grad=True)
tau = at.rnea(model, q, v, a, contacts=contacts, contact_forces=forces)       # M a + h - Jc^T lambda
a = at.aba(model, q, v, tau, contacts=contacts, contact_forces=forces)
r = at.contact_acceleration(model, contacts, q, v, a)                         # (batch, force_dimension)
y = at.contact_jacobian_transpose_matvec(model, contacts, q, forces)           # (batch, nv), Jc^T lambda
w = torch.zeros(batch, model.num_bodies, 6, requires_grad=True)               # body-local wrenches
a = at.aba(model, q, v, tau, external_forces=w)                               # tau + sum J_i^T w_i
```

`external_forces=` (`(batch, num_bodies, 6)`, moment then force in each body's frame) is taken by `at.aba`, `at.rnea`,
`at.nonlinear_effects`, `at.constrained_aba`, `at.step` and `at.constrained_step`, alone or with contacts, and is
differentiable in both modes on CPU and CUDA (one node; its cotangent is one pass over the tree).

On CUDA the contact calls run on cached batches of their own, one per set; a `workspace=` of your own gets the set for
the call only.

### Constrained dynamics

`at.constrained_aba` returns `(a, lambda)` and `at.impulse_dynamics` returns `(v_plus, impulse)`, differentiable in
`q`, `v` and `tau` through the converged solve, in reverse and forward mode, on CPU and CUDA (with `Configuration`
inputs as the other dynamics); the references are constants. Redundant contacts behave as described under
"Constrained dynamics" above.

```python
a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=settings, references=refs)   # refs (batch, 7 * contacts)
a, lam = at.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam.detach())          # warm start: a constant
v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, restitution=0.2)
```

`lambda_guess` (`impulse_guess`) is a constant: the values and gradients are those of the converged solve. The backward
and forward-mode passes start from the forward's own forces, so their primal needs no refinements.

The solve's status is not returned: use `arti.batch.constrained_aba` (CPU) or `Batch.download_constraint_status` (CUDA)
to check it.

### Simulation steps

`at.step` and `at.constrained_step` are one semi-implicit Euler step each, `v_next = v + dt a` and
`q_next = integrate(q, v_next, dt)`, as one autograd node, on CPU and CUDA, differentiable in reverse and forward mode:

```python
q, v = at.Configuration.from_blocks(model, base, joints), v0
for k in range(steps):
    q, v = at.step(model, q, v, tau[k], dt)                        # q a Configuration again
    base_k, joints_k = q.blocks()
    q, v = at.step(model, q, v, tau[k], dt, external_forces=w[k], contacts=feet, contact_forces=f[k])  # optional
q, v, lam = at.constrained_step(model, contacts, q, v, tau, dt, settings=settings, lambda_guess=lam.detach(),
                                applied=wrenches, applied_forces=w)               # solved contacts, plus tau + J_a^T w
```

`q_next` is a `Configuration` when `q` is one (a `(batch, nv)` tensor for a model without `so3`/`se2`/`se3` joints),
ready for the next step or any other op; `blocks()` gives its blocks. `dt` is a constant; the given, applied and
external forces are differentiable, and `constrained_step` is differentiable through the converged solve as `constrained_aba`.
On the CPU a step costs one node instead of the `aba`, `SE3.integrate` and update nodes it replaces (see "Cost of
`articulus.torch`" below); a loop of `at.step` or `at.constrained_step` captures in `at.cuda_graph`, backward passes included.

### Configuration operations

`at.integrate(model, q, v, dt)`, `at.difference(model, q0, q1)` and `at.interpolate(model, q0, q1, alpha)` are the
configuration operations as single autograd nodes, on CPU and CUDA tensors, differentiable in reverse and forward
mode and under `torch.compile`: the update of a custom integrator, and the residual of an IK or trajectory cost.

```python
q_next = at.integrate(model, q, v, dt)                  # q Exp(v dt), a Configuration when q is one
r = at.difference(model, q_goal, q)                     # (batch, nv), integrate(q_goal, r, 1) = q
loss = (r ** 2).sum()                                   # gradients reach q (or its blocks)
q_mid = at.interpolate(model, q0, q1, torch.tensor(0.3, requires_grad=True))
```

`q`, `q0` and `q1` are `Configuration`s (or `(batch, nq)` tensors for a model without `so3`/`se2`/`se3` joints) and
the configurations returned are of the same kind, as for `at.step`. `dt` is a constant; `alpha` is a float or a 0-dim
tensor, differentiable. `difference` jumps where a joint's relative rotation reaches $\pi$ (a squared-norm cost
is continuous there, not differentiable), so keep residual costs away from it, for example by measuring from a nearby
goal.

### Frames and the center of mass

`at.frame_pose`, `at.frame_placement`, `at.frame_velocity`, `at.frame_acceleration`, `at.frame_kinematics`,
`at.frame_jacobian`, `at.body_jacobian`, `at.center_of_mass` and `at.center_of_mass_jacobian` make kinematics differentiable, on CPU and CUDA tensors, for a plain tensor `q` or a `Configuration`:

```python
frames = [model.frame_index("FL_foot"), model.frame_index("FR_foot")]

rotation, position = at.frame_placement(model, q, frames)     # (batch, 2, 3, 3), (batch, 2, 3)
pose = at.frame_pose(model, q, frames)                        # an SE3, (batch, 2, 7)
velocity = at.frame_velocity(model, q, v, frames, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)  # (batch, 2, 6)
acceleration = at.frame_acceleration(model, q, v, a, frames)  # (batch, 2, 6), without gravity
pose, velocity, acceleration = at.frame_kinematics(model, q, v, a, frames, reference=arti.ReferenceFrame.WORLD)  # one pass; reference= sets velocity and acceleration
jacobian = at.frame_jacobian(model, q, frame)                 # (batch, 6, nv), one frame
com = at.center_of_mass(model, q)                             # (batch, 3)
com, vcom, acom = at.center_of_mass(model, q, v, a)           # with its velocity and acceleration, one node
body = at.body_jacobian(model, q, body_index)                 # (batch, 6, nv), in the body's axes
jacobian_com = at.center_of_mass_jacobian(model, q)           # (batch, 3, nv)
```

One frame index instead of a list drops the frame axis. Several frames in one call share one pass over the tree, so ask
for them together. Motions are angular first, in the frame's own axes unless `reference` says otherwise (`arti.ReferenceFrame`); the
linear part of `frame_acceleration` is the spatial one, so the classical acceleration of the frame's origin adds
`angular velocity x linear velocity`. `frame_placement` returns plain tensors, which is the simplest choice for a
position or orientation loss. `threads=`,
`threads_per_block=` and `workspace=` are as for the dynamics.

Gradients are analytical and never assemble a Jacobian, and only the frames' ancestors are visited. A pose's cotangent is
a local twist, so `q_bar = J^T w` is one pass from the frames to the root. `frame_jacobian` itself differentiates through
the closed form `dJ_k = -[xi, J_k]`, with `xi` the twist of the frame relative to the joint of column `k`, which needs no
second-order tensor. With `reference=LOCAL_WORLD_ALIGNED` or `WORLD` it is still one autograd node: the forward is the
native Jacobian in that frame, and its derivatives add the placement's (whose tangent is the frame's twist `J dq`) to
the local Jacobian's. Frame velocities and accelerations in a reference work the same way: the native call returns
them expressed, and their derivatives combine the local motions' with the placement's. `body_jacobian` is the same with the body as the target; it is in the body's own axes, so for another
`reference` add a frame on the body and use `frame_jacobian`. `center_of_mass_jacobian` also needs no such tensor: its tangent is the Jacobian's time derivative at `v = dq`, and
its gradient is one pass from the root and one back.

### Forward mode

`aba`, `rnea`, `mass_matvec`, `inverse_mass_matvec`, the frame operations, `body_jacobian`, `center_of_mass` and `center_of_mass_jacobian` also run through `torch.autograd.forward_ad`, which calls the same closed-form JVPs as C++, not automatic differentiation of the
computation:

```python
import torch.autograd.forward_ad as fwad
with fwad.dual_level():
    a, da = fwad.unpack_dual(at.aba(model, fwad.make_dual(q, dq), v, tau))
```

The `SE3`, `SO3` and `SE2` operations and `Configuration` work too. `torch.func` transformations such as
`torch.func.jvp` are not supported, and neither is forward mode inside `torch.compile` (see "`torch.compile`" below).

### Different parameters per robot

For domain randomization, make a workspace of your own, upload to it, and pass it to the dynamics ops. These uploads
take the batch first, like the rest of this module:

```python
ws = at.make_workspace(model, batch_size, device=device)   # threads=, threads_per_block= as for the ops
                                                           # (threads=0 fixes today's PyTorch thread count)

at.upload_inertias(ws, mass, com, inertia_com)             # (batch, num_bodies), (batch, num_bodies, 3),
                                                           # (batch, num_bodies, 3, 3)
at.upload_gravity(ws, gravity)                             # (batch, 3)
at.upload_armature(ws, armature)                           # (batch, nv)
at.upload_damping(ws, damping)                             # (batch, nv)
at.upload_friction(ws, friction, velocity_scale)           # (batch, nv), (batch, nv)

a = at.aba(model, q, v, tau, workspace=ws)                 # rnea, mass_matvec, inverse_mass_matvec too
a.sum().backward()

at.upload_gravity(ws, gravity[robots], robots=robots)      # reset some robots; the others keep their values
ws.clear_parameter_overrides()
```

The parameters are constants: no gradient flows to them. On a CUDA workspace, CUDA tensors stay on the device: the
upload is enqueued on the current stream with no host round trip and no synchronization (it captures in
`at.cuda_graph`, and `robots` may be a CUDA tensor too), so domain randomization can redraw the parameters on the GPU
at every reset, or every step. Those values are not checked, like any other CUDA input. Host values (NumPy arrays,
CPU tensors) into a CUDA workspace are checked and uploaded, the explicit transfer; a CPU workspace takes host values
only, and CUDA ones raise `ValueError` rather than being copied back. A workspace serves one model, batch size and backend, and any other use raises an error; with `workspace=`, the call's
`threads` and `threads_per_block` are ignored. Calls without `workspace=` keep using the model's own values.

**Run `backward` before uploading.** A workspace holds only the current parameters, so a graph built before an upload
can no longer be differentiated with the values it used. Its `backward` raises `RuntimeError` instead of returning
wrong gradients. In backpropagation through time, that means keeping a rollout's parameters fixed until its `backward`:
a robot that finishes early gets its new parameters with the next rollout.

Values that are the same for all robots belong on the model (`model.with_damping(...)` and so on), which needs no
workspace of your own and has no per-robot cost.

### CUDA

Each of the four dynamics ops also has a CUDA path: pass CUDA tensors for every argument and the
call stays entirely device-resident -- uploaded, computed and downloaded without ever leaving
device memory -- instead of `articulus.torch`'s CPU path, which round-trips every call through
numpy. The dispatch is automatic and the call signature is identical:

```python
a_cpu = at.aba(model, q, v, tau)                          # CPU tensors -> the CPU path
a_cuda = at.aba(model, q.cuda(), v.cuda(), tau.cuda())     # CUDA tensors -> the CUDA path
```

Every argument must be on the same device (all CPU, or all CUDA on the same device index) --
mixing raises `ValueError`. `threads_per_block=` (default `0`, occupancy-based, matching
`cu.Batch`'s own constructor default) is the CUDA counterpart of `threads=`; each only affects
its own backend.

The CUDA path's correctness contract is the same one any custom CUDA PyTorch op follows: every
call is enqueued on PyTorch's own *current* CUDA stream (`torch.cuda.current_stream()`) at the
time it is made, so it is only guaranteed correctly ordered against other work on *that* stream.
Mixing streams without synchronizing first (e.g. consuming a result on a different stream than
the one that produced it, with no `wait_stream`/`synchronize()` in between) is a general CUDA
hazard, not something this layer -- or any CUDA code -- papers over. The ordinary pattern of
always working through PyTorch's own ambient current stream (never switching streams mid
computation) never hits this.

Every op runs on the device of its arguments, which must all be on one device: a `Configuration` built from
CUDA blocks (`at.SE3.exp` of a CUDA tensor, CUDA joint tensors) runs on CUDA with CUDA `v`/`tau`/`x`, one built
on the CPU runs on the CPU. Nothing is moved between the CPU and CUDA implicitly -- a call with arguments on
several devices, or a `Configuration` with blocks on several, raises `ValueError` -- so every transfer is one
you wrote. `.to(...)` (`Tensor.to`'s arguments: a device, a dtype, or both) moves a `Configuration` or an
`SE3`/`SO3`/`SE2`, differentiably, and `.device` reads where one is:

```python
config = at.Configuration(model)
config[0] = at.SE3.exp(xi.cuda())    # SE3.exp has a CUDA path too -- see "SE3"/"SO3"/"SE2" above
config[1] = angle.cuda()
a = at.aba(model, config, v.cuda(), tau.cuda())    # all on CUDA: nothing goes through the host
a.square().sum().backward()                        # xi.grad, angle.grad: ordinary PyTorch, on CUDA

cpu_config = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)   # CPU blocks
at.aba(model, cpu_config, v.cuda(), tau.cuda())    # ValueError: q on cpu, v and tau on cuda:0
at.aba(model, cpu_config.to("cuda"), v.cuda(), tau.cuda())   # an explicit copy; gradients reach xi
```

A plain tensor `q` for a model that needs a `Configuration` raises `TypeError` on any device. The CUDA
calls themselves never go through the host (`python/tests/test_device_residency.py` checks every op and
every tensor binding with the CUDA profiler), and neither do the per-robot parameter uploads of CUDA tensors
(`at.upload_inertias` and the others, below).

### `out=`

Every op that returns tensors takes `out=`, PyTorch's convention: a tensor of the result's shape, dtype and device, or
a tuple with an entry per output (`None` for one to allocate), which the op writes into and returns:

```python
a = torch.empty(batch, model.nv, dtype=torch.float64, device="cuda")
with torch.no_grad():
    for _ in range(steps):
        at.aba(model, q, v, tau, out=a)        # the same tensor every step
        v += dt * a
```

As in PyTorch, an op given `out=` is not differentiated: it refuses arguments that require grad while grad mode is on
(call it under `torch.no_grad()`, or on detached tensors), since autograd may still need an earlier result the next
call would overwrite. On CUDA, `aba`, `rnea`, `mass_matvec`, `inverse_mass_matvec` and the single-output products
(`nonlinear_effects`, `generalized_gravity`, `coriolis_matvec`, `coriolis_transpose_matvec`, `centroidal_momentum`,
`centroidal_map_matvec` and the other matrix-vector products) write straight into
`out`, with no allocation at all, for a plain-tensor `q`; with an `at.Configuration`, assembling `q` from its blocks
still allocates `q`'s value and carrier. The other ops, and the CPU path, compute the result and copy it into `out`.
`frame_pose` and `frame_kinematics`, which return poses, take no `out=`. For a differentiated loop, the tool is the
next section's `at.cuda_graph`, not `out=`.

### CUDA graphs

On the GPU, a loop of small calls -- a rollout of a few hundred robots, a BPTT step, an IK solve
-- costs what launching its kernels costs, not what running them does: each call's Python,
autograd and launch overhead is paid on the host, step after step. `at.cuda_graph` captures such
a function once as a CUDA graph; each later call copies its arguments into the graph's own inputs
and replays every kernel with none of that overhead:

```python
def rollout(base, joints, v):                 # base an at.SE3, joints and v CUDA tensors
    for _ in range(100):
        config = at.Configuration.from_blocks(model, base, joints)
        v = v + dt * at.aba(model, config, v, tau)
        base = base.integrate(dt * v[:, :6])
        joints = joints + dt * v[:, 6:]
    return base, joints, v

graphed = at.cuda_graph(rollout, base, joints, v)   # warm-up and capture, once
base_T, joints_T, v_T = graphed(base, joints, v)    # replay; any new arguments of the same shapes
```

The arguments may be tensors, `SE3`/`SO3`/`SE2` poses, and tuples, lists and dicts of these, all
on CUDA; anything else is a constant fixed at capture. Everything the function does is captured,
a `torch.autograd.grad` inside it included, so a whole training step can be one graph; the graph
has no autograd connection to its arguments, and its outputs are the graph's own tensors,
overwritten by the next call (`.clone()` what must outlive it). The function must launch the same
kernels on every call: no data-dependent Python control flow and no host transfers or
synchronizations inside it (`.item()`, `.cpu()`, CPU tensors; `torch.linalg.solve` synchronizes to
check for singular matrices -- use `torch.linalg.solve_ex` -- and cannot be captured at all for
1-3 matrices). The dynamics, frame kinematics and Jacobians, `Configuration`, the SE3/SO3/SE2
maps, `constrained_aba`, `impulse_dynamics` and the steps capture, backward passes included. A
failed capture can leave the CUDA context unusable, so fix it and restart the process.

The gain is largest at small batches, where the kernels are short: on an RTX 3080 in float32, a
100-step G1 rollout of one robot takes 31 ms eagerly and 11 ms as a graph, and 20 iterations of
differentiable IK with their backward pass 80 ms and 13 ms; at 4096 robots the kernels dominate
and the two are within a few percent. `examples/python/19_pytorch_cuda_graphs.py` checks a rollout,
a BPTT step and inverse dynamics against their eager runs (bit-identical) and times both.

### `torch.compile`

Every op of `articulus.torch` -- the SE3/SO3/SE2 maps, `Configuration`, the dynamics, frames and Jacobians, the
centroidal quantities, contacts, the constrained solves and the steps -- traces into `torch.compile(fn, fullgraph=True)`
with no graph break, on the CPU and on CUDA, and gives the eager values and gradients:

```python
@torch.compile(fullgraph=True)
def loss(xi, joints, v, taus):
    base = at.SE3.exp(xi)
    for k in range(taus.shape[0]):
        q, v = at.step(model, at.Configuration.from_blocks(model, base, joints), v, taus[k], dt)
        base, joints = q.blocks()
    return at.log6(base).square().sum() + v.square().sum()

loss(xi, joints, v, taus).backward()      # the backward pass is compiled too
```

While compiling, each native call is an op of the `articulus` library (`torch.ops.articulus.*`) with a declared output
shape; eager calls run the same code directly, so eager mode keeps its own speed. Notes:

- Reverse mode only: forward mode (`torch.autograd.forward_ad`) inside a compiled function raises PyTorch's "Attempted to
  wrap a dual tensor input"; use it eagerly.
- `out=` works; the result is copied into it.
- A compiled function recompiles for each model, contact set and workspace it is called with (Dynamo guards on them),
  and once more for a second batch size, after which the batch dimension is dynamic.
- Parameters uploaded to a workspace between a compiled forward pass and its backward raise, as in eager mode.
- Inductor on CUDA needs Triton; without it, `backend="aot_eager"` and `backend="cudagraphs"` compile the same graphs.

A 20-step BPTT rollout with `at.step` (Go2 with a floating base, float64), forward and backward: on the CPU, one thread,
3.95 ms eagerly and 2.08 ms compiled with Inductor for one robot, 9.3 ms and 6.7 ms for 64. On CUDA (an RTX 3080) the
kernels dominate the same loop in float64: eager, `at.cuda_graph` and `torch.compile` (`aot_eager` and `cudagraphs`) are
within a few percent of each other, about 20 ms for one robot and 27 ms for 1024.

See `examples/python/18_pytorch_randomized_reaching.py` for backpropagation through time on randomized robots, with
frames, forward mode and a floating base, and `examples/python/17_pytorch_cuda_dynamics.py` for a worked example (correctness against the
CPU path, `torch.autograd.gradcheck` on CUDA tensors, and a CPU-vs-CUDA timing comparison at a
large batch size).

**If a script prints `nanobind: leaked ... instances!` on exit** after using `articulus.torch`
(or `articulus.batch`/`articulus.cuda` directly) at module/script scope, it is not a real memory
leak: a `Model`/`Workspace`/`Batch` kept alive only by a script's top-level globals (e.g.
`model = arti.Model()` written directly in the script body) survives until CPython's interpreter
shutdown, whose module-teardown order is not guaranteed -- nanobind's own per-module leak check
can then see live objects it expected to already be gone. Wrapping the script body in a function
fixes it, because every local then drops to zero refcount the moment the function returns, while
the extension modules are still fully alive to process destruction normally; follow with a
`gc.collect()` to also sweep up anything held only via a reference cycle (an autograd graph
referencing its own saved context, for instance):

```python
def main():
    model = arti.Model()
    ...                      # build/run everything in here, not at module scope
    return exit_code

status = main()
gc.collect()
sys.exit(status)
```

This is why every example under `examples/python/` that uses the dynamics (e.g.
`16_pytorch_policy_training.py`) is structured this way. It never comes up inside `pytest` (or
any caller that already keeps these objects as function locals), since each test function's
locals go out of scope the same way at the end of the function.

### Cost of `articulus.torch`

Each `articulus.torch` op is a custom `torch.autograd.Function`, and on the CPU at small batches
the cost of a differentiated loop is PyTorch's per node, not the dynamics. Measured on the
i7-10700K (PyTorch 2.14, one G1 robot, float64, one thread): `aba` itself takes 9 µs forward and
17 µs for its VJP, while `at.aba` costs about 45 µs forward and 170 µs forward plus backward,
including the 31-40 µs that `torch.autograd.grad` costs on any graph, a single `x * 2` included.
The SE(3) maps are below a microsecond natively and 13-17 µs forward each through autograd.
So, in a loop:

- build `q` with `Configuration.from_blocks` (above), not per body: one concatenation of two
  tensors instead of 24, and no slices in the backward pass;
- integrate a floating base with `base.integrate(dt * v[:, :6])`, one node, rather than
  `base @ SE3.exp(dt * v[:, :6])`, two; or take the whole step with `at.step`, one node for the
  dynamics, the velocity update and the integration;
- differentiate the whole loop at once (one `torch.autograd.grad` over the rollout), so its fixed
  cost is paid once.

Together these halve a BPTT step on G1 (forward dynamics, semi-implicit Euler and a tracking
loss: 640 µs per step per-body with `@`, about 320 µs with both), and `at.step` takes it to about
210 µs, against about 50 µs for the same loop written on `articulus.batch` with the VJPs called by
hand. What remains is about 130 µs for the step's own node (forward and backward) and the loop's
glue: each small op of the loss and the torques costs 5-15 µs through autograd. At large batches, or on
CUDA (with `at.cuda_graph`, above), the per-node cost no longer dominates.

## Viewer

`arti.viz` (`None` when the package was built without `ARTICULUS_BUILD_VIEWER`; the wheel enables it) serves a live
3D view to a browser:

```python
viewer = arti.viz.Viewer(model, "go2.urdf", port=8765)   # the URDF file supplies the meshes; port=0 picks a free port
print(viewer.url)                                        # open it in a browser; viewer.connected_clients counts tabs
viewer.update(q)                                         # or viewer.update_poses(arti.forward_kinematics(model, q))
```

`update_poses` and `update_model_poses` accept a numpy array with shape `(num_bodies, 4, 4)` (row-major homogeneous
matrices); input dtype and strides are normalized before validation. Wrong matrix dimensions and non-finite values raise
`ValueError`; the model-specific pose count is checked as well. The same finite-value checks apply to
`update_model_pose`, `update_object`, and the `ModelInstance`/`SceneObject` constructors. An object-only scene is
valid (`arti.viz.Viewer([], objects=[...])`), but the model update methods require the corresponding model to exist.

While a tab loads the meshes it shows a progress bar and reports back when done: `viewer.loaded_clients` counts the
currently connected tabs that finished, and `viewer.wait_until_loaded(timeout=60.0)` blocks (with the GIL released)
until every connected tab has, so a simulation does not start before the robot is visible (it returns `False` on
timeout or with no tab). The latest frame is retained and sent to tabs that connect later. Updates are dropped for
slow tabs and do not perform network work when no tab is connected, although `update` still runs forward kinematics
and updates the retained state. The `examples/python` programs use it through `--viewer` ([examples.md](examples.md)).
Viewer operations synchronize with one another; keep the `Viewer` alive while another thread is using it.

For a scene with several robots and independent primitives, wrap each model in a named `ModelInstance` and pass
`SceneObject` values in `objects`:

```python
left_pose = np.eye(4); left_pose[0, 3] = -1.0
right_pose = np.eye(4); right_pose[0, 3] = 1.0
left = arti.viz.ModelInstance(left_model, "left.urdf", name="left", pose=left_pose)
right = arti.viz.ModelInstance(right_model, "right.urdf", name="right", pose=right_pose)
box = arti.viz.SceneObject(
    "obstacle", kind="box", size=np.array([0.5, 0.5, 0.3]),
    pose=np.eye(4), color=np.array([0.9, 0.25, 0.05, 1.0]))
viewer = arti.viz.Viewer([left, right], objects=[box], port=0)
viewer.update_model(0, left_q)
viewer.update_model(1, right_q)
viewer.update_model_pose(1, right_pose)  # move a whole model after construction
viewer.update_object(0, obstacle_pose)
```

`SceneObject` also accepts `kind="cylinder"` with `radius` and `length`, `kind="sphere"` with `radius`, or
`kind="mesh"` with a `mesh` path and optional `scale`. Primary mesh URLs use a modification-sensitive cache key and
immutable browser headers; dependent resources requested without a version query are revalidated, so unchanged assets
are reused while edited files acquire a new cache key. The viewer uses a brighter key/fill/rim-light setup,
color-managed output, and soft shadows for scenes
containing dark robot materials; color-only glTF assets such as Talos also fall back to their URDF material colors
instead of rendering near-black imported vertex colors.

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

History of the gap, for the record: the extension used to be compiled with `-Os` (nanobind appends it to Release
builds), which made the algorithms themselves 1.5-3x slower (`NOMINSIZE` in `python/CMakeLists.txt` turns it off), and
it forced the library's runtime validation on and checked every array size a second time, which cost another 0.1-0.2 µs
per scalar call; before the buffer-protocol fast path every array argument cost about 0.2 µs.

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
