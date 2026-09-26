# Python bindings

`articulus` (module `articulus._core`, built with [nanobind](https://github.com/wjakob/nanobind)) exposes the
scalar algorithms and the packed-SIMD batch algorithms to Python with numpy arrays. Models exist in `float64`
(`Model`) and `float32` (`Model32`); every function accepts either and works in the precision of its model.
The CUDA batch backend is available as `articulus.cuda` when the package is built with CUDA.

## Installing and building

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
the `articulus._cuda` extension; a package built without it has `articulus.cuda = None`.

The package files are copied next to the extension at configure time, so re-run CMake after editing
`python/articulus/*.py`. The module is built with the library's runtime input validation **on**: Python callers pass
arbitrary data, so wrong sizes and non-finite parameters raise instead of reading out of bounds.

## A tour

```python
import numpy as np
import articulus as arti

model = arti.load_urdf("go2.urdf", free_floating_base=True)      # float64; see also arti.parse_urdf(text)
q = arti.random_configuration(model, seed=0)                     # valid configuration, shape (nq,)
v = np.zeros(model.nv); a = np.zeros(model.nv)

tau = arti.rnea(model, q, v, a)                                  # inverse dynamics (gravity from model.gravity)
a2 = arti.aba(model, q, v, tau)                                  # forward dynamics
M = arti.crba(model, q); Minv = arti.mass_matrix_inverse(model, q) # (nv, nv)
dq, dv = arti.rnea_derivatives(model, q, v, a)                   # analytical, (nv, nv) each
ddq, ddv, ddtau, acc = arti.aba_derivatives(model, q, v, tau)

calf = model.body_index("FL_calf"); foot = model.frame_index("FL_foot")   # fixed links merged: the foot is a frame
J = arti.body_jacobian(model, q, calf, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)   # (6, nv)
Jf = arti.frame_jacobian(model, q, foot)                                        # (6, nv), at the frame origin
dJ = arti.frame_jacobian_time_derivative(model, q, v, foot)
com, vcom, acom = arti.center_of_mass(model, q, v, a)            # world frame
Jcom = arti.center_of_mass_jacobian(model, q)                    # (3, nv)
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
coordinates (`nq`, `nv` and every array exclude it); its columns are folded onto its source.

## Conventions

| Topic | Convention |
|---|---|
| Arrays | numpy arrays (`float64` for `Model`, `float32` for `Model32`; other dtypes and strides are converted). Lists are rejected (`TypeError`). |
| Returned arrays | New arrays, or the `out=` buffer when given (it must have the exact dtype, shape and layout, and is returned). |
| Spatial vectors, Jacobian rows | `[angular; linear]`. Spatial accelerations are the derivative of the spatial velocity, not the classical acceleration (the center-of-mass acceleration is the classical one). |
| Poses | `(…, 4, 4)` homogeneous matrices. Inputs may also be `(3, 4)`. |
| Jacobians | `(6, nv)` (or `(3, nv)`), returned Fortran-ordered (the library's native column-major layout). |
| Reference frames | `ReferenceFrame.LOCAL` (target axes and origin), `LOCAL_WORLD_ALIGNED` (world axes, target origin), `WORLD` (world axes and origin). |
| Configuration vs tangent | `q` has `nq` entries (quaternions for SO(3)/SE(3)); `v`, `a`, `tau` and every derivative use the tangent, `nv` entries. Use `integrate` / `difference`, never `q + dq`. |
| External forces | `(num_bodies, 6)`, moment then force, in each body's frame (the universe included). |
| Errors | `ValueError` for bad sizes and arguments, `IndexError` for bad indices, `RuntimeError` for state errors (a second root, a non-positive ABA inertia, ...). |
| Fixed universe | Body 0 carries no mass in `total_mass`/`center_of_mass`; mass welded to it by fixed joints is not part of the moving robot (merge fixed joints when comparing with other libraries). |

## Workspaces and threads

Every call uses a default workspace that the `Model` creates on first use (and drops whenever the model is
modified). It is **not** thread-safe: give each thread its own `arti.Workspace(model)` and pass it as
`workspace=`. Scalar calls are short and hold the GIL. Passing `out=` (and a `workspace`) avoids allocation in
control loops.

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
workspace that lacks the state it needs raises `RuntimeError` (the derivatives need velocities, poses alone are not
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
return outputs as views of the library's buffers, with no packing or unpacking. (A robot-major `(batch, dim)` layout
would read more naturally, but every call would copy every input and output; for cheap algorithms that copy was
as expensive as the algorithm itself. Use `Q = np.stack(qs, axis=1)` to build a batch, and `Q[:, i]` for robot `i`.)
An array in another layout, such as a transposed `(batch, nq)` one, is a strided view: it is converted with a copy,
and a wrong shape raises `ValueError` saying that the batch is the last axis.

Outputs follow the same rule: matrices are `(n, n, batch)`, Jacobians `(rows, cols, batch)` (strided views),
poses `(num_bodies, 4, 4, batch)` (converted from the library's pose structs, so this one is a copy), spatial
motions `(num_bodies, 6, batch)`, center of mass `(3, batch)`, external forces `(num_bodies, 6, batch)`.
Available: `forward_kinematics`, `forward_velocities`, `forward_accelerations`, `body_jacobian`, `frame_jacobian`, the
two `*_time_derivative`, `center_of_mass`, `center_of_mass_jacobian` (+ its derivative), the cached-state
functions above, `rnea`, `aba`, `crba`, `mass_matrix_inverse`, `rnea_derivatives`, `aba_derivatives`, `integrate`,
`interpolate`, `distance`, `random_configuration`, `is_configuration_valid` (`rnea`, `aba` and the derivatives accept
`external_forces`). `BatchWorkspace32` is the float32 version.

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
derivative), `rnea`, `aba`, `crba`, `mass_matrix_inverse`, `rnea_derivatives` and `aba_derivatives`. The Jacobian
caches are `compute_jacobians` and `compute_jacobians_time_derivative`: they cache every joint column (and its rate)
on the device, and later Jacobian calls on the same state reuse them; like the C++ API, a call reuses the poses and
velocities the batch already holds and recomputes them from `q`, `v` after an upload.

The state lives on the device. `batch.upload(q=, v=, a=, tau=)` transfers the arrays given (the others keep their
last values, zero at first; uploading `q`, `v` or `a` invalidates every computed result), and
`upload_external_forces((num_bodies, 6, batch))` / `clear_external_forces()` set the body wrenches used by `rnea`, `aba`
and the forward dynamics. Algorithms are asynchronous; `download=True` (the default) synchronizes and returns the result,
`download=False` returns `None` and leaves it on the device for the `batch.download_*` methods
(`download_tau`, `download_accelerations`, `download_mass_matrix`, `download_jacobian`, `download_body_poses`, the
center-of-mass ones, ...), and `cu.synchronize()` waits explicitly. Fetching a result that was not computed, or was
invalidated by an upload, raises `RuntimeError`. Body and frame indices are checked (`IndexError`).

`DeviceModel` is a snapshot of the model at construction. `Batch(..., threads_per_block=0)` chooses the block size by
occupancy (`0`) or uses the given one. `cu.device_count()` and `cu.is_available()` report the devices. Not exposed yet:
the configuration operations (`integrate`, `random_configuration`, ...) and frame-level motion downloads.

## Viewer

`arti.viz` (`None` when the package was built without `ARTICULUS_BUILD_VIEWER`; the wheel enables it) serves a live
3D view to a browser:

```python
viewer = arti.viz.Viewer(model, "go2.urdf", port=8765)   # the URDF file supplies the meshes; port=0 picks a free port
print(viewer.url)                                        # open it in a browser; viewer.connected_clients counts tabs
viewer.update(q)                                         # or viewer.update_poses(arti.forward_kinematics(model, q))
```

While a tab loads the meshes it shows a progress bar and reports back when done: `viewer.loaded_clients` counts the
tabs that finished, and `viewer.wait_until_loaded(timeout=60.0)` blocks (with the GIL released) until every connected tab
has, so a simulation does not start before the robot is visible (it returns `False` on timeout or with no tab).
Updates are dropped for slow tabs and cost nothing when no tab is connected, so calling `update` every simulation
step is fine. The `examples/python` programs use it through `--viewer` ([examples.md](examples.md)).

## Cost

Measured on the i7-10700K used for the benchmarks (Go2 with a floating base, 18 DoF, one call from Python):
`rnea` 2.5 µs with `out=` (2.9 µs without), `crba` 2.5 µs, `body_jacobian` 1.4 µs, `center_of_mass` 1.5 µs,
`aba` 7 µs. That is the C++ algorithm plus about 1-1.5 µs of argument handling and validation, so the scalar calls
are worth using for a few robots or for prototyping, and the batch calls are the way to evaluate many: 256 Go2
robots take 235 µs for `rnea` (0.9 µs per robot), 407 µs for `crba` (1.6 µs), 88 µs for `body_jacobian` (0.34 µs),
110 µs for `center_of_mass` (0.43 µs) and 70 µs for a cached Jacobian derivative (0.27 µs per robot); forward
kinematics is 1.1 µs per robot because the poses are converted to 4x4 matrices. Use the C++ API directly when the
last factor of two matters.

On the RTX 3080, 4096 Go2 robots from Python take 171 µs for `rnea` on the device (42 ns per robot) and 363 µs when the
result is downloaded (89 ns per robot), 722 µs for `aba` with the download, 2.6 ms for `crba` with the download (the
download of 324 matrix entries per robot dominates), and 347 µs to upload `q`, `v` and `a`. Transfers therefore
matter more than the kernels: upload once, chain algorithms with `download=False`, and download only what you need.

## Layout of the bindings

`python/src/` holds the nanobind sources (`viz.cpp` is the optional viewer module `_viz`): `common.hpp` (the model wrapper, array helpers and `out=` handling),
`model.cpp` (joints, inertia, `Model`, `Workspace`), `urdf.cpp`, `scalar.cpp` (the scalar algorithms, instantiated for
both precisions by one template) and `simd.cpp` (`articulus.batch`). To expose a new algorithm, add it to
`bind_precision<T>` in `scalar.cpp` (and `bind_batch_precision<T>` in `simd.cpp`), then add a test that checks an
identity or a finite difference in `python/tests`. The type stubs `_core.pyi` are generated at build time.
