# Python bindings

How the Python package maps onto the C++ library: the modules, the array conventions, when data is copied,
threads, and what a call costs. The other guides show the Python API of each topic next to the C++ one.

## The modules

| Module | Holds | Arrays |
|---|---|---|
| `articulus` | models, URDF and MJCF loading, workspaces, every single-robot algorithm | NumPy, `(dims,)` |
| `articulus.batch` | the SIMD batch algorithms on a `BatchWorkspace` | NumPy, `(robots, dims)` |
| `articulus.cuda` | the CUDA batch: `DeviceModel`, `Batch`, and the `*_cuda` functions on tensors | NumPy or CUDA tensors |
| `articulus.manifold` | the model-free SE(3), SO(3) and SE(2) pose algebra, with JVPs and VJPs | NumPy |
| `articulus.torch` | differentiable PyTorch operations ([PyTorch](pytorch.md)) | PyTorch tensors |
| `articulus.jax` | differentiable JAX XLA FFI operations ([JAX](jax.md)) | JAX arrays |
| `articulus.viz` | the browser viewer ([Viewer](viewer.md)) | NumPy |

- **Precision:** `Model` is `float64`, `Model32` is `float32`. Every numerical function accepts either and works
  in its model's precision (the browser viewer `articulus.viz` takes `float64` `Model` only; call
  `model32.to_float64()` if needed).
- **CUDA** is present when a CUDA plugin (`articulus[cuda12]`, `articulus[cuda13]`) is installed or the
  package was built with CUDA. Otherwise `articulus.cuda` is `None`.
- **URDF and MJCF:** `load_urdf(path, ...)` / `parse_urdf(text, ...)` and `load_mjcf(path, ...)` /
  `parse_mjcf(text, ...)` (`arti.has_urdf` and `arti.has_mjcf` report whether the build includes parser
  support).

## Conventions

| Topic | Convention |
|---|---|
| Arrays | NumPy arrays of the model's dtype. Other dtypes and layouts are converted (a copy); lists are rejected with `TypeError`. |
| Spatial vectors, Jacobian rows | `[angular; linear]` |
| Accelerations | spatial accelerations, the derivative of the spatial velocity; the center-of-mass acceleration is the classical one |
| Poses | `(..., 4, 4)` homogeneous matrices for `forward_kinematics` (inputs may also be `(3, 4)`); `frame_kinematics` returns `(..., 12)` (row-major 3x3 rotation followed by translation) |
| Jacobians | `(6, nv)` or `(3, nv)`, returned in Fortran order (the library's column-major layout) |
| Reference frames | `ReferenceFrame.LOCAL`, `LOCAL_WORLD_ALIGNED`, `WORLD` ([Frames](../concepts/frames.md)) |
| Configuration and tangent | `q` has `nq` entries; `v`, `a`, `tau` and every derivative have `nv`. Use `integrate` and `difference`, never `q + dq`. |
| External forces | `(num_bodies, 6)`, torque then force, in each body's frame, the universe included |
| The universe | body 0 has no mass in `total_mass` and `center_of_mass`: links welded to it are not part of the moving robot |

## Errors

| C++ | Python |
|---|---|
| `std::invalid_argument`, `std::domain_error` | `ValueError` |
| `std::out_of_range` | `IndexError` |
| `std::logic_error`, `std::runtime_error`, state errors | `RuntimeError` |

- **Sizes and indices** of inputs (`q`, `v`, `external_forces`, a batch's `(robots, dims)`, body and frame
  indices) are checked only in a build with runtime validation (`arti.has_runtime_validation`). The default
  build adds no cost per call.
- **`out=` shapes** and stale workspaces/batches (created before the model changed structure via `add_body`
  or `add_frame`) are always checked (`ValueError`).
- [Errors and invalid input](errors.md) has the whole contract.

## Copies and `out=`

Every call has an **input side** (is the array read where it is, or converted first?) and an **output side**
(is a new array allocated, or is yours written?).

| Module | Inputs | Outputs |
|---|---|---|
| `articulus` (one robot) | read in place when C-contiguous and of the model's dtype; otherwise converted | new arrays; `out=` on the functions listed below |
| `articulus.batch` (SIMD) | the same | always new arrays: no `out=` |
| `articulus.cuda`, host functions (`cu.rnea(batch)`) | `upload` copies host to device | each call downloads into a new array; `download=False` leaves it on the device |
| `articulus.cuda`, `*_cuda` | `upload_cuda` copies device to device; a bound tensor, or a per-call input given the `DeviceModel`, is read in place | a new tensor; `out=` on every `*_cuda` function; a bound output is written in place |
| `articulus.manifold` | read in place when C-contiguous and matching dtype; otherwise converted | new arrays; `out=` on single-output functions |
| `articulus.jax` | zero-copy XLA FFI buffers on CPU or CUDA; leading batch axes flattened by `vmap` | allocated by XLA inside the compiled HLO graph |

**Inputs.**

- **Read in place:** a C-contiguous NumPy array of the model's dtype (`float64` for `Model`, `float32` for
  `Model32`), read through the buffer protocol. This is what `np.zeros`, `np.stack` and arithmetic give you.
- **Converted, with a copy:** another dtype, a transposed or sliced view (`Q.T`, `X[:, :nv]`), a
  Fortran-ordered array. The conversion costs about as much as a small algorithm.
- **Rejected:** lists and tuples (`TypeError`). Use `np.asarray` once, outside the loop.
- **Check:** `X.flags["C_CONTIGUOUS"]` and `X.dtype`.

**Outputs.**

- **New arrays** are allocated on every call that has no `out=` (about 0.12 µs for a small one).
- **`out=`** writes into your array and returns it. It must have the exact dtype, shape and layout (a
  wrong one raises `ValueError`, in every build). In the one-robot module, `out=` is taken by `rnea`, `aba`,
  `crba`, `inverse_mass_matrix`, `mass_matvec`, `inverse_mass_matvec`, `joint_torque_regressor`,
  `rnea_gravity_jacobian`, the body and frame Jacobians and their time derivatives, the center-of-mass
  Jacobian and its time derivative, `forward_kinematics`, `forward_velocities`, `forward_accelerations`,
  `integrate`, `difference`, `interpolate`, `neutral`, `zero` and `random_configuration`.
- **Jacobians** come back as `(6, nv)` views of the library's column-major memory: no transpose copy.
  Batched ones are `(robots, 6, nv)` views the same way.
- **Poses** are converted from the library's pose structs to `(..., 4, 4)` matrices, which is a copy (and
  why batched forward kinematics costs more per robot than the dynamics' fixed cost).

**In a loop,** keep the inputs in the model's dtype and C order, pass `out=` and a `workspace=` of your own,
and nothing is allocated or converted:

```python
ws = arti.Workspace(model)
tau = np.empty(model.nv)
for step in range(steps):
    arti.rnea(model, q, v, a, workspace=ws, out=tau)    # no allocation, no conversion
```

For batches, the inputs are what matter: a SIMD batch call's fixed cost is about 3 µs, spread over the
robots, and its output allocation is part of it. On CUDA, see [CUDA batches](cuda.md#copies-and-how-to-avoid-them).

## Workspaces and threads

- **The default workspace.** Each `Model` creates one on first use. It is **not** thread-safe: give each
  thread its own `arti.Workspace(model)` and pass it as `workspace=`.
- **Scalar calls** are short and hold the GIL.
- **Batch and CUDA calls release the GIL** while the native code runs, so other Python threads keep working.
  Each takes `release_gil=True`; `release_gil=False` keeps it, which is cheaper for tiny batches.
- **Locks.** Each `BatchWorkspace` and CUDA `Batch` has a lock, so two threads sharing one are serialized
  rather than racing. The intended use is still one workspace or batch per thread, and the lock does not
  protect arrays you change from another thread during a call.

## Cached state

Every function that takes `q` recomputes its kinematics. For several quantities at one state, fill the
workspace once and query it: the overloads without `q` read the workspace.

```python
ws = arti.Workspace(model)

arti.forward_kinematics(model, q, workspace=ws)              # poses -> ws
arti.compute_jacobians(model, workspace=ws)                  # every joint's column -> ws
J_a = arti.body_jacobian(model, body_a, workspace=ws)        # only the support path
J_b = arti.frame_jacobian(model, frame_b, arti.ReferenceFrame.WORLD, workspace=ws)
Jcom = arti.center_of_mass_jacobian(model, workspace=ws)

arti.forward_velocities(model, q, v, workspace=ws)           # poses and velocities -> ws
arti.compute_jacobians_time_derivative(model, workspace=ws)  # columns and their rates -> ws
dJ_a = arti.body_jacobian_time_derivative(model, body_a, workspace=ws)
```

- **The caches** (`compute_jacobians`, `compute_jacobians_time_derivative`) pay off when many targets are
  queried at one state, such as every foot. The queries also work without them.
- **New poses, velocities or accelerations** invalidate the caches.
- **Missing state** raises `RuntimeError` with runtime validation on. The derivatives need velocities;
  poses alone are not enough.
- **`has_body_poses`, `has_body_velocities`, `has_body_accelerations`, `has_jacobians`,
  `has_jacobian_rates`** tell what a `Workspace` holds.
- **`articulus.batch`** has the same functions on a `BatchWorkspace`.

## Cost

Measured on the benchmark machine (i7-10700K), Go2 with a floating base (18 DoF), `-O3 -march=native`,
no runtime validation.

**One robot,** with `out=` and an explicit `workspace=`; batches per robot, 1,024 robots, serial:

| Operation | C++ | Python | Difference |
|---|---|---|---|
| `rnea` | 0.70 µs | 1.12 µs | +0.42 µs |
| `crba` | 0.84 µs | 1.10 µs | +0.26 µs |
| `aba` | 2.58 µs | 3.00 µs | +0.42 µs |
| `frame_jacobian` | 0.25 µs | 0.51 µs | +0.26 µs |
| `center_of_mass` | 0.35 µs | 1.01 µs | +0.66 µs |
| batch `rnea` (per robot) | 0.350 µs | 0.339 µs | -3 % |
| batch `aba` | 1.175 µs | 1.171 µs | 0 % |
| batch `crba` | 1.151 µs | 1.164 µs | +1 % |
| batch `frame_jacobian` | 0.285 µs | 0.307 µs | +8 % |

- **A scalar call** costs a constant on top of the C++ algorithm: about 0.07 µs per call, 0.1 µs per array
  argument, and 0.12 µs more without `out=` (the returned array).
- **A batch call** costs about 3 µs, spread over the robots: batches run at C++ speed.
- **So:** scalar calls for a few robots or for prototyping, batch calls for many, and C++ when the last
  factor of two matters.

**CUDA,** kernels only (RTX 3080, 16,384 Go2 robots, `download=False`):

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

- **The device time is the same:** the kernels are the same code.
- **A launch** costs about 1.3 µs of host time in C++ and 1.6-1.8 µs from Python. That matters only for
  kernels about that short.
- **Transfers dominate:** at 4,096 Go2 robots, `rnea` takes 151 µs on the device and 363 µs with the
  download; uploading `q`, `v` and `a` takes 347 µs. Upload once, chain calls with `download=False`, and
  download only what you need ([CUDA](cuda.md#copies-and-how-to-avoid-them)).

**Python API reference:** [`articulus`](../reference/python/index.md).
