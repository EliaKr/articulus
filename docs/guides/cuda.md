# CUDA batches

Thousands of robots on a GPU: one thread per robot, the same algorithms and batch layout as the CPU, and the state kept on the device between calls. [Tutorial 8](../tutorials/08-cuda.md) is a gentler start.

CUDA separates the host model from its device copy. Construct the
`DeviceModel` once, then construct a `cuda::Batch` for the desired number of
robots:

```cpp
#include <articulus/cuda.hpp>

using T = float;
const auto model = make_model<T>();
articulus::cuda::DeviceModel<T> device_model(model);
articulus::cuda::Batch<T> batch(
    device_model, 4096, articulus::cuda::LaunchConfig::automatic_config());

articulus::BatchState<T> input(model, batch.batch_size());
// Fill input using the shared BatchState layout.
batch.upload_state(input);                 // host-to-device copies
articulus::cuda::rnea(device_model, batch);
cudaDeviceSynchronize();

articulus::BatchState<T> output(model, batch.batch_size());
batch.download_tau(output);                // device-to-host copy
```

CUDA ABA uses the state `tau` buffer as its input and writes the state `a`
buffer:

```cpp
batch.upload_tau(input);
articulus::cuda::aba(device_model, batch);
cudaDeviceSynchronize();
batch.download_accelerations(output);
```

CRBA only needs `q`, already uploaded above; `Batch` allocates and owns its
mass-matrix device storage lazily, on first use:

```cpp
articulus::cuda::crba(device_model, batch);
cudaDeviceSynchronize();
std::vector<T> mass_matrix(
    static_cast<std::size_t>(model.nv()) * model.nv() * robots);
batch.download_mass_matrix(mass_matrix);   // row-major nv x nv,
                                            // one robot after another
```

CUDA uses the same high-level operation names as the scalar and SIMD paths;
the batch owns device-resident inputs and scratch, and results are downloaded
explicitly:

```cpp
articulus::cuda::forward_frame_kinematics(device_model, batch);
cudaDeviceSynchronize();
std::vector<articulus::SE3<T>> body_poses(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SE3<T>> frame_poses(
    static_cast<std::size_t>(model.num_frames()) * robots);
batch.download_body_poses(body_poses);
batch.download_frame_poses(frame_poses);

articulus::cuda::forward_frame_accelerations(device_model, batch);
cudaDeviceSynchronize();
std::vector<articulus::SpatialMotion<T>> body_accelerations(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SpatialMotion<T>> frame_accelerations(
    static_cast<std::size_t>(model.num_frames()) * robots);
batch.download_body_accelerations(body_accelerations,
    articulus::ReferenceFrame::LocalWorldAligned);
batch.download_frame_accelerations(frame_accelerations,
    articulus::ReferenceFrame::LocalWorldAligned);
```

For a single target frame, the CUDA path provides the same scope without
copying all frame results:

```cpp
articulus::cuda::forward_velocities(device_model, batch);
articulus::cuda::frame_velocity(device_model, batch, tool_frame);
cudaDeviceSynchronize();
std::vector<articulus::SpatialMotion<T>> tool_velocity(robots);
batch.download_frame_velocity(tool_frame, tool_velocity);

articulus::cuda::forward_accelerations(device_model, batch);
articulus::cuda::frame_acceleration(
    device_model, batch, tool_frame, articulus::ReferenceFrame::LocalWorldAligned);
cudaDeviceSynchronize();
std::vector<articulus::SpatialMotion<T>> tool_acceleration(robots);
batch.download_frame_acceleration(
    tool_frame, tool_acceleration, articulus::ReferenceFrame::LocalWorldAligned);
```

Local target downloads copy the selected frame of every robot. LocalWorldAligned and World target
downloads additionally copy only the selected frame's parent-body poses for
axis (and, for World, origin) conversion.

Use `forward_kinematics`, `update_frames`, `forward_velocities`, or
`update_frame_velocities` when only the corresponding results are needed. The
CUDA `Batch` overloads have the same split/combined lifecycle as the scalar and
SIMD workspaces; only the storage and synchronization boundary differs.

The CUDA API also supports caller-owned device buffers for configuration
algorithms. For example, `cuda::integrate` accepts device pointers for `q`,
`v`, and `q_next`; the convenience overload `cuda::integrate(model, batch,
dt)` operates on the batch's resident buffers.

The dynamics can use caller-owned device memory too: `batch.bind(cuda::BatchArray::q, q)`
makes the batch read and write `q` where it is instead of its own array, with no copy, until
`batch.unbind(cuda::BatchArray::q)` (or `unbind_all()`). The bindable arrays are the state (`q`, `v`, `a`, `tau`),
the JVP tangents and VJP cotangents, and the outputs of `crba`, `inverse_mass_matrix`, the RNEA and ABA
derivatives, JVPs and VJPs (`BatchArray` lists them, `batch.array_size(array)` gives their sizes). Each is
robot-major, `(batch, dims)`; bound arrays must not overlap. Binding and unbinding invalidate the computed state, but
the batch cannot see writes into a bound input: call `batch.invalidate_body_state()` after writing one. A result
written into a bound output is not in the batch's own array after `unbind`.

```cpp
batch.bind(articulus::cuda::BatchArray::q, q_device);           // (batch, nq), the caller's
batch.bind(articulus::cuda::BatchArray::mass_matrix, M_device); // (batch, nv * nv)
articulus::cuda::crba(device_model, batch, stream);              // reads q_device, writes M_device
// ... the caller writes new values into q_device ...
batch.invalidate_body_state();
articulus::cuda::crba(device_model, batch, stream);
batch.unbind_all();
```

The CUDA center of mass and Jacobian derivatives keep their results on the device, like the
other batched Jacobians; vectors are robot-major (`out[robot * 3 + c]`) and matrices
robot-major, column-major per robot:

```cpp
articulus::cuda::center_of_mass_acceleration(device_model, batch);  // position, velocity, acceleration
articulus::cuda::center_of_mass_jacobian(device_model, batch);
articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
articulus::cuda::body_jacobian_time_derivative(device_model, batch, body);
// several targets: cache the joint columns and their rates once; later derivative calls reuse them
articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
cudaDeviceSynchronize();
std::vector<T> com(3 * robots), Jcom(3 * model.nv() * robots), dJ(6 * model.nv() * robots);
batch.download_center_of_mass(com);                       // also _velocity, _acceleration
batch.download_center_of_mass_jacobian(Jcom);             // also _time_derivative
batch.download_jacobian_time_derivative(dJ);
```

Each call reuses the batch's cached poses, velocities and accelerations when they are valid.
A download before its computation, or after new poses or a new state invalidated it, throws
`std::logic_error`.

Kernel launches are asynchronous with respect to the host. Synchronize before
reading results or measuring an end-to-end operation. A batch may use a fixed
block size or automatic occupancy-based selection:

```cpp
batch.set_launch_config({256});
batch.set_launch_config(articulus::cuda::LaunchConfig::automatic_config());
```

The automatic choice is cached per kernel family. For small batches, ABA and its
JVP and VJP also keep each robot's per-body scratch in shared memory (see
`LaunchConfig::block_scratch` in [One core, three backends](../concepts/backends.md)); `{256, false}` keeps them on
the workspace kernels as well. Model and batch allocations
should happen outside the real-time loop; the runtime loop should generally
only upload changed state, launch algorithms, and download required outputs.

## Python

```python
import articulus as arti
cu = arti.cuda                                                     # None when built without CUDA
assert cu is not None and cu.is_available()

device = cu.DeviceModel(model)                                     # copies the model to the GPU (a snapshot)
batch = cu.Batch(device, model, batch_size=4096)                   # DeviceModel32 / Batch32 for float32 models
batch.upload(q=Q, v=V, a=A)                                        # (batch, nq), (batch, nv): host -> device

tau = cu.rnea(batch)                                               # runs on the GPU, downloads (batch, nv)
batch.upload(tau=tau)
a = cu.aba(batch)
M = cu.crba(batch)                                                 # (batch, nv, nv)
com, vcom, acom = cu.center_of_mass(batch, velocity=True, acceleration=True)   # (batch, 3) each
J = cu.body_jacobian(batch, body, arti.ReferenceFrame.WORLD)       # (batch, 6, nv)

# keep results on the device between steps: download=False, then fetch what you need
cu.rnea(batch, download=False)
cu.crba(batch, download=False)
tau, M = batch.download_tau(), batch.download_mass_matrix()
```

The arrays follow the same conventions as `articulus.batch` (the batch is the first axis, which is also the device
layout; matrices `(batch, n, n)`, Jacobians `(batch, rows, cols)`, poses `(batch, num_bodies, 4, 4)`, motions
`(batch, num_bodies, 6)`). The functions are `forward_kinematics`, `forward_velocities`, `forward_accelerations`,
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

The calls that take their inputs as arguments (the contacts, constrained and impulse dynamics, `step_cuda`,
`integrate_cuda`, `difference_cuda`, `interpolate_cuda` and their JVPs, VJPs and derivatives) read those tensors where
they are and write their outputs straight into `out=` (or fresh tensors), with no copy in or out. The others compute
in the batch's arrays and copy the results out, and the batch keeps them; they can run with no copy too, in two ways:

- **Given a `DeviceModel`**, they take their inputs as arguments: `cu.aba_cuda(device_model, q, v, tau, out=)`, each
  input a contiguous `(batch, dims)` torch CUDA tensor of the model's device and dtype, read where it is, and the
  outputs written straight into `out=` (or fresh tensors). That covers `rnea_cuda`, `aba_cuda`, `crba_cuda`,
  `inverse_mass_matrix_cuda`, `rnea_derivatives_cuda`, `aba_derivatives_cuda`, `mass_matvec_cuda(dm, q, x)`,
  `inverse_mass_matvec_cuda(dm, q, x)`, `nonlinear_effects_cuda(dm, q, v)`, `generalized_gravity_cuda(dm, q)`,
  `coriolis_matvec_cuda(dm, q, v, x)` and its transpose, `kinetic_energy_cuda(dm, q, v)`,
  `potential_energy_cuda(dm, q)`, `center_of_mass_cuda(dm, q, v=None, a=None)`, `frame_jacobian_cuda(dm, q, frame)`,
  `body_jacobian_cuda(dm, q, body)` and their time derivatives `(dm, q, v, frame)`, the JVPs and VJPs of all of these
  (tangents and cotangents after the primal inputs, as `mass_matvec_vjp_cuda(dm, q, x, y_bar)`), and
  `integrate_cuda`, `difference_cuda`, `interpolate_cuda` and theirs. RNEA, ABA, `nonlinear_effects_cuda`, their
  derivatives, JVPs and VJPs also take `external_forces=`, body-local wrenches `(batch, num_bodies * 6)` or
  `(batch, num_bodies, 6)` read where they are (and the JVPs `external_force_tangents=`). The call computes in a batch
  the `DeviceModel` keeps per batch size (shared parameters, no contacts; one stream at a time);
  `device_model.clear_scratch()` frees them.
- **On a bound batch.** `batch.bind(q=q, v=v, tau=tau, a=a, mass_matrix=M, ...)` makes the batch use those tensors as
  its arrays: the inputs (`q`, `v`, `a`, `tau`, `dq`, `dv`, `da`, `dtau`, `tau_bar`, `a_bar`, `y_bar`) are read where
  they are, and a call writes a bound output there and returns that tensor: `cu.crba_cuda(batch)` returns `M`. An
  `out=` tensor wins over a bound output (the call writes into it and leaves the bound tensor as it is), and an output
  not bound is computed in the batch and copied out, as on any batch. Every `*_cuda` call reads the bound inputs.
  With an input bound, each `*_cuda` call recomputes from it, so writing new values into a bound tensor in place needs
  no other step. `batch.unbind("q", ...)` (or `batch.unbind()` for all) restores the batch's own arrays,
  `batch.bound` lists the bound tensors, and uploads write into them. Bound tensors must not overlap.

  `external_forces` and `external_force_tangents` (`(batch, num_bodies * 6)`) bind the same way and count as uploaded
  while bound; unbinding restores whatever was uploaded before. With a contact set attached (`upload_contacts`),
  `contact_forces` and `contact_force_tangents` (inputs) and `contact_force_bar` (the VJPs' `lambda_bar`) bind as
  `(batch, force_dimension)` tensors; `upload_contacts` and `clear_contacts` unbind them, since their size is the set's.

  The outputs are named after the batch's arrays, and several calls share one: `tau` is the output of `rnea`,
  `nonlinear_effects`, `generalized_gravity` and the Coriolis products; `rnea_vjp_q_bar`/`_v_bar`/`_a_bar` the
  cotangents of the RNEA, Coriolis, centroidal, energy, kinematics and Jacobian VJPs; `rnea_jvp_dtau` the tangent of the
  RNEA-like JVPs; `a` the output of `aba`; and `mass_matrix`, `inverse_mass_matrix`, `dtau_dq`, `dtau_dv` (also the
  Coriolis matrix: `dtau_dq`), `ddq_dq`, `ddq_dv` (`da/dtau` is `inverse_mass_matrix`), `aba_jvp_da`,
  `aba_vjp_tau_bar`/`_q_bar`/`_v_bar`, `jacobian`, `jacobian_time_derivative`, `center_of_mass` (and `_velocity`,
  `_acceleration`, `_jacobian_time_derivative`), `mass_matvec_Mx`, `inverse_mass_matvec_z` and
  `mass_matvec_vjp_q_bar`/`_x_bar`, `inverse_mass_matvec_vjp_q_bar`/`_x_bar` those of the call they name.

```python
a = torch.empty(4096, nv, **f64)
cu.aba_cuda(device_model, q, v, tau, out=a)                 # reads q, v, tau in place, writes into a

batch.bind(q=q, v=v, tau=tau, a=a)                          # a batch keeps its per-robot parameters
for _ in range(steps):
    ...                                                     # new values written into q, v, tau in place
    cu.aba_cuda(batch)                                      # returns a, written in place
```

A batch allocates its device arrays once, when it is built or at a call's first use of them, and never again: the
per-robot parameter uploads stage through one buffer, the calls' scratch (the host calls' device results) is kept
per batch, and with `out=` a `*_cuda` call allocates nothing
at all, which also lets a loop of them be captured in a CUDA graph. The scratch is the batch's, like its state, so a
batch serves one stream at a time. A contact set's arrays are kept when the set changes and grow only for a set larger
than any the batch has held; `batch.upload_contacts(contacts, reallocate=True)` frees them and allocates them for this
set, to give back what a larger earlier one took.

The state lives on the device. `batch.upload(q=, v=, a=, tau=)` transfers the arrays given (the others keep their
last values, zero at first; uploading `q`, `v` or `a` invalidates every computed result), and
`upload_external_forces((batch, num_bodies, 6))` / `clear_external_forces()` set the body wrenches used by `rnea`, `aba`
and the forward dynamics. Algorithms are asynchronous; `download=True` (the default) synchronizes and returns the result,
`download=False` returns `None` and leaves it on the device for the `batch.download_*` methods
(`download_tau`, `download_accelerations`, `download_mass_matrix`, `download_jacobian`, `download_body_poses`, the
center-of-mass ones, ...), and `cu.synchronize()` waits explicitly. Fetching a result that was not computed, or was
invalidated by an upload, raises `RuntimeError`. Body and frame indices are not checked.

`DeviceModel` is a snapshot of the model at construction. `Batch(..., threads_per_block=0)` chooses the block size by
occupancy (`0`) or uses the given one. `cu.device_count()` and `cu.is_available()` report the devices. Not exposed on CUDA:
`random_configuration`, `neutral`, `distance` and `is_configuration_valid` (use `articulus.batch` or the scalar
functions), and host downloads of frame motions (`frame_kinematics_cuda` gives them as tensors). `Model` does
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
`upload_friction(friction, velocity_scale)`, each array `(batch, nv)`, with the same `robots=` and
`clear_parameter_overrides()` as the uploads below.

### Different parameters per robot

`BatchWorkspace` and `cu.Batch` can give each robot its own inertias and gravity, without changing the model. The
arrays have the batch as their first axis:

```python
masses = np.array([model.inertia(body).mass for body in range(model.num_bodies)])
mass = masses * rng.uniform(0.8, 1.2, (batch_size, model.num_bodies))                # (batch, num_bodies)
com = ...                                                                            # (batch, num_bodies, 3)
inertia_com = ...                                                                    # (batch, num_bodies, 3, 3)

ws.upload_inertias(mass, com, inertia_com)
ws.upload_gravity(gravity)                                                           # (batch, 3)

# Reset some robots: the batch axis is then len(robots), and the others keep their values.
ws.upload_gravity(gravity[robots], robots=robots)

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
