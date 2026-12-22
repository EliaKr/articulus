# CUDA batches

GPU kinematics, dynamics, and differentiation across every batch size — from single-robot MPC ($B=1$) to
thousands of parallel robots: cooperative warp/block kernels in shared memory at small-to-medium batches,
one thread per robot at large batches, the same algorithms and batch layout as the CPU, and state kept
resident on the device between calls. [Tutorial 8](../tutorials/08-cuda.md) is a gentler start.

## Device model and batch

=== "Python"

    ```python
    import articulus as arti

    cu = arti.cuda                                     # None when Articulus has no CUDA backend
    assert cu is not None and cu.is_available()
    device = cu.DeviceModel(model)                     # the model, copied to the GPU
    batch = cu.Batch(device, model, batch_size=4096)   # DeviceModel32 / Batch32 for a Model32
    ```

=== "C++"

    ```cpp
    #include <articulus/cuda.hpp>   // links articulus::cuda

    articulus::cuda::DeviceModel<double> device_model(model); // the model, copied to the GPU
    articulus::cuda::Batch<double> batch(
        device_model, 4096, articulus::cuda::LaunchConfig::automatic_config());
    ```

- **`DeviceModel`** is a snapshot of the model when it is built. A changed model (`with_gravity`, ...)
  needs a new one.
- **`Batch`** holds the robots' state, scratch and results on the device. Build both once, outside the
  loop: a batch allocates its arrays when it is built, or at a call's first use of them, and never again.
- **One stream at a time.** A batch's scratch is its own, like its state.
- `cu.device_count()` and `cu.is_available()` report the devices.

## Upload, run, download

=== "Python"

    ```python
    batch.upload(q=Q, v=V, a=A)             # host -> device; (robots, nq), (robots, nv)
    tau = cu.rnea(batch)                    # runs, waits, returns (robots, nv) on the host
    batch.upload(tau=tau)
    acc = cu.aba(batch)
    M = cu.crba(batch)                      # (robots, nv, nv)

    cu.rnea(batch, download=False)          # leave the result on the device
    tau = batch.download_tau()              # fetch it later
    ```

=== "C++"

    ```cpp
    batch.upload_state(state);                   // q, v and a, from a BatchState
    articulus::cuda::rnea(device_model, batch);  // asynchronous: returns at once
    articulus::cuda::aba(device_model, batch);   // reads the tau rnea left on the device
    cudaDeviceSynchronize();                     // before reading results on the host
    batch.download_accelerations(result);

    articulus::cuda::crba(device_model, batch);
    cudaDeviceSynchronize();
    std::vector<double> M(model.nv() * model.nv() * robots); // row-major, one robot after another
    batch.download_mass_matrix(M);
    ```

- **Uploads** write the arrays given; the others keep their values (zero at first). Uploading `q`, `v` or
  `a` invalidates every computed result; `tau` only the accelerations. In C++, `upload_state` copies `q`,
  `v` and `a`, and `upload_tau` the torques.
- **Asynchronous.** C++ launches return at once: synchronize before reading on the host. Python
  synchronizes when it downloads; `download=False` skips both, and `cu.synchronize()` waits explicitly.
- **Fetching a result** that was not computed, or that an upload invalidated, raises `RuntimeError`
  (Python) or throws `std::logic_error` (C++).
- **Body and frame indices** are not checked on the device.

## Copies, and how to avoid them

Copies between host and device usually cost more than the algorithms. From most copies to none:

| Way | Data in | Data out |
|---|---|---|
| `upload` / download | host to device | each call downloads; `download=False` keeps it on the device |
| `*_cuda(batch)` | `upload_cuda` copies CUDA tensors into the batch (device to device) | a new CUDA tensor, or into `out=` |
| `*_cuda(device_model, q, v, ...)` | read in place | a new CUDA tensor, or into `out=` |
| `bind` | read in place | written in place |

### What is copied, call by call

**Outputs of a `*_cuda` call** (Python):

| The call | Output without `out=` | Output with `out=` |
|---|---|---|
| on a batch, output not bound | computed in the batch's own array (which keeps it), then copied into a new tensor | written straight into `out=` |
| on a batch, output bound | written into the bound tensor, which is returned | written into `out=`; the bound tensor is left as it is |
| given a `DeviceModel` | a new tensor, written in place | written straight into `out=` |
| contacts, constrained dynamics, steps, configuration functions | a new tensor, written in place | written straight into `out=` |

- **Scratch arrays.** A call may use a batch array that is not its output as scratch, bound or not:
  `aba_derivatives` overwrites `dtau_dq` and `dtau_dv` (a bound tensor there included).
- **Aliasing falls back to a copy.** An `out=` tensor that overlaps an input, or two inputs that share
  memory (one tensor for `v` and `a`), make the call compute in the batch's own arrays and copy, rather than
  read and write the same memory.
- **The host functions** (`cu.rnea(batch)`, without `_cuda`) always download into a new NumPy array, unless
  `download=False`; then `batch.download_tau()` and the others fetch it later.

**Inputs, by kind of data:**

| Data | Copy into the batch | No copy |
|---|---|---|
| state `q`, `v`, `a`, `tau` | `upload` (host), `upload_cuda` (device) | `bind`, or the per-call form given the `DeviceModel` |
| tangents `dq`, `dv`, `da`, `dtau`, cotangents `tau_bar`, `a_bar`, `y_bar` | `upload_tangents_cuda`, `upload_cotangents_cuda` | `bind`, or per call |
| external forces and their tangents | `upload_external_forces` (host), `upload_external_forces_cuda` (device) | `bind(external_forces=...)`, or `external_forces=` per call |
| contact forces and their tangents | `upload_contact_forces` (host), `upload_contact_forces_cuda` (device) | `bind(contact_forces=...)`, after `upload_contacts` |
| constrained-dynamics references and guesses | none | read in place (`references=`, `lambda_guess=` tensors) |
| per-robot parameters | `upload_*` (host: checked, derived values on the host), `upload_*_cuda` (device: a scatter, and a conversion for inertias) | none yet |

- **Device-to-device copies are cheap but not free:** each is one kernel launch, plus the bandwidth of the
  array. At small batches the launch dominates; in a CUDA graph it is replayed with the rest.
- **The contact set and the model** are uploaded once, not per call.

**C++.** The same table holds, with device pointers:

- **Copy in:** `upload_state`, `upload_tau`, `upload_q`, ... from host memory; `upload_*_device` for the
  per-robot parameters from device memory.
- **No copy in:** `bind(BatchArray::..., pointer)` for the state, tangents, cotangents, external forces and
  contact forces. Or write into the batch's own arrays (`q_data()`, `v_data()`, ...) with your own kernel.
- **No copy out:** read the results where they are, through the device accessors (`mass_matrix_device()`,
  `rnea_vjp_q_bar_device()`, `contact_force_bar_device()`, ...), or bind your own output arrays. The
  contacts, constrained dynamics and steps write into device arrays you pass.
- **Copy out:** `download_*` into host vectors, which synchronizes.

[Example 04](../examples/04_zero_copy_batched_rollouts.md) runs one control loop with host round trips, device copies, the
batch's own arrays and bound arrays, in C++ and Python, and times them.

### Tensors in, tensors out

=== "Python"

    ```python
    import torch

    f64 = dict(dtype=torch.float64, device="cuda")       # a Batch32 takes float32 tensors
    batch.upload_cuda(q=q, v=v, tau=tau)                  # (robots, dims) CUDA tensors
    acc = cu.aba_cuda(batch, stream=torch.cuda.current_stream().cuda_stream)

    dq, dv, dtau = (torch.empty(4096, nv, nv, **f64) for _ in range(3))
    a = torch.empty(4096, nv, **f64)
    cu.aba_derivatives_cuda(batch, out=(dq, dv, dtau, a))   # writes into the four tensors
    ```

- **Every compute function** has a `*_cuda` form on CUDA PyTorch tensors that never goes through the host.
  Host-NumPy wrappers (without `_cuda`) exist for core dynamics (`rnea`, `aba`, `crba`, `inverse_mass_matrix`,
  `mass_matvec`, `inverse_mass_matvec`, and their dense derivatives, JVPs and VJPs), primal kinematics/Jacobians/COM,
  contact products, and the JVPs/VJPs and dense step/frame derivatives of the extended families; only the
  *primals* of extended families (constrained dynamics, steps, configuration ops, nonlinear effects,
  energies, Coriolis, centroidal, and `frame_kinematics`) are `*_cuda`-only in Python.
- **`stream=`** takes a raw stream handle; pass PyTorch's current stream to order the call with PyTorch's
  own work. The default is the default stream.
- **`out=`** is a tensor, or a tuple with an entry per output (`None` to allocate that one). Each must be
  contiguous, on the batch's device and dtype, with the batch first: `(batch, nv, nv)` serves a matrix.
  With `out=`, a call allocates nothing, so a loop of them can be captured in a CUDA graph.
- **Capturing a CUDA graph yourself** (C++, or raw `*_cuda` calls): run every call once first, on the
  capture stream. A batch's first call of an algorithm allocates its scratch and sets its kernels'
  attributes, and attaching a contact set (or a different one) copies it synchronously; none of these can
  happen inside a capture. `articulus.torch.cuda_graph` does this warm-up itself.
- **Outputs the call allocates** come from PyTorch's caching allocator on the call's `stream=`, as if that
  stream were current: PyTorch's stream rules apply to them as to any tensor made there, so using one on
  another stream needs `wait_stream` and `record_stream`.
- **Output shapes:** matrices `(batch, nv * nv)`, row-major per robot; Jacobians `(batch, nv * rows)`,
  columns contiguous; body poses `(batch, num_bodies * 12)`, each rotation row-major then the translation;
  motions `(batch, num_bodies * 6)`, angular first.

### Per call, given the `DeviceModel`

=== "Python"

    ```python
    a = torch.empty(4096, nv, **f64)
    cu.aba_cuda(device, q, v, tau, out=a)                 # reads q, v, tau in place, writes into a
    tau = cu.rnea_cuda(device, q, v, a, external_forces=wrenches)   # (batch, num_bodies, 6) or flat
    ```

- **Inputs** are contiguous `(batch, dims)` CUDA tensors of the model's device and dtype, read where they
  are. **Outputs** go into `out=` or new tensors.
- **No state** is kept between calls. The call computes in a batch that the `DeviceModel` keeps per batch
  size; `device.clear_scratch()` frees them.
- **Shared parameters only,** no per-robot parameters and no contacts. One stream at a time.
- **Covered:** `rnea_cuda`, `aba_cuda`, `crba_cuda`, `inverse_mass_matrix_cuda`, `rnea_derivatives_cuda`,
  `aba_derivatives_cuda`, `mass_matvec_cuda(dm, q, x)`, `inverse_mass_matvec_cuda(dm, q, x)`,
  `nonlinear_effects_cuda(dm, q, v)`, `generalized_gravity_cuda(dm, q)`, `coriolis_matvec_cuda(dm, q, v, x)`
  and its transpose, `kinetic_energy_cuda(dm, q, v)`, `potential_energy_cuda(dm, q)`,
  `center_of_mass_cuda(dm, q, v=None, a=None)`, `frame_jacobian_cuda(dm, q, frame)`,
  `body_jacobian_cuda(dm, q, body)` and their time derivatives `(dm, q, v, frame)`, the configuration
  functions (`integrate_cuda`, `difference_cuda`, `interpolate_cuda` and their `*_derivatives_cuda`), and the
  JVPs and VJPs of all of these (tangents and cotangents after the primal inputs, except
  `frame_jacobian_jvp_cuda(dm, q, dq, frame)` and `body_jacobian_jvp_cuda(dm, q, dq, body)` which take `dq`
  before `frame`/`body`).
- **External forces:** RNEA, ABA, `nonlinear_effects_cuda`, their derivatives, JVPs and VJPs take
  `external_forces=`, and the JVPs `external_force_tangents=`: body-local wrenches, `(batch, num_bodies * 6)`
  or `(batch, num_bodies, 6)`, read in place.

### A bound batch

=== "Python"

    ```python
    batch.bind(q=q, v=v, tau=tau, a=a)          # the batch uses these tensors as its arrays
    for _ in range(steps):
        ...                                     # new values written into q, v, tau in place
        cu.aba_cuda(batch)                      # returns a, written in place
    batch.unbind()                              # back to the batch's own arrays
    ```

=== "C++"

    ```cpp
    using articulus::cuda::BatchArray;
    batch.bind(BatchArray::q, q_device);            // (batch, nq), yours
    batch.bind(BatchArray::mass_matrix, M_device);  // (batch, nv * nv)
    articulus::cuda::crba(device_model, batch, stream); // reads q_device, writes M_device
    // ... you write new values into q_device ...
    batch.invalidate_body_state();                  // C++ only: the batch cannot see your writes
    articulus::cuda::crba(device_model, batch, stream);
    batch.unbind_all();
    ```

- **Inputs** are read where they are, and **outputs** are written there: no copy in, no copy out. A call
  returns the bound output tensor (Python).
- **Bindable arrays:**

    | Kind | Arrays |
    |---|---|
    | inputs | `q`, `v`, `a`, `tau`; the tangents `dq`, `dv`, `da`, `dtau`; the cotangents `tau_bar`, `a_bar`, `y_bar` |
    | outputs | `tau`, `a`, `mass_matrix`, `inverse_mass_matrix`, `dtau_dq`, `dtau_dv`, `ddq_dq`, `ddq_dv`, `rnea_jvp_dtau`, `aba_jvp_da`, `rnea_vjp_q_bar`/`_v_bar`/`_a_bar`, `aba_vjp_tau_bar`/`_q_bar`/`_v_bar`, `jacobian`, `jacobian_time_derivative`, `center_of_mass` (and `_velocity`, `_acceleration`, `_jacobian_time_derivative`), `mass_matvec_Mx`, `inverse_mass_matvec_z`, and the VJP outputs of the mass products |
    | external forces | `external_forces`, `external_force_tangents`, `(batch, num_bodies * 6)` |
    | contacts | `contact_forces`, `contact_force_tangents` (inputs) and `contact_force_bar` (output), `(batch, force_dimension)`, once a contact set is attached |

- **Shared outputs.** Several calls write the same array: `tau` is the output of `rnea`,
  `nonlinear_effects`, `generalized_gravity` and the Coriolis products; `rnea_vjp_*` the cotangents of every
  RNEA-like VJP; `dtau_dq` also the Coriolis matrix.
- **`out=` wins** over a bound output. An output that is not bound is computed in the batch and copied out.
- **Bound external forces** count as uploaded while bound; unbinding restores what was uploaded before.
  `upload_contacts` and `clear_contacts` unbind the contact arrays, since their size is the set's.
- **Rules:** bound arrays must not overlap. Uploads write into bound arrays. `batch.bound` (Python) lists
  them; `batch.array_size(array)` (C++) gives their sizes. A result written into a bound output is not in
  the batch's own array after `unbind`.

## Kinematics, frames and Jacobians

=== "Python"

    ```python
    poses = cu.forward_kinematics(batch)                           # (robots, num_bodies, 4, 4)
    J = cu.body_jacobian(batch, body, arti.ReferenceFrame.WORLD)   # (robots, 6, nv)
    J_feet = cu.frame_jacobian_cuda(batch, feet, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)  # (robots, len(feet) * nv * 6)
    com, vcom, acom = cu.center_of_mass(batch, velocity=True, acceleration=True)   # (robots, 3) each
    pose, velocity, acceleration = cu.frame_kinematics_cuda(                       # CUDA tensors
        batch, feet, velocity=True, acceleration=True, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    ```

=== "C++"

    ```cpp
    articulus::cuda::forward_velocities(device_model, batch);
    articulus::cuda::frame_velocity(device_model, batch, tool);
    cudaDeviceSynchronize();
    std::vector<articulus::SpatialMotion<double>> tool_velocity(robots);
    batch.download_frame_velocity(tool, tool_velocity); // only that frame, every robot

    articulus::cuda::compute_jacobians_time_derivative(device_model, batch); // several targets
    articulus::cuda::body_jacobian_time_derivative(device_model, batch, body);
    articulus::cuda::center_of_mass_jacobian(device_model, batch);
    cudaDeviceSynchronize();
    batch.download_jacobian_time_derivative(dJ);  // robot-major, column-major per robot
    ```

- **The same split as on the CPU:** `forward_*` for the bodies, `update_frame*` for every frame,
  `frame_velocity`/`frame_acceleration` for one.
- **Downloads in `LocalWorldAligned` or `World`** convert on the host and copy only the parent-body poses
  they need.
- **Caches.** A call reuses the poses and velocities the batch holds while they are valid, and recomputes
  them after an upload. `compute_jacobians` and `compute_jacobians_time_derivative` cache the joint columns
  for several targets.

## External forces and contacts

=== "Python"

    ```python
    batch.upload_external_forces(wrenches)          # (robots, num_bodies, 6), host
    batch.upload_external_forces_cuda(flat)         # (robots, num_bodies * 6), CUDA tensor
    batch.clear_external_forces()

    batch.upload_contacts(contacts)                 # a ContactSet; see Contacts
    batch.upload_contact_forces(lam)                # (robots, force_dimension)
    batch.clear_contacts()
    ```

=== "C++"

    ```cpp
    batch.upload_external_forces(wrenches);  // 6 * num_bodies * robots values
    batch.clear_external_forces();
    batch.upload_contacts(contacts);
    batch.upload_contact_forces(lambda);     // force_dimension * robots values
    batch.clear_contacts();
    ```

- **Batch state:** the uploaded forces apply to every later call until they are cleared.
- **Contact arrays** are kept when the set changes and grow only for a larger set.
  `upload_contacts(contacts, reallocate=True)` frees them and sizes them for this set.
- [Contacts](contacts.md) and [Constrained dynamics](contacts.md#constrained-dynamics) have the algorithms.

## Launch configuration

```cpp
batch.set_launch_config({ 256 });                                         // a fixed block size
batch.set_launch_config(articulus::cuda::LaunchConfig::automatic_config()); // by occupancy
```

- **Default vs automatic.** In C++, a default-constructed `LaunchConfig{}` uses 64 threads per block;
  `LaunchConfig::automatic_config()` chooses the block size by occupancy, cached per kernel family. In Python,
  `Batch(..., threads_per_block=0)` is automatic and is the default.
- **Multi-regime execution.** CUDA kernels automatically choose between three execution regimes per launch
  based on batch size, body count, kinematic tree width, GPU SM count and FP64 throughput, cached kernel
  occupancy/stack attributes, and per-robot shared memory:
  - **`WarpPerItem`** (one 32-thread warp per robot, 1–4 robots per block) for smaller models (`num_bodies <= 24`)
    while `batch_size < sm_count * mult`, keeping per-robot scratch in shared memory with warp-level barriers.
  - **`BlockPerItem`** (one 64- or 128-thread block per robot) for larger models (`num_bodies > 24`) while
    `batch_size < sm_count * mult`, exposing full intra-robot parallelism across the kinematic tree and dense
    matrix pairs in shared memory.
  - **`ThreadPerItem`** (one thread per robot) once `batch_size >= sm_count * mult` (or when shared memory
    cannot fit a robot), where inter-robot parallelism saturates the GPU.

  Multi-regime execution covers forward kinematics, `update_frames`, `frame_kinematics`, `compute_jacobians`,
  `compute_jacobians_time_derivative`, `center_of_mass_jacobian` (and its time derivative), RNEA (including
  mimic models), ABA, `step`, CRBA, `Minv`, `M`/`Minv`-matvecs (and their JVPs/VJPs), Coriolis, nonlinear
  effects, centroidal `A_G`, RNEA/ABA derivatives (without contacts), RNEA/ABA JVPs/VJPs (including saved-state
  and kept-factor paths), recursive constrained dynamics/impulses, and the parameter regressor (`joint_torque_regressor`,
  `rnea_gravity_jacobian`).

  Intentionally `ThreadPerItem`-only: `O(nv)` configuration-manifold kernels, `energy`, `jvp_group`,
  `contacts` kinematics, `dense_derivatives`, `constrained_derivatives`, direct constrained solvers and their
  VJPs, recursive constrained VJPs, and mimic models on algorithms other than RNEA.

  Override regime selection on the fly per batch via `LaunchConfig::regime` (`Regime::automatic`,
  `thread`, `warp`, `block`), `LaunchConfig::cooperative_batch_limit` (`0` = automatic crossover;
  `> 0` = use cooperative execution while `batch_size < limit`), and
  `LaunchConfig::cooperative_block_threads` (`0` = automatic `64`/`128`; `> 0` = threads per block
  for `BlockPerItem`), or process-wide via `articulus::cuda::set_default_regime_config(...)` /
  `reset_default_regime_config()` (or `ARTICULUS_CUDA_REGIME={auto,thread,warp,block}`). In Python,
  pass `regime`, `cooperative_batch_limit`, and `cooperative_block_threads` to `Batch(...)` or set
  them as properties on an existing `Batch`, or configure the process-wide default on the fly via
  `articulus.cuda.set_regime_config(...)`, `articulus.torch.set_cuda_regime(...)`, or
  `articulus.jax.set_cuda_regime(...)` (each with matching `get_*` and `reset_*` helpers).
- **ThreadPerItem options (`threads_per_block`, `block_scratch`).** `threads_per_block` and `block_scratch`
  apply to `ThreadPerItem` launches (where ABA and its JVP/VJP stage per-body scratch in shared memory).
  Setting `block_scratch = false` with `regime = Regime::automatic` also opts out of shared-memory
  cooperative regimes; use `LaunchConfig::Regime::thread` to force `ThreadPerItem` explicitly.
- **Mass matrices.** On `ThreadPerItem`, CRBA and the inverse mass matrix write each robot's `nv x nv`
  matrix through a coordinate-major stage and a transpose from 32 robots on, which coalesces the writes
  (`LaunchConfig::matrix_staging`, `MatrixStaging::automatic`). Where the stage pays off depends on
  the GPU and the robot: `MatrixStaging::staged` or `MatrixStaging::direct` forces one path.

## Parameters and joint effects

- **Per-robot inertias, body placements, gravity, armature, damping and friction** upload to the batch, from the host or
  from device memory ([Per-robot parameters](parameters.md)).
- **Armature, damping and friction for every robot** go on the model ([Armature, damping and
  friction](parameters.md#armature-damping-and-friction)).

## Not in the Python `articulus.cuda` bindings

- Host downloads of frame motions in Python: `frame_kinematics_cuda` gives them as tensors.

## Pose algebra on CUDA

The full set of `SE(3)`, `SO(3)`, and `SE(2)` operations (`exp`, `gram_schmidt`, `compose`, `inverse`,
`act`, `log6`/`log3`/`log`, `adjoint`, `adjoint_transpose`, and all of their `*_jvp_cuda` and `*_vjp_cuda`
counterparts) take and return CUDA tensors, with no batch (note that the CUDA `log` functions take two pose
tensors):

```python
value = cu.se3_exp_cuda(xi)                     # (batch, 6) -> (batch, 7)
cotangent = cu.se3_exp_vjp_cuda(xi, tau_bar)    # (batch, 6), (batch, 6) -> (batch, 6)
```

They are what `articulus.torch`'s `SE3`/`SO3`/`SE2` use on CUDA, without autograd
([PyTorch](pytorch.md#differentiable-se3-poses-pytorch)).

**C++ API reference:** [`articulus::cuda`](../reference/cpp/cuda/index.md).
