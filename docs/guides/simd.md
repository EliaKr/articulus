# SIMD batches

Many robots on the CPU: each SIMD lane holds one robot (4 doubles or 8 floats with AVX2), and the packs of
robots are spread over worker threads. [Tutorial 7](../tutorials/07-simd.md) is a gentler start.

## Batch layout

- **Robot-major.** Every batch array has the robot first: robot `i`'s row is exactly what the
  single-robot function reads or writes.
- **Shapes:** `q` is `(robots, nq)`, `v`, `a` and `tau` are `(robots, nv)`, matrices `(robots, nv, nv)`,
  Jacobians `(robots, 6, nv)`.
- **Any batch size.** The last pack is padded with zero lanes that are never written back, so a robot's
  result does not depend on where it sits in the batch.

## Three ways to hold the state

=== "Python"

    ```python
    import articulus.batch as batch

    ws = batch.BatchWorkspace(model, batch_size=1024, threads=0)   # 0: one thread per physical core
    tau = batch.rnea(ws, Q, V, A)                                  # (1024, nv), Q (1024, nq)
    a = batch.aba(ws, Q, V, tau)
    M = batch.crba(ws, Q)                                          # (1024, nv, nv)
    J = batch.frame_jacobian(ws, Q, foot)                          # (1024, 6, nv)
    J_feet = batch.frame_jacobian(ws, Q, feet)                     # (1024, len(feet), 6, nv) in one pass
    ```

=== "C++: Batch"

    ```cpp
    #include <articulus/simd.hpp>

    articulus::simd::Batch<double> batch(model, robots, 0); // owns the state and a workspace
    batch.upload_state(state);                     // copies q, v and a from a BatchState
    articulus::simd::rnea(model, batch);           // writes batch.tau_data()
    articulus::simd::aba(model, batch);            // reads tau, writes a
    batch.download_accelerations(result);          // copies a out
    ```

=== "C++: BatchView"

    ```cpp
    articulus::simd::Workspace<double> workspace(model, robots, 0);
    articulus::simd::BatchView<double> batch(model, workspace, state); // borrows state.q, .v, .a, .tau
    articulus::simd::rnea(model, batch);           // reads state.q, .v, .a and writes state.tau
    ```

=== "C++: Workspace"

    ```cpp
    articulus::simd::Workspace<double> workspace(model, robots, 0);
    articulus::simd::rnea(model, workspace, q, v, a, tau); // robot-major pointers, no batch object
    ```

| | Holds the state | Copies |
|---|---|---|
| Python `BatchWorkspace` | no: arrays are arguments | none for C-contiguous arrays of the model's dtype; outputs are new arrays |
| `simd::Batch` | yes | `upload_*` and `download_*` copy; `q_data()`, `tau_data()`, ... are its arrays, to use in place |
| `simd::BatchView` | borrows yours | none |
| `simd::Workspace` | no: pointers are arguments | none |

The [next section](#copies-and-how-to-avoid-them) has the details.

- **`Batch` and CUDA.** `simd::Batch` has the same `upload_*`/`download_*` names as the CUDA batch, so an
  application can switch backends without changing its state handling.
- **Lifetimes.** A `BatchView` keeps pointers: the state and the workspace must outlive it.

## Copies, and how to avoid them

On the CPU every copy is a plain memory copy, but at a few hundred nanoseconds of work per robot, copying
`q`, `v` and `a` in and `tau` out costs a noticeable fraction of the call.

**C++: what copies, per object.**

| Data | `simd::Batch` | `simd::BatchView` | `simd::Workspace` overloads |
|---|---|---|---|
| state `q`, `v`, `a`, `tau` | `upload_state`, `upload_tau` copy in; `download_*` copy out; `q_data()`, `tau_data()`, ... are the arrays themselves, to read and write in place | borrowed: your arrays | your pointers |
| external forces | `upload_external_forces` copies (into storage sized at construction: no allocation) | borrowed: `set_external_forces(pointer)` | your pointer |
| contact forces | your pointer, in a `ContactForces` | your pointer | your pointer |
| large outputs (matrices, Jacobians) | your buffer | your buffer | your buffer |
| poses and motions | `download_body_poses`, `download_frame_velocities`, ... copy out of the workspace; or the algorithms' optional output buffers | the algorithms' optional output buffers | the algorithms' optional output buffers |
| per-robot parameters | `upload_*` copy, and compute derived values on the host | through its workspace | `upload_*` on the workspace |

- **Zero copies:** a `BatchView` over your `BatchState`, or the `Workspace` overloads with your pointers.
  Nothing is copied in or out; the algorithms read and write your arrays.
- **`simd::Batch` without copies:** write the state straight into `q_data()`, `v_data()`, ... and read the
  results from `tau_data()`, `a_data()`. `upload_*` and `download_*` exist so that the same code can drive a
  CUDA batch.
- **No allocation either way:** every buffer is sized at construction, and `download_*` fill vectors that
  must already have the right size.
- **Measured:** [example 04](../examples/04_zero_copy_batched_rollouts.md) runs one control loop all four ways and times
  them.

**Python.**

- **Inputs** are read in place when they are C-contiguous arrays of the model's dtype: the state, external
  forces `(robots, num_bodies, 6)`, contact forces `(robots, force_dimension)`, tangents and cotangents.
  Anything else is converted with a copy.
- **Outputs** are always new arrays: the batch functions take no `out=`. Matrices and Jacobians are views of
  the freshly allocated memory, with no transpose; poses are converted to 4x4 matrices.
- **Input state is not kept** between calls: each call takes its arrays as arguments, so there is nothing to
  upload or download (kinematic and Jacobian caches still live on the `BatchWorkspace`).

## Threads

- **`threads`:** `1` runs serially, `n` uses `n` threads, `0` one per physical core the process may run on
  (its CPU affinity and a cgroup's CPU quota, as `taskset`, SLURM or Docker's `--cpus` set them), at most one
  per pack.
- **The workers** start with the workspace and process whole packs; the recursion inside a pack follows
  the model's order.
- **One call at a time** per workspace. Reuse it from the calling thread across the loop.
- **After `fork()`** (`multiprocessing`, a `DataLoader`'s workers), a workspace inherited from the parent
  starts threads of its own in the child at its first threaded call. The parent's thread handles are
  left behind, a few bytes per thread.
- **Inside PyTorch,** `articulus.torch` can run on PyTorch's own OpenMP threads instead
  ([PyTorch](pytorch.md#pytorchs-threads)).

## Allocation, memory and batch size

- **No allocation after construction.** The workspace allocates its scratch and starts its threads when it is
  built. No algorithm call allocates after that, at any thread count and batch size, including the
  external-force uploads. `tests/simd/allocation_tests.cpp` checks it.
- **Your buffers.** `crba`, the Jacobians and the other large outputs write into a buffer you pass, sized
  for the whole batch (`nv * nv * robots` for CRBA). `download_*` fill vectors that already have the right
  size.
- **Size.** Memory grows with the batch: a 4,096-robot batch of Go2 in double precision takes about 95 MB
  (23 KB per robot), plus about 0.8 KB per pack for each frame. The scratch of the dynamics passes is held
  once per worker, so it grows with the threads, not the batch.
- **Batch sizes.** The SIMD backend targets batches up to about 2,000 robots. For more, prefer CUDA
  ([scaling benchmarks](../benchmarks/scaling.md)).

## External forces

=== "Python"

    ```python
    wrenches = np.zeros((robots, model.num_bodies, 6))     # (torque, force) per body, in its frame
    tau = batch.rnea(ws, Q, V, A, external_forces=wrenches)
    ```

=== "C++"

    ```cpp
    std::vector<double> wrenches(6 * model.num_bodies() * robots); // [(robot * num_bodies + body) * 6 + k]
    batch.upload_external_forces(wrenches);       // simd::Batch: a copy
    articulus::simd::rnea(model, batch);
    batch.clear_external_forces();

    view.set_external_forces(wrenches.data());     // simd::BatchView: borrowed, no copy
    articulus::simd::rnea(model, workspace, q, v, a, wrenches.data(), tau); // Workspace: your pointer
    ```

## Kinematics and frames

=== "Python"

    ```python
    poses = batch.forward_kinematics(ws, Q)                         # (robots, num_bodies, 4, 4)
    twists = batch.forward_velocities(ws, Q, V)                     # (robots, num_bodies, 6)
    pose, velocity, acceleration = batch.frame_kinematics(          # only these frames
        ws, Q, feet, V, A, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    com, vcom, acom = batch.center_of_mass(ws, Q, V, A)             # (robots, 3) each
    ```

=== "C++"

    ```cpp
    std::vector<articulus::SpatialMotion<double>> tool_velocity(robots); // one per robot
    articulus::simd::forward_velocities(model, batch);
    articulus::simd::frame_velocity(model, batch, tool, tool_velocity.data(),
        articulus::ReferenceFrame::LocalWorldAligned);

    std::vector<articulus::Vec3<double>> com(robots), vcom(robots), acom(robots);
    articulus::simd::center_of_mass(model, batch, com.data(), vcom.data(), acom.data());
    ```

- **The same three-step pattern** as one robot in C++: `forward_*` for the bodies, `update_frame*` for every
  frame, or `frame_velocity`/`frame_acceleration` for one frame (in Python, `articulus.batch` exposes `frame_kinematics`).
- **Output layout:** all-frame outputs hold every frame of robot 0, then of robot 1, and so on. One-frame
  outputs hold one value per robot.
- **Jacobians** are robot-major and column-major per robot. `compute_jacobians` and
  `compute_jacobians_time_derivative` cache the joint columns for several targets.

## Every algorithm

The batch has the same algorithms as one robot, with the same names, on `articulus::simd` (C++) and
`articulus.batch` (Python):

- **Kinematics:** `forward_kinematics`, `forward_velocities`, `forward_accelerations`, `frame_kinematics`,
  body and frame Jacobians and their time derivatives, the center of mass, its Jacobian and its derivative.
- **Dynamics:** `rnea`, `aba`, `crba`, `inverse_mass_matrix`, `nonlinear_effects`, `generalized_gravity`,
  the energies, the Coriolis matrix and products, the centroidal maps
  ([Centroidal dynamics](centroidal.md)).
- **Contacts and constraints:** [Contacts](contacts.md), [Constrained dynamics](constrained-dynamics.md),
  [Simulation steps](simulation.md).
- **Configurations:** `integrate`, `difference`, `interpolate`, `distance`,
  `random_configuration`, `is_configuration_valid` (plus `neutral` and `zero` in C++ `articulus::simd`; in
  Python, use `arti.neutral(model)` / `arti.zero(model)`). `random_configuration` samples robots in order from
  the generator, so a seed gives the scalar sampler's configurations.
- **Derivatives:** the dense derivatives, JVPs and VJPs of all of these ([Differentiation](../differentiation/index.md)).
- **Precision:** `BatchWorkspace32` (Python) or `simd::Workspace<float>` (C++) for single precision.

**C++ API reference:** [`articulus::simd`](../reference/cpp/simd/index.md).
