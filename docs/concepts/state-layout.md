# State layout

Where every coordinate lives: the joint layouts that make up `q` and `v`, and the robot-major layout shared by every batch.

## Batch state

`BatchState<T>` is the host-side state container shared by the SIMD and CUDA
batch APIs. It stores one contiguous array for each state quantity, robot by
robot (robot-major, the `(batch, dims)` layout of a NumPy array or a framework
tensor):

```text
q[robot * nq + coordinate]
v[robot * nv + coordinate]
a[robot * nv + coordinate]
tau[robot * nv + coordinate]
```

`q_of(robot)`, `v_of(robot)`, `a_of(robot)` and `tau_of(robot)` point at one
robot's block. Every batch array follows the same rule: robot `r`'s block is
exactly what the single-robot function reads or writes, at `r` times its size.
The `coordinate` index is a global model index, not a body index. `q` has
length `model.nq()` per robot; `v`, `a`, and `tau` have length `model.nv()` per
robot. Configuration, tangent, velocity, acceleration, and force layouts are
defined by the joint type ([Joints and coordinates](#joints-and-coordinates)).

Batched SIMD and CUDA external wrenches are robot-major too:

```text
external_forces[(robot * num_bodies + body) * 6 + component]
```

Each wrench is expressed in the corresponding body frame, including body zero
when a root wrench is needed.

## Joints and coordinates

`JointModel<T>` owns one member of a closed static `std::variant` collection.
`JointModelView<T>` is the lightweight non-owning view stored by `Model` and
copied to device memory by the CUDA backend. Dispatch is done through visitors;
there is no public joint-type enum and no run-time type switch in the core.

The currently supported concrete families are:

| Joint | $q$ layout | $v$/$a$ layout | $(n_q,n_v)$ |
| --- | --- | --- | --- |
| fixed | none | none | `(0, 0)` |
| revolute / hinge | scalar, unwrapped | scalar | `(1, 1)` |
| continuous rotation / SO(2) | principal scalar angle | scalar angular rate | `(1, 1)` |
| prismatic / translational | scalar | scalar linear rate | `(1, 1)` |
| 3D translation / R3 | `translation[3]` | `linear[3]` | `(3, 3)` |
| screw | scalar | scalar | `(1, 1)` |
| cylindrical | `(rotation, translation)` | `(angular, linear)` | `(2, 2)` |
| SO(3) / spherical | quaternion `[w,x,y,z]` | `angular[3]` | `(4, 3)` |
| SE(2) / planar | `(angle, translation_x, translation_y)` | `(angular_z, linear_x, linear_y)` | `(3, 3)` |
| SE(3) / free | `(quaternion[w,x,y,z], translation[3])` | `(angular[3], linear[3])` | `(7, 6)` |

The `SE2<T>` value type itself still stores its rotation object followed by
its translation object; the angle-first order above is the flat joint
configuration layout exposed through $q$.

The Python bindings expose the joint kind of every body as `model.joint_kinds` (a list of the
names in the left column above, lowercased and without punctuation, e.g. `"revolute"`, `"so3"`,
`"se3"`) -- a binding-layer convenience (a `std::visit` in `python/src/model.cpp`), not a change
to the core: there is still no enum or run-time type switch in `include/articulus/`. It exists so
callers (`articulus.torch.Configuration`, see [PyTorch](../guides/pytorch.md)) can tell which bodies need
manifold-aware treatment without re-deriving it from `nq`/`nv` alone. That distinction is not the
same as "$n_q\ne n_v$": SO(3) and SE(3) are flagged correctly by `nq != nv` (the quaternion is a
redundant ambient coordinate), but SE(2) is not -- its $(n_q,n_v)=(3,3)$ look like an ordinary
flat vector, yet its translation couples to rotation through the same kind of body-tangent
Jacobian as SE(3)'s does, so a plain per-coordinate gradient would be wrong at a nonzero angle.
`Configuration` requires the matching `SE3`/`SO3`/`SE2` wrapper for all three kinds (and raises
`TypeError` rather than silently accepting a plain tensor for any of them).

`Model` concatenates joint coordinates in body insertion order. Parent indices
must precede child indices. `q_index()[body]` and `v_index()[body]` identify the
start of the body’s local configuration and tangent ranges; fixed joints have
index `-1`. A model’s `nq()` and `nv()` are the sums of the selected joints’
dimensions. $a$ uses exactly the same layout as $v$.

`Model::add_root()` creates the fixed universe/body-zero convention used by
fixed-base models. `Model::add_free_floating_base()` creates that universe and
then adds an `SE(3)` base body at body one; the returned index identifies the
physical base. URDF loading provides the same choice through
`UrdfOptions::free_floating_base`. This option synthesizes an `SE(3)` root when
the URDF has no explicit root floating joint, while preserving an explicit one.

## Batched execution

Every batch array the caller sees is robot-major: environment `e`'s block is exactly what the
single-robot function reads or writes, at `e` times its size (the `(batch, dims)` layout of a
NumPy array or a framework tensor). `BatchState<T>` stores the state that way:

```text
q[environment * nq + coordinate]
v[environment * nv + coordinate]
a[environment * nv + coordinate]
tau[environment * nv + coordinate]
```

The internal workspaces keep their own layouts (packed SIMD lanes, structure-of-arrays device
scratch); only the loads and stores of a pack or a thread see the caller's arrays.

The CUDA `DeviceModel` contains device copies of the model arrays. CUDA `Batch`
owns device state and scratch memory, and exposes batched FK, frame propagation,
body/frame velocities and accelerations, Jacobians, RNEA, ABA, and CRBA. Downloaded body and
frame motions hold every body (frame) of environment 0, then of environment 1, and so on.
Batched Jacobian output is column-major per environment, like the scalar Jacobian:

```text
output[(environment * nv + column) * 6 + row]
```

`cuda::compute_jacobians(model, batch)` computes and caches one
world-expressed motion-subspace block per joint. A body/frame query before
that pass computes the required support path directly, without launching full
FK; a query after it uses the compact cache and transforms only the requested
support path. The same resident-q behavior is used by the SIMD batch facade.
Full `forward_kinematics` remains available when all body poses are needed.

CUDA and SIMD RNEA/ABA consume optional external forces uploaded through
`Batch::upload_external_forces()`. The input is robot-major, shared by both backends:
`forces[(environment * num_bodies + body) * 6 + component]`, with torque
components followed by force components.
`Batch::clear_external_forces()` restores the no-external-force behavior.
`Batch::upload_tau()` supplies generalized forces to ABA, and
`Batch::download_accelerations()` retrieves its generalized acceleration output
from the state `a` buffer. `download_*_velocities()` and
`download_*_accelerations()` accept `ReferenceFrame::Local`,
`ReferenceFrame::LocalWorldAligned` or `ReferenceFrame::World`; world conversion uses the
computed body/frame poses (`LocalWorldAligned` retains each target origin, `World` uses the
world origin).

`cuda::crba(device_model, batch)` reads only the state `q` buffer; unlike
RNEA/ABA, `Batch` has no dedicated output field for it, so it lazily allocates
and owns device storage on first use, retrieved with
`Batch::download_mass_matrix()` (row-major per robot, one robot after another:
`M[(environment * nv + row) * nv + column]`).

For a single registered frame, `cuda::frame_velocity()` or
`cuda::frame_acceleration()` launches a target-only propagation after the body
cache is ready. `Batch::download_frame_velocity()` and
`Batch::download_frame_acceleration()` copy only the selected frame for every
environment. A `LocalWorldAligned` or `World` target download additionally copies the selected
frame's parent-body poses, rather than downloading all body or frame results.

The `Batch` constructor accepts an optional `cuda::LaunchConfig`. Its default
uses 64 threads per block, while `cuda::LaunchConfig::automatic_config()`
selects a block size with CUDA's occupancy calculator for each kernel family,
then limits it using the current batch size and the returned minimum grid size.
This prevents an occupancy candidate from producing too few blocks to use the
available device or launching a large mostly-idle block for a small batch.
Automatic selections are cached by the batch; `Batch::set_launch_config()` can
change between automatic and explicit runtime configurations. Explicit block
sizes are checked against the active device limit.

Small batches leave most of the GPU idle with one robot per thread, and each
thread then waits on its own per-body scratch (transforms, motions, forces and
articulated-body quantities). With `LaunchConfig::block_scratch` (on by default),
ABA and its JVP and VJP keep that scratch in shared memory instead of the
batch's device workspace whenever the whole batch fits on the device in a
single wave of blocks. Those launches pick their own block size (up to 32
robots, from the batch size and the shared memory a robot needs), not
`threads_per_block`. The decision is made on the first launch of each kernel
and again after `Batch::set_launch_config()`, and the results are bit-identical
to the workspace kernels. Larger batches, models with mimic joints, and
`block_scratch = false` always use the workspace kernels.

The device model also replicates the coordinate-expanded limit arrays and a
CUDA-safe `JointInfoView<T>` for every body. `JointInfoView<T>` contains the
numeric limits, damping, and friction metadata; host-only joint names remain in
`JointInfo<T>` and are intentionally not copied to device memory.

Frame-pose and Jacobian storage is allocated lazily because not every batched
operation needs it. The current CUDA joint pose staging supports the largest
configured joint representation, `SE(3)` with seven configuration scalars.

CUDA configuration algorithms use the same `q`/`v` batch layout but accept
caller-owned device buffers for inputs and outputs. `cuda::integrate` supports
an in-place `Batch` overload; `cuda::interpolate`, `cuda::difference`, and
`cuda::distance` write to separate device outputs. `cuda::zero` and
`cuda::neutral` initialize device configurations in place or into a supplied
buffer. `cuda::random_configuration` takes an explicit seed, uses a private
device generator, honors scalar position limits, and produces valid
principal-angle and quaternion representations without adding a cuRAND
dependency.

`Batch`'s own buffers (`q_data()`, `v_data()`, ...) are robot-major, bit-identical to a row-major
`(batch, dims)` array, so an external buffer in that layout (a PyTorch CUDA tensor) can stand in for
one of them: `Batch::bind(cuda::BatchArray::q, data)` makes the batch read and write it in place,
with no copy (see [CUDA batches](../guides/cuda.md)). This is how `articulus.torch`'s CUDA path
(`python/src/cuda.cpp`'s `*_cuda` bindings, see
[PyTorch: differentiable dynamics](../guides/pytorch.md#differentiable-dynamics-pytorch)) accepts and returns ordinary
`(batch, dims)` PyTorch CUDA tensors.

The CPU SIMD API uses `articulus::simd::Batch<T, Width>` as the convenient
state-owning façade around one reusable `articulus::simd::Workspace<T, Width>`.
Each SIMD lane is an independent robot; the workspace owns packed body
transforms, body poses, frame transforms, and frame poses. The lower-level
workspace API remains available when the caller owns the flat input/output
arrays. `simd::forward_kinematics`, `simd::update_frames`, and
`simd::forward_frame_kinematics` write optional scalar pose outputs, robot-major:

```text
body_output[robot * num_bodies + body]
frame_output[robot * num_frames + frame]
```

The CPU SIMD FK path handles full SIMD groups and a scalar-valid tail through
the same packed workspace; invalid tail lanes are zero-filled on input loads
and are never written to outputs.

SIMD exposes the same high-level kinematics operation families as the scalar
path, with robot-major input and output arrays:

* `simd::forward_velocities(model, workspace, q, v, body_output, reference)`
  computes body velocities and `simd::update_frame_velocities` updates frame
  velocities from the cached body results. `simd::frame_velocity` computes one
  selected frame from the cached body velocities without visiting unrelated
  frames; it can optionally unpack one result per robot into a caller-owned
  array.
* `simd::forward_frame_velocities` combines both passes.
* `simd::forward_accelerations(model, workspace, q, v, a, body_output,
  reference)` and `simd::update_frame_accelerations` provide the matching
  acceleration passes. `simd::frame_acceleration` is the target-only
  counterpart, and `simd::forward_frame_accelerations` combines the all-body
  and all-frame passes.
* `simd::body_jacobian` and `simd::frame_jacobian` overloads receiving `q` use
  only the target support path. Workspace and batch-resident-q overloads reuse
  full FK results when available, otherwise they compute only the target
  support path. `simd::compute_jacobians` fills the compact per-joint cache
  for the complete model, so later target queries only transform and unpack
  the requested result.

The `simd::Batch` overloads take `model, batch` and use the batch's resident
`q`, `v`, and `a` state. Optional scalar outputs have the same storage layout,
and `simd::Batch::download_body_*`/`download_frame_*` provide the same output
and `ReferenceFrame` vocabulary as the CUDA batch.

`simd::BatchView` is the non-owning alternative. It references caller-owned
robot-major `q`, `v`, `a`, and `tau` arrays and can reference a caller-owned
`simd::Workspace`; therefore it performs no state copies or state allocations.
The view has the same algorithm overloads as `simd::Batch`, including
configuration, kinematics, RNEA, ABA, and CRBA. The caller must keep the
referenced arrays and workspace alive for the view's lifetime.

The SIMD workspace also owns a persistent CPU executor. Its optional `threads`
constructor argument uses `1` for serial execution, a positive value for an
explicit number of participating threads, and `0` for automatic
selection of one thread per physical core, capped by the number of packed robot groups.
Threading partitions independent
robots; it does not change the SIMD lane layout or the serial topological order
of the body recursion. A workspace must not be used by overlapping algorithm
calls.

CPU SIMD RNEA and ABA reuse that same workspace. Generalized `q`, `v`, `a`,
and `tau` arrays use the robot-major layout above, as do external forces:
`external[(robot * num_bodies + body) * 6 + component]`. RNEA writes batched `tau`,
and ABA writes batched `a`; both algorithms express external forces in their
corresponding body frames. `simd::crba` reuses the same workspace but reads
only `q` and, unlike RNEA/ABA, has no dedicated `Batch` output field: pass a
caller-owned buffer sized `model.nv() * model.nv() * batch_size`, row-major
per robot, one robot after another (`M[(robot * nv + row) * nv + column]`).
