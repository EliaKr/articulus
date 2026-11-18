# Per-robot parameters

A `Model` does not change once it is in use. For another gravity or other inertias for every robot,
build a new model; for different values per robot of a batch, upload them to the batch:

```cpp
const articulus::Model<double> moon = model.with_gravity({ 0.0, 0.0, -1.62 });
const articulus::Model<double> heavier = model.with_inertia(body, payload_inertia);

// inertias[robot * num_bodies + body] and one gravity vector per robot
batch.upload_inertias(inertias);
batch.upload_gravity(gravity);

// A reset of some robots: inertias[i * num_bodies + body] for robots[i]
batch.upload_inertias(robots, some_inertias);

batch.clear_parameter_overrides(); // back to the model's values; frees the memory
```

`batch` is a `simd::Batch`, a `simd::Workspace`, or a `cuda::Batch`, and every dynamics, derivative and
center-of-mass algorithm then uses each robot's own values. Link placements, joint axes and topology
stay the same for all robots. Uploads compute derived values on the host, so use them for resets
rather than every step; [the benchmarks](../benchmarks/parameters.md) have the costs. A `cuda::Batch`
also takes the parameters from device memory, batch first, with no host transfer or synchronization:

```cpp
// mass[i * num_bodies + body], com[(i * num_bodies + body) * 3 + axis], inertia_com[... * 9 + entry]
// for robot robots[i] (robots = nullptr: every robot, count = batch size), all device pointers
batch.upload_inertias_device(mass, com, inertia_com, robots, count, stream);
batch.upload_gravity_device(gravity, robots, count, stream);            // gravity[i * 3 + axis]
batch.upload_armature_device(armature, robots, count, stream);          // armature[i * nv + coordinate]
batch.upload_friction_device(friction, velocity_scale, robots, count, stream);   // damping too
```

They are ordered only against `stream` (and capture in a CUDA graph), and the values are not checked; a
robot outside the batch is skipped.

## How parameters change

A `Model` does not change once it is in use. It can be shared across workspaces and threads, and the
SIMD workspace and `DeviceModel` keep their own copies, so a model that changed afterwards would
silently disagree with them. Two things replace mutation:

- `Model::with_gravity`, `with_inertia` and `with_inertias` return a new model, with everything derived
  from the inertias recomputed (the 6x6 matrices and ABA's `joint_inertia_tolerance`). Build a new
  `Workspace` or `DeviceModel` for it. This is also how scalar code gives each robot its own values.
- `upload_inertias` and `upload_gravity`, on `simd::Workspace`, `simd::Batch` and `cuda::Batch`, give
  each robot of a batch its own values; they are per-run state like `q` and `v`.
  `clear_parameter_overrides` returns to the model's values and frees the memory. An upload for some
  robots of a `cuda::Batch` sends the changed values in one transfer and copies them into place on the
  device, and it returns once they are there on every stream.
- `with_armature`, `with_damping` and `with_friction` work the same way, per velocity coordinate, with
  `upload_armature`, `upload_damping` and `upload_friction` for values per robot. Unset values are null, so a
  model without them pays only for a pointer check, and values on a model are shared by all robots.

The batched algorithms read inertias through one stride, `robot * stride + body`: zero while all robots
share the model's values, and the number of bodies after an upload. They read the ten numbers of a
`CompactInertia` and rebuild the inertia or its 6x6 matrix where it is used, which costs far less than
reading 392 bytes per body from memory. There is one exception: CUDA's plain ABA has a second kernel
that reads the model's precomputed arrays while no inertias are uploaded, because the compact read makes
it about 10% slower in `double` at large batches, for a reason we have not found.

A batch without uploads allocates nothing. Uploads and storage are robot-major, one robot's bodies being
contiguous (`inertias[robot * num_bodies + body]`). A tree-layout workspace or batch of a
mimic model reads the arrays of its owner, since it has the same bodies. Tail lanes of the last SIMD pack
keep the model's values, so they never look singular.

The SIMD dynamics algorithms run a pack's transforms and its recursion in one job, on one block of scratch
per worker thread. A pack's scratch is then still in cache when it is read back, batches do not go through
memory, and the thread pool wakes once per call. The kinematics queries keep their per-robot state,
and dynamics leaves none to query: it invalidates the workspace's body state, as it always has.

Those jobs also keep the pack's input and output coordinates in a small block per worker
(`detail::PackBlock`), and the recursion reads and updates that block. Loading a pack gathers its robots'
blocks of the caller's robot-major arrays into the lanes (a register transpose), and storing scatters them
back, so the reverse passes, which update their outputs many times, only ever touch the block; large
outputs (dense matrices, Jacobians) go through a per-worker tile with the same transposing flush.

Frame kinematics (`frame_kinematics`, `_jvp`, `_vjp`) reuse the same recursions. Their velocity and acceleration parts are
RNEA's JVP forward passes and VJP reverse passes, seeded at the frames instead of from the force recursion. A pose's
tangent is the frame's local twist, which follows the velocity recursion with `v = dq` and no dependence on `q`, and its
adjoint is one reduction from the frames to the root. `center_of_mass_vjp` is the torques of a uniform acceleration at
the root, since each body's mass sees that through its own Jacobian. None of them needs a dense Jacobian.
`frame_jacobian_jvp`, `body_jacobian_jvp`, `center_of_mass_jacobian_jvp` and their `_vjp` counterparts differentiate the Jacobians themselves without a second-order
tensor: a frame's or a body's in one walk along its chain, and `J_com(q)` in one pass from the root and one back.

`nonlinear_effects`, `generalized_gravity`, the energies and the Coriolis and centroidal products go through one entry point,
`algorithm_core::run_dynamics_product`, selected by the `DynamicsProduct` enumeration, so each backend has one pass per
array layout rather than one per algorithm. They read their velocity fields as pointers, since a product may need
several at once, and borrow `articulated_bias` next to the JVP or VJP arrays. Each CUDA product is its own kernel
instantiation with its own occupancy cache. `coriolis_matrix` runs on the world-frame scratch of `rnea_derivatives`, and
`centroidal_map_columns` on `articulated_inertia` and `crba_composite_inertia`, which holds the nine numbers of an inertia's
rate. `centroidal_dynamics_derivatives` uses the same arrays, plus RNEA's, in one forward and one backward pass. The dense
derivatives of `C`, `A_G` and `dA_G` (`algorithm_core::dense_jvp` and `dense_vjp`) share `coriolis_matrix`'s forward pass
(`dense_world_forward`) and its world-frame scratch, which also holds the tangents of each body's inertia and `B` for the
JVPs; the VJPs keep their adjoints in the composites' slots. A mimic model runs them on its tree layout, with the
cotangents lifted and the results projected. The derivations are in the implementation guide.

A workspace built with an `ExternalThreadTeam` runs these jobs on someone else's threads and starts none of its own.
The team's `parallel` has the signature of OpenMP's `GOMP_parallel`, which is how `articulus.torch` shares PyTorch's
threads instead of competing with them. The whole team is asked for even when the batch has fewer packs than threads,
because OpenMP destroys the threads of a team that shrinks and the framework's next parallel region would have to
start them again; threads beyond the workspace's count take no job, since they have no scratch.

Uploads compute the derived values on the host, so they belong in resets rather than every step;
`cuda::Batch`'s `upload_*_device` compute them on the device instead, from device memory, unvalidated and with no
synchronization (see above). The host uploads
are always validated, and an inertia must be symmetric, since only its upper triangle is kept. `articulus::total_mass(model)` still reports the model's own value; the
center-of-mass algorithms use each robot's masses. See [the benchmarks](../benchmarks/parameters.md)
for the memory and time they cost.
