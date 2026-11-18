# SIMD batches

Many robots on the CPU: each SIMD lane holds one robot (4 doubles or 8 floats with AVX2), and the packs are spread over worker threads. [Tutorial 7](../tutorials/07-simd.md) is a gentler start.

`simd::Batch<T, Width>` combines the host state and one packed workspace. Each
SIMD lane is one independent robot; bodies and joints are still traversed in
the model's topological order. The default `Width` is the native width for the
scalar type, but it can be specified explicitly for testing or tuning.

```cpp
#include <articulus/simd.hpp>

constexpr int robots = 8;
const auto model = make_model<float>();
articulus::BatchState<float> input(model, robots);

// Fill input.q, input.v, and input.a, one robot's block at a time.
for (int robot = 0; robot < robots; ++robot) {
    input.q_of(robot)[0] = 0.1F * robot;
    input.v_of(robot)[0] = 0.0F;
    input.a_of(robot)[0] = 1.0F;
}

articulus::simd::Batch<float> batch(model, robots, 1);
batch.upload_state(input);                 // host-to-host copy
articulus::simd::rnea(model, batch);       // writes batch.tau_data()

articulus::BatchState<float> output(model, robots);
batch.download_tau(output);                // host-to-host copy
```

The low-level form is useful when application state already lives in flat
arrays and copies should be avoided:

```cpp
articulus::simd::Workspace<float> workspace(model, robots, 1);
articulus::simd::rnea(model, workspace,
    input.q.data(), input.v.data(), input.a.data(), input.tau.data());
```

The façade and low-level forms use the same workspace and algorithms. The
façade's `upload_state` and `download_*` names deliberately match CUDA so an
application can select a backend without changing its state-management code.
On SIMD they are ordinary host copies; for maximum throughput, update the
batch's resident state through `q_data()`, `v_data()`, `a_data()`, and
`tau_data()` directly.

When the application already owns the state arrays, use the non-owning
`BatchView` to avoid the `Batch` state copy entirely:

```cpp
articulus::simd::Workspace<float> workspace(model, robots, 1);
articulus::simd::BatchView<float> batch(model, workspace, input);
articulus::simd::rnea(model, batch);        // reads input, writes input.tau
articulus::simd::aba(model, batch);         // reads input.tau, writes input.a
```

The center of mass and the Jacobian derivatives take the same batch state. `Vec3` outputs are
indexed by robot, matrices are robot-major and column-major per robot like the batched
Jacobians:

```cpp
std::vector<articulus::Vec3<float>> com(robots), vcom(robots), acom(robots);
articulus::simd::center_of_mass(model, batch, com.data(), vcom.data(), acom.data());

std::vector<float> Jcom(3 * model.nv() * robots), dJ(6 * model.nv() * robots);
articulus::simd::center_of_mass_jacobian(model, batch.workspace(), batch.q_data(), Jcom.data());
articulus::simd::body_jacobian_time_derivative(model, batch, body, dJ.data());

// several targets: cache the joint columns and their rates once
articulus::simd::compute_jacobians_time_derivative(model, batch);
articulus::simd::body_jacobian_time_derivative(model, batch.workspace(), body, dJ.data());
```

`BatchView` stores pointers to the supplied `BatchState` (or to caller-owned
robot-major arrays) and does not copy them. Its workspace can either be
owned by the view or supplied by the caller, as above. The referenced state and
workspace must outlive the view.

The optional workspace thread count controls parallel execution across packed
robot groups. `1` is serial, a positive value selects that many participating
threads, and `0` chooses one thread per physical core, capped by the number of packed
groups:

```cpp
articulus::simd::Batch<float> batch(model, robots, 0); // automatic threading
// or: articulus::simd::Workspace<float> workspace(model, robots, 4);
```

Each worker owns no additional robot state and processes complete SIMD groups;
the joint/body recursion inside a group remains in model order. A workspace is
intended for one algorithm call at a time and should be reused by the calling
thread across the simulation or control loop.

## Allocation, memory, and batch size

A SIMD `Workspace` (and the `Batch` that owns one) allocates all of its scratch
and starts its worker threads when it is constructed; a `Batch` also sizes its
Jacobian and external-force buffers then. After that no algorithm call
allocates, at any thread count and for any batch size: forward kinematics,
frame updates, body and frame velocities and accelerations, RNEA, ABA, CRBA,
Jacobians, and the configuration helpers (`integrate`, `difference`,
`interpolate`, `distance`, `zero`, `neutral`, `random_configuration`,
`is_configuration_valid`), including uploading and clearing external forces.
Unlike `rnea`/`aba`, `crba` has no dedicated `Batch` output storage; pass a
caller-owned buffer, sized `model.nv() * model.nv() * batch_size`, the same
way `body_jacobian`/`frame_jacobian` take a caller-owned buffer.
`tests/simd/allocation_tests.cpp` counts every heap allocation, on every thread,
across those calls on a batch whose size is not a multiple of the pack width,
starting with the first call after construction, with 1, 2, and 3 threads, an
automatic thread count, and more threads than packs. The `download_*` methods only fill the
vectors you pass, which must already have the required size.

A trailing partial pack of robots runs through the same packed kernels as the
others (missing lanes are zero-filled and never written back), so a robot's
result does not depend on its position in the batch. `random_configuration`
samples robots serially, in order, from the generator you pass, so a given seed
reproduces the scalar sampler's configurations exactly.

Most of a workspace grows linearly with the batch size: a 4,096-robot `Batch` of
Go2 in double precision on AVX2 takes about 95 MB, or 23 KB per robot, with about
0.8 KB per packed group for each registered frame. Scratch used only inside a
dynamics pass (forces, articulated-body and composite inertias) is held once per
worker instead, so it grows with the thread count and not with the batch. Memory
scales with the number of bodies, and the articulated-body storage is sized by each
joint's degrees of freedom, so one-DoF joints do not pay for a six-DoF worst case.

Algorithms with large outputs (CRBA, the inverse mass matrix, the RNEA and ABA
derivatives, the body, frame and COM Jacobians and their time derivatives, the
Coriolis matrix and the dense configuration Jacobians) write a tile of up to 64
robots into a per-worker staging block first and copy each output entry out as one
contiguous run. Their outputs keep one row of `batch_size` robots per entry, and
written robot by robot such rows evict each other in the cache when they are a
multiple of 4 KiB apart (512, 1,024, 2,048, 4,096, ... robots in double precision).
The workspace reserves that staging at construction when the batch is large enough
for tiles: 1 MB with one worker, 256 KB per worker otherwise (4 MB with 16 workers),
so that the workers' staging stays in their own caches.

The SIMD backend targets batches of up to about 2,000 robots: on the benchmark machine
the time per robot for ABA, RNEA and their JVPs and VJPs stays within about 15% from 64
to 2,048 robots on one core, and falls with eight workers. Full analytical derivatives
rise earlier, above about 1,000 robots. See
[Per-robot parameters](../benchmarks/parameters.md). For thousands of robots,
prefer CUDA.

The SIMD batch takes the wrenches as one flat robot-major array, six values per body
(torque first), the memory of a robot-major array of `SpatialForce`:

```cpp
std::vector<float> external(
    static_cast<std::size_t>(6) * model.num_bodies() * robots);
batch.upload_external_forces(external);
articulus::simd::rnea(model, batch);
batch.clear_external_forces();
```

The SIMD workspace pads the final group with zero-filled lanes. Those tail
lanes are never written to scalar outputs, so arbitrary batch sizes are valid.

SIMD kinematics follows the scalar three-function pattern, operating on every
robot in the batch:

```cpp
std::vector<articulus::SpatialMotion<float>> body_velocities(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SpatialMotion<float>> frame_velocities(
    static_cast<std::size_t>(model.num_frames()) * robots);

articulus::simd::forward_frame_velocities(model, batch,
    body_velocities.data(), frame_velocities.data(),
    articulus::ReferenceFrame::LocalWorldAligned);

std::vector<articulus::SpatialMotion<float>> body_accelerations(
    static_cast<std::size_t>(model.num_bodies()) * robots);
std::vector<articulus::SpatialMotion<float>> frame_accelerations(
    static_cast<std::size_t>(model.num_frames()) * robots);
articulus::simd::forward_frame_accelerations(model, batch,
    body_accelerations.data(), frame_accelerations.data());
```

Use `forward_velocities` or `forward_accelerations` when only body results are
needed. Use `update_frames`, `update_frame_velocities`, or
`update_frame_accelerations` when the corresponding body pass has already been
run in the same workspace. The `Batch` overloads read resident state and the
low-level `Workspace` overloads accept explicit robot-major `q`, `v`, and
`a` arrays.

When only one frame is needed, avoid the all-frame propagation and unpack just
the selected frame:

```cpp
std::vector<articulus::SpatialMotion<float>> tool_velocity(robots);
articulus::simd::forward_velocities(model, batch);
articulus::simd::frame_velocity(
    model, batch, tool_frame, tool_velocity.data(), articulus::ReferenceFrame::LocalWorldAligned);

std::vector<articulus::SpatialMotion<float>> tool_acceleration(robots);
articulus::simd::forward_accelerations(model, batch);
articulus::simd::frame_acceleration(
    model, batch, tool_frame, tool_acceleration.data());
```

The target operation evaluates the selected frame for every robot using SIMD
packed arithmetic; it does not update unrelated frame entries. The output
arrays contain one value per robot, unlike all-frame output, which holds every
frame of robot 0, then every frame of robot 1, and so on.

## Python

```python
import articulus.batch as batch

ws = batch.BatchWorkspace(model, batch_size=256, threads=4)      # threads: 1 = serial, 0 = one per physical core
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(256)])   # (batch, nq)
tau = batch.rnea(ws, Q, V, A)                                     # (batch, nv)
M = batch.crba(ws, Q)                                             # (batch, nv, nv)
J = batch.frame_jacobian(ws, Q, foot)                             # (batch, 6, nv)
```

**The batch is the first axis.** State arrays are `(batch, dim)`: `q` is `(batch, nq)`, `v`, `a` and `tau` are
`(batch, nv)`, and robot `i`'s row is what the single-robot function takes. That is the library's own layout
(robot-major; the SIMD kernels pack several robots into a register internally), which makes the arrays
C-contiguous and lets the bindings read inputs in place and return outputs as zero-copy views of freshly allocated
buffers (each call returns a new array), with no packing or unpacking. Use `Q = np.stack(qs)` to build a batch, and
`Q[i]` for robot `i`; `articulus.torch` takes the same layout as tensors. An array in another layout, such as a
transposed one, is a strided view: it is converted with a copy.

External-force arrays are `(batch, num_bodies, 6)`, flat storage
`external_forces[(robot * num_bodies + body) * 6 + component]`, so a C-contiguous NumPy array is passed
to the SIMD kernels zero-copy. As with all inputs, a different dtype or layout is converted by the
array caster.

Outputs follow the same rule: matrices are `(batch, n, n)`, Jacobians `(batch, rows, cols)` (strided views of each
robot's column-major Jacobian), poses `(batch, num_bodies, 4, 4)` (converted from the library's pose structs, so
this one is a copy), spatial motions `(batch, num_bodies, 6)`, center of mass `(batch, 3)`. A Jacobian cotangent is
any `(batch, rows, cols)` array; one with the strides of a Jacobian output (column-major per robot) is read in
place.
Available: `forward_kinematics`, `forward_velocities`, `forward_accelerations`, `body_jacobian`, `frame_jacobian`, the
two `*_time_derivative`, `center_of_mass`, `center_of_mass_jacobian` (+ its derivative), the cached-state
functions above, `nonlinear_effects`, `generalized_gravity`, `potential_energy` and `kinetic_energy` (energies are
`(batch,)`), `coriolis_matrix`, `centroidal_map`, `centroidal_map_time_variation`,
`centroidal_dynamics_derivatives`, their matrix-free products as in the C++ API (`coriolis_matvec`,
`centroidal_momentum`, `centroidal_map_transpose_matvec`, ... with their `_jvp` and `_vjp`; 6-vectors are `(batch, 6)`), `rnea`, `aba`, `crba`, `inverse_mass_matrix`, `rnea_derivatives`, `aba_derivatives`, `integrate`,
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

q_next, dq_next = arti.batch.integrate_jvp(workspace, q, v, dt, dq, dv)   # (batch, nq), (batch, nv)
```

The batch versions take `(batch, dims)` arrays, `dt` and `alpha` shared by the batch, and return `alpha_bar` per robot
and the Jacobians as `(batch, nv, nv)`. On CUDA they are `integrate_cuda`, `difference_cuda`, `interpolate_cuda` and
their `_jvp_cuda`, `_vjp_cuda` and `_derivatives_cuda` forms on `(batch, dims)` tensors (see "Tensors in, tensors
out" below). `difference` is discontinuous where a joint's relative rotation reaches $\pi$; the derivatives there are
those of the branch returned. For autograd, use `at.integrate`, `at.difference` and `at.interpolate` (below).
