# Per-robot parameters

Different physical parameters for every robot of a batch, for domain randomization, system identification
or robust control, without a model per robot. [Tutorial 12](../tutorials/12-parameters.md) is a gentler
start.

| Parameter | Per robot | Upload |
|---|---|---|
| inertias (mass, center of mass, rotational inertia) | one per body | `upload_inertias` |
| gravity | a 3-vector | `upload_gravity` |
| armature | `nv` values | `upload_armature` |
| damping | `nv` values | `upload_damping` |
| friction and its velocity scale | `nv` values each | `upload_friction` |

- **Not per robot:** link placements, joint axes and the topology.
- **Everything uses them:** every dynamics, derivative and center-of-mass algorithm of the batch.
  `total_mass(model)` still reports the model's own value.

## The same values for every robot

=== "Python"

    ```python
    moon = model.with_gravity(np.array([0.0, 0.0, -1.62]))
    heavier = model.with_inertia(body, payload)       # or with_inertias(all of them)
    ```

=== "C++"

    ```cpp
    const articulus::Model<double> moon = model.with_gravity({ 0.0, 0.0, -1.62 });
    const articulus::Model<double> heavier = model.with_inertia(body, payload_inertia);
    ```

- **A new model,** with everything derived from the inertias recomputed. Build a new `Workspace` or
  `DeviceModel` for it.
- **Why not change the model in place?** A model is shared across workspaces and threads, and the SIMD
  workspace and `DeviceModel` keep their own copies, so a model changed afterwards would silently disagree
  with them.

## Values per robot

=== "Python"

    ```python
    ws.upload_inertias(mass, com, inertia_com)        # (robots, nb), (robots, nb, 3), (robots, nb, 3, 3)
    ws.upload_gravity(gravity)                        # (robots, 3)
    ws.upload_armature(armature)                      # (robots, nv)

    ws.upload_gravity(gravity[done], robots=done)     # a reset of some robots; the others keep theirs
    ws.clear_parameter_overrides()                    # back to the model's values
    ```

=== "C++"

    ```cpp
    batch.upload_inertias(inertias);           // inertias[robot * num_bodies + body]
    batch.upload_gravity(gravity);             // one Vec3 per robot
    batch.upload_armature(armature);           // armature[robot * nv + coordinate]

    batch.upload_inertias(robots, some_inertias); // some_inertias[i * num_bodies + body] for robots[i]
    batch.clear_parameter_overrides();            // back to the model's values; frees the memory
    ```

- **Where:** `BatchWorkspace` and `cu.Batch` (Python); `simd::Batch`, `simd::Workspace` and `cuda::Batch`
  (C++).
- **Layout:** robot-major, one robot's bodies (or coordinates) contiguous. `inertia_com` is about the center
  of mass.
- **Checks:** masses not negative, inertias symmetric (only the upper triangle is kept), everything finite,
  `robots` in the batch and not repeated.
- **Cost:** the derived values are computed on the host, so uploads belong in resets, not in every step.
  The first upload allocates (`ws.parameter_override_bytes` reports how much); a batch without uploads
  allocates nothing. [The benchmarks](../benchmarks/parameters.md) have the costs.
- **CUDA:** a partial upload sends its changed values in one transfer, and returns once they are in place
  on every stream.

## From device memory

=== "Python"

    ```python
    cuda_batch.upload_inertias_cuda(mass, com, inertia_com)   # (count, nb), (count, nb * 3), (count, nb * 9)
    cuda_batch.upload_gravity_cuda(gravity, robots=robots)    # robots: a CUDA int32 tensor; all when omitted
    cuda_batch.upload_armature_cuda(armature)                 # also _damping_cuda, _friction_cuda: (count, nv)
    ```

=== "C++"

    ```cpp
    // robots = nullptr: every robot (count = batch size); all device pointers
    batch.upload_inertias_device(mass, com, inertia_com, robots, count, stream);
    batch.upload_gravity_device(gravity, robots, count, stream);   // gravity[i * 3 + axis]
    batch.upload_armature_device(armature, robots, count, stream); // armature[i * nv + coordinate]
    batch.upload_friction_device(friction, velocity_scale, robots, count, stream);
    ```

- **A device-to-device copy:** the values are copied from your arrays into the batch's per-robot arrays,
  by one small kernel. Gravity, armature, damping and friction are copied row by row; the inertias are
  converted from 13 numbers per body (mass, center, 3x3 inertia) to the 10 the kernels read.
- **After the first upload, no host transfer and no synchronization:** the kernel is ordered on `stream`,
  and can be captured in a CUDA graph.
- **No checks:** the values are not validated, and a robot outside the batch is skipped.
- **The first upload** of any per-robot parameter allocates the batch's arrays and fills them once with the
  model's values, from the host (so perform one upload before capturing a CUDA graph).
- **Not zero-copy:** unlike the state, parameters cannot be bound to your arrays yet. Every change goes
  through an upload.

## In PyTorch

```python
ws = at.make_workspace(model, batch_size, device="cuda")
at.upload_gravity(ws, gravity)                   # CUDA tensors stay on the GPU
a = at.aba(model, q, v, tau, workspace=ws)       # differentiable, with each robot's gravity
```

See [PyTorch](pytorch.md#different-parameters-per-robot).
