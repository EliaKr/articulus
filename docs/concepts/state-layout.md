# State layout

Where every number lives: the joint layouts that make up `q` and `v`, and the robot-major layout of every
batch array.

## One robot

`q` and `v` concatenate the joints' coordinates, body by body, in the order the bodies were added (parents
first). `a` and `tau` have the layout of `v`.

| Joint | `q` | `v`, `a`, `tau` | `(nq, nv)` |
|---|---|---|---|
| fixed | none | none | `(0, 0)` |
| revolute | an angle, accumulating turns | a rate | `(1, 1)` |
| continuous (SO(2)) | an angle in $[-\pi, \pi]$ | a rate | `(1, 1)` |
| prismatic | a position | a rate | `(1, 1)` |
| screw | an angle | a rate | `(1, 1)` |
| cylindrical | rotation, translation | angular, linear | `(2, 2)` |
| 3D translation | `translation[3]` | `linear[3]` | `(3, 3)` |
| SO(3), spherical | quaternion `(w, x, y, z)` | `angular[3]` | `(4, 3)` |
| SE(2), planar | angle, `translation[2]` | angular, `linear[2]` | `(3, 3)` |
| SE(3), free | quaternion `(w, x, y, z)`, `translation[3]` | `angular[3]`, `linear[3]` | `(7, 6)` |

- **Where a joint starts:** `q_index[body]` and `v_index[body]`; `-1` for fixed and mimic joints.
- **Velocities of SO(3), SE(2) and SE(3)** are in the body's own frame.
- **A floating base** comes first: `q[0:4]` is its quaternion, `q[4:7]` its position, `v[0:3]` and
  `v[3:6]` its angular and linear velocity. So `nq = nv + 1`.
- **Mimic joints** own no coordinates ([Mimic joints](mimic.md)).
- [Configurations and manifolds](configurations.md) explains how each joint moves.

### Joint kinds in Python

`model.joint_kinds` names each body's joint (`"revolute"`, `"so3"`, `"se3"`, ...).

- **Manifold joints** (`so3`, `se2`, `se3`) need a pose wrapper in an `at.Configuration`
  ([PyTorch](../guides/pytorch.md#differentiable-dynamics-pytorch)).
- **SE(2) counts too,** although its `nq == nv`: its translation is coupled to its rotation, so a plain
  per-coordinate gradient would be wrong at a nonzero angle.

## Batches

Every batch array, on SIMD and CUDA, in C++ and Python, is **robot-major**: robot `r`'s block is exactly
what the single-robot function reads or writes, at `r` times its size. That is the layout of a `(robots, dims)`
NumPy array or tensor.

| Array | Index |
|---|---|
| `q` | `q[robot * nq + coordinate]` |
| `v`, `a`, `tau` | `v[robot * nv + coordinate]` |
| external forces | `forces[(robot * num_bodies + body) * 6 + component]`, torque first, in the body's frame |
| contact forces | `lambda[robot * force_dimension + entry]` |
| mass matrix, derivatives | `M[(robot * nv + row) * nv + column]`, row-major per robot |
| Jacobians | `J[(robot * nv + column) * 6 + row]`, column-major per robot like one robot's |
| body and frame poses or motions | `out[robot * num_bodies + body]`, every body of robot 0, then robot 1, ... |
| one frame's motion | `out[robot]` |
| center of mass | `com[robot * 3 + axis]` |
| per-robot parameters | `inertias[robot * num_bodies + body]`, `values[robot * nv + coordinate]` |

- **`BatchState<T>`** holds `q`, `v`, `a` and `tau` this way. `q_of(robot)`, `v_of(robot)`, ... point at one
  robot's block.
- **Python shapes:** matrices `(robots, nv, nv)`, Jacobians `(robots, 6, nv)`, body poses
  `(robots, num_bodies, 4, 4)` (`frame_kinematics` returns `(robots, frames, 12)`, row-major rotation then
  translation), motions `(robots, num_bodies, 6)`. CUDA `*_cuda` tensors flatten each robot:
  `(robots, nv * nv)`, `(robots, num_bodies * 12)`.
- **Any external buffer in this layout** (a PyTorch tensor, a simulator's array) can be the batch's own:
  `simd::BatchView` borrows it, and `cuda::Batch::bind` reads and writes it in place.

## Inside the backends

Only the loads and stores see the caller's arrays. Inside, each backend keeps its own layout:

- **SIMD** packs 4 or 8 robots into each register, one robot per lane, and walks the bodies in model order.
  The last pack is padded with zero lanes that are never written back.
- **CUDA** runs one robot per thread, with structure-of-arrays scratch on the device. For small batches,
  ABA and its JVP and VJP keep each robot's scratch in shared memory instead.
- **The `DeviceModel`** holds device copies of the model's arrays, including the limits and the numeric
  joint data. Joint names stay on the host.
