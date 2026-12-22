# Frames, conventions and state layout

The value types, the frame and transform conventions, and the conventions of the center of mass and Jacobian time derivatives. They are part of the API.

## Scalar and fixed-size math

All public numerical types are templates over a scalar `T`. The core currently
uses small value types so the same algorithms can be compiled for `float`,
`double`, and device code:

| Type | Representation |
| --- | --- |
| `Vec2<T>` | `x, y` |
| `Vec3<T>` | `x, y, z` |
| `Mat3<T>` | nine row-major scalar values |
| `Quaternion<T>` | `(w, x, y, z)`, scalar first |
| `SO2<T>` | an angle scalar |
| `SO3<T>` | a `Mat3<T>` rotation matrix |
| `SE2<T>` | `SO2<T> rotation`, then `Vec2<T> translation` |
| `SE3<T>` | `SO3<T> rotation`, then `Vec3<T> translation` |

`Mat3` is the right storage for the hot-path rotation representation: applying
a rotation to a vector is nine multiplies/adds and has no quaternion normalization
or quaternion-product overhead. Quaternions are used for `SO(3)` and `SE(3)` joint
configuration storage because four scalars avoid the redundancy of nine matrix
entries. Conversion at the boundary normalizes the quaternion and produces a
matrix for repeated spatial operations. This separates compact configuration
storage from the representation that is efficient for repeated vector/action
computations.

The math wrappers in `articulus::math` provide host/device-compatible elementary
functions. Core algorithms do not allocate memory during an operation.

`articulus::math::constants<T>` is the shared numerical policy for a scalar
type. It provides the correctly rounded `pi`, the machine `epsilon`,
`sqrt_epsilon`, the `small_angle_squared` and `near_pi_squared` manifold
thresholds, and a `finite_difference_step`. These values are derived from `T`,
so float code does not inherit double-sized thresholds while double code keeps
its available precision. Algorithms and tests use these constants instead of
defining their own copies.

## Frames and transforms

An `SE3` value is a pose that maps a point from a child frame into its parent
frame. We write this pose as ${}^{P}\!\boldsymbol{T}_C$, with the superscript naming the
target/expression frame and the subscript naming the source frame:

$$
{}^{P}\!\boldsymbol{x}
  ={}^{P}\!\boldsymbol{R}_C\,{}^{C}\!\boldsymbol{x}+{}^{P}\!\boldsymbol{t}_C.
$$

Here $P$ and $C$ denote parent and child frames. The superscript on a vector
identifies its expression frame. Thus a rotation mapping parent-expressed
components into child-expressed components is written
${}^{C}\!\boldsymbol{R}_P$, as in
${}^{C}\!\boldsymbol{\omega}={}^{C}\!\boldsymbol{R}_P\,{}^{P}\!\boldsymbol{\omega}$.

The same convention is used for body poses in `Workspace::pose` and registered
frame poses in `Workspace::frame_pose`. Body zero is the fixed root.

`SpatialTransform<T>` is the Featherstone-style motion transform associated with
that pose. For ${}^{P}\!\boldsymbol{T}_C=({}^{P}\!\boldsymbol{R}_C,{}^{P}\!\boldsymbol{t}_C)$, it stores:

$$
{}^{C}\!\boldsymbol{R}_P=({}^{P}\!\boldsymbol{R}_C)^{\mathsf T},
\qquad {}^{P}\!\boldsymbol{r}_C={}^{P}\!\boldsymbol{t}_C.
$$

`apply_motion` maps a spatial motion represented in parent coordinates into the
child coordinates:

$$
{}^{C}\!\boldsymbol{\omega}
  ={}^{C}\!\boldsymbol{R}_P\,{}^{P}\!\boldsymbol{\omega},
\qquad
{}^{C}\!\boldsymbol{\nu}
  ={}^{C}\!\boldsymbol{R}_P
\left({}^{P}\!\boldsymbol{\nu}-{}^{P}\!\boldsymbol{r}_C\times
{}^{P}\!\boldsymbol{\omega}\right).
$$

`apply_force_to_parent` performs the dual child-force to parent-force mapping.
This is why a separate spatial transform type is useful even though `SE3` is
the user-facing pose type: dynamics propagation needs the motion and force
actions, not only point-pose composition.

`FrameModelView` stores a fixed frame attached to a body. Its `Xframe` is
${}^{F}\!\boldsymbol{X}_B$, mapping spatial quantities from body coordinates into frame
coordinates; its associated pose is ${}^{B}\!\boldsymbol{T}_F$. Adding frames does not add
configuration or tangent coordinates.

Spatial vectors use angular-first ordering everywhere:

```text
SpatialMotion = [angular; linear]
SpatialForce  = [torque; force]
Twist6        = [angular; linear]
```

This is also the row ordering of Articulus Jacobians. A Jacobian is $6\times n_v$,
column-major, with rows $0$--$2$ angular and rows $3$--$5$ linear.

## Center of mass and Jacobian time derivatives

`center_of_mass.hpp` and `jacobian_time_derivative.hpp` add `total_mass`, `center_of_mass`
(position, velocity, classical acceleration), `center_of_mass_jacobian`,
`center_of_mass_jacobian_time_derivative`, and `body_/frame_jacobian_time_derivative`. The
derivations are in [articulus_math.pdf](../articulus_math.pdf) (Section "Center of mass and Jacobian time derivatives"); the points that matter
when using or extending them are:

- All COM quantities are in the world frame. The universe (body $0$) carries no mass, so mass
  welded to it is excluded, as in Pinocchio; an unmerged fixed-joint body hanging from the
  universe is an ordinary body and is counted.
- The COM Jacobian is $3\times n_v$ (`J[3 * k + r]`). With subtree mass $m_j$ and moment
  $\boldsymbol{h}_j=\sum_i m_i \boldsymbol{p}_i$ and world-origin joint column $\boldsymbol{\mathcal{S}}_k=(\boldsymbol{\omega}_k,\boldsymbol{v}_{0,k})$, column
  $k$ is $(m_j\boldsymbol{v}_{0,k}+\boldsymbol{\omega}_k\times\boldsymbol{h}_j)/M$, gathered in one backward pass.
- A world-origin column moves as $\dot{\boldsymbol{\mathcal{S}}}_k=\boldsymbol{\mathcal{V}}_j\times \boldsymbol{\mathcal{S}}_k$, with $\boldsymbol{\mathcal{V}}_j$ the world-origin velocity of the
  joint's body. The body/frame derivative uses `dJ = ds/dt` for `World`, the product rule with
  the target-origin velocity for `LocalWorldAligned`, and
  $\dot{\boldsymbol{J}}_k^T=({}^{T}\!\boldsymbol{\mathcal{V}}_j-{}^{T}\!\boldsymbol{\mathcal{V}}_T)\times \boldsymbol{J}_k^T$ for `Local`. In every
  convention $\boldsymbol{J} \boldsymbol{a}+\dot{\boldsymbol{J}}\boldsymbol{v}=d(\boldsymbol{J}\boldsymbol{v})/dt$ for $\dot{\boldsymbol{q}}=\boldsymbol{v}$.
- Mimic joints: a mimic body's column, scaled by its multiplier, is added to its source's, so the
  results have the public `nv` columns.
- The overloads taking $(\boldsymbol{q},\boldsymbol{v})$ compute the poses and velocities. The overloads without them read
  the workspace and require valid poses (COM Jacobian) or valid poses and velocities (every
  derivative), and a valid joint-Jacobian cache is reused.
- `compute_jacobians_time_derivative` is the counterpart of `compute_jacobians`: it caches the
  world column $\boldsymbol{\mathcal{S}}_k$ and its rate $\dot{\boldsymbol{\mathcal{S}}}_k=\boldsymbol{\mathcal{V}}_j\times \boldsymbol{\mathcal{S}}_k$ for every joint (`Workspace::joint_jacobian_rate`,
  the SIMD workspace's and the CUDA batch's equivalents), building the Jacobian cache first. The
  derivative queries that read the workspace, and the COM Jacobian derivative, use it when valid and
  otherwise compute the cross product per column; both caches are dropped together by any new poses,
  velocities or accelerations (`Workspace::has_jacobian_rates()`).
- The algorithms live in `algorithm/detail/core/{center_of_mass,jacobian_time_derivative}.hpp`
  behind `CenterOfMassContext` and `JacobianDerivativeContext` on each backend. The `Workspace`
  owns three per-body scratch arrays (subtree mass, moment and moment rate); the CUDA `Batch`
  allocates them, and its result buffers, on first use and tracks a validity flag per result.

**C++ API reference:** [Spatial algebra](../reference/cpp/articulus/spatial.md), [Math](../reference/cpp/articulus/math.md).

## State layout {#state-layout}

Where every number lives: the joint layouts that make up `q` and `v`, and the robot-major layout of every
batch array.

### One robot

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

#### Joint kinds in Python

`model.joint_kinds` names each body's joint (`"revolute"`, `"so3"`, `"se3"`, ...).

- **Manifold joints** (`so3`, `se2`, `se3`) need a pose wrapper in an `at.Configuration`
  ([PyTorch](../guides/pytorch.md#differentiable-dynamics-pytorch)).
- **SE(2) counts too,** although its `nq == nv`: its translation is coupled to its rotation, so a plain
  per-coordinate gradient would be wrong at a nonzero angle.

### Batches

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

### Inside the backends

Only the loads and stores see the caller's arrays. Inside, each backend keeps its own layout:

- **SIMD** packs 4 or 8 robots into each register, one robot per lane, and walks the bodies in model order.
  The last pack is padded with zero lanes that are never written back.
- **CUDA** adapts its execution regime to batch size and model size: for small and medium batches it assigns
  a warp (`WarpPerItem`) or thread block (`BlockPerItem`) per robot in shared memory using a static
  `TreeSchedule`; for large batches it switches to one robot per thread (`ThreadPerItem`) over coalesced
  environment-fastest scratch (with `BlockScratch` shared-memory overlays for ABA and its JVP/VJP).
- **The `DeviceModel`** holds device copies of the model's arrays, including the limits and the numeric
  joint data. Joint names stay on the host.
