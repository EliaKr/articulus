# Frames and conventions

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
frame. We write this pose as ${}^{P}\!T_C$, with the superscript naming the
target/expression frame and the subscript naming the source frame:

$$
{}^{P}\!\mathbf{x}
  ={}^{P}\!R_C\,{}^{C}\!\mathbf{x}+{}^{P}\!\mathbf{t}_C.
$$

Here $P$ and $C$ denote parent and child frames. The superscript on a vector
identifies its expression frame. Thus a rotation mapping parent-expressed
components into child-expressed components is written
${}^{C}\!R_P$, as in
${}^{C}\!\boldsymbol{\omega}={}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega}$.

The same convention is used for body poses in `Workspace::pose` and registered
frame poses in `Workspace::frame_pose`. Body zero is the fixed root.

`SpatialTransform<T>` is the Featherstone-style motion transform associated with
that pose. For ${}^{P}\!T_C=({}^{P}\!R_C,{}^{P}\!t_C)$, it stores:

$$
{}^{C}\!R_P=({}^{P}\!R_C)^{T},
\qquad {}^{P}\!r_C={}^{P}\!t_C.
$$

`apply_motion` maps a spatial motion represented in parent coordinates into the
child coordinates:

$$
{}^{C}\!\boldsymbol{\omega}
  ={}^{C}\!R_P\,{}^{P}\!\boldsymbol{\omega},
\qquad
{}^{C}\!\mathbf{v}
  ={}^{C}\!R_P
\left({}^{P}\!\mathbf{v}-{}^{P}\!r_C\times
{}^{P}\!\boldsymbol{\omega}\right).
$$

`apply_force_to_parent` performs the dual child-force to parent-force mapping.
This is why a separate spatial transform type is useful even though `SE3` is
the user-facing pose type: dynamics propagation needs the motion and force
actions, not only point-pose composition.

`FrameModelView` stores a fixed frame attached to a body. Its `Xframe` is
${}^{F}\!X_B$, mapping spatial quantities from body coordinates into frame
coordinates; its associated pose is ${}^{B}\!T_F$. Adding frames does not add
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
derivations are in `articulus_math.pdf` (Section "Center of mass and Jacobian time derivatives"); the points that matter
when using or extending them are:

- All COM quantities are in the world frame. The universe (body $0$) carries no mass, so mass
  welded to it is excluded, as in Pinocchio; an unmerged fixed-joint body hanging from the
  universe is an ordinary body and is counted.
- The COM Jacobian is $3\times n_v$ (`J[3 * k + r]`). With subtree mass $m_j$ and moment
  $\mu_j=\sum_i m_i p_i$ and world-origin joint column $s_k=(\omega_k,v_{0,k})$, column
  $k$ is $(m_jv_{0,k}+\omega_k\times\mu_j)/M$, gathered in one backward pass.
- A world-origin column moves as $\dot{s}_k=V_j\times s_k$, with $V_j$ the world-origin velocity of the
  joint's body. The body/frame derivative uses `dJ = ds/dt` for `World`, the product rule with
  the target-origin velocity for `LocalWorldAligned`, and
  $\dot J_k^T=({}^{T}\!V_j-{}^{T}\!V_T)\times J_k^T$ for `Local`. In every
  convention $J a+\dot Jv=d(Jv)/dt$ for $\dot q=v$.
- Mimic joints: a mimic body's column, scaled by its multiplier, is added to its source's, so the
  results have the public `nv` columns.
- The overloads taking $(q,v)$ compute the poses and velocities. The overloads without them read
  the workspace and require valid poses (COM Jacobian) or valid poses and velocities (every
  derivative), and a valid joint-Jacobian cache is reused.
- `compute_jacobians_time_derivative` is the counterpart of `compute_jacobians`: it caches the
  world column $s_k$ and its rate $\dot{s}_k=V_j\times s_k$ for every joint (`Workspace::joint_jacobian_rate`,
  the SIMD workspace's and the CUDA batch's equivalents), building the Jacobian cache first. The
  derivative queries that read the workspace, and the COM Jacobian derivative, use it when valid and
  otherwise compute the cross product per column; both caches are dropped together by any new poses,
  velocities or accelerations (`Workspace::has_jacobian_rates()`).
- The algorithms live in `algorithm/detail/core/{center_of_mass,jacobian_time_derivative}.hpp`
  behind `CenterOfMassContext` and `JacobianDerivativeContext` on each backend. The `Workspace`
  owns three per-body scratch arrays (subtree mass, moment and moment rate); the CUDA `Batch`
  allocates them, and its result buffers, on first use and tracks a validity flag per result.
