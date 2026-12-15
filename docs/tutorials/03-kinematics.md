# 3. Kinematics, frames and Jacobians

Kinematics answers where everything is, how fast it moves, and how it accelerates, given `q`, `v`, and `a`.

Full runnable programs (run from the repository root):
[`03_kinematics.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/03_kinematics.py) ·
[`03_kinematics.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/03_kinematics.cpp).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/03_kinematics.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/03_kinematics.cpp:setup"
    ```

## Poses

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/03_kinematics.py:poses"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/03_kinematics.cpp:poses"
    ```

- **Python:** poses are 4x4 homogeneous matrices `[R p; 0 1]`.
- **C++:** poses are `SE3` values, with `.rotation` and `.translation`.
- **Both:** these are poses in the world. The columns of `R` are the frame's axes.

## Velocities

A spatial velocity has an angular and a linear part, in that order everywhere in Articulus. It can be
expressed in three ways (`ReferenceFrame`):

| Python (`ReferenceFrame`) | C++ (`ReferenceFrame`) | axes | linear velocity of |
|---|---|---|---|
| `LOCAL` | `Local` | the frame's own | the frame's origin |
| `LOCAL_WORLD_ALIGNED` | `LocalWorldAligned` | the world's | the frame's origin |
| `WORLD` | `World` | the world's | the point at the world origin |

`LOCAL_WORLD_ALIGNED` is usually what you want for a foot or an end effector: "how fast does the foot
move, in world coordinates".

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/03_kinematics.py:frame_kinematics"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/03_kinematics.cpp:velocity"
    ```

- **Python:** a velocity is 6 numbers, `(angular, linear)`.
- **C++:** a velocity is a `SpatialMotion`, with `.angular` and `.linear` `Vec3` parts.

## Accelerations

Given `q`, `v`, and generalized accelerations `a`, `forward_accelerations` computes the spatial
acceleration of every body, and `frame_acceleration` (C++) or `frame_kinematics(..., a)` (Python)
returns the spatial acceleration of specific frames in any `ReferenceFrame`:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/03_kinematics.py:accelerations"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/03_kinematics.cpp:accelerations"
    ```

- **Spatial acceleration:** these are spatial accelerations (the time derivative of the spatial
  velocity, not classical point acceleration; in `LOCAL_WORLD_ALIGNED`, classical linear acceleration
  adds $\boldsymbol{\omega} \times \boldsymbol{v}$).
- **No gravity:** accelerations assume a stationary fixed root (gravity is not included).
- **C++:** `frame_acceleration` returns a `SpatialMotion` just like `frame_velocity`.

## Jacobians

![Forward kinematics, center of mass, foot Jacobian columns, and ReferenceFrame conventions](../assets/tutorials/03_go2_kinematics-light.svg#only-light)
![Forward kinematics, center of mass, foot Jacobian columns, and ReferenceFrame conventions](../assets/tutorials/03_go2_kinematics-dark.svg#only-dark)

A frame's Jacobian `J` (6 x `nv`) maps the robot's velocity to the frame's: `J v` is the frame velocity,
in the same reference frame.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/03_kinematics.py:jacobian"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/03_kinematics.cpp:jacobian"
    ```

In C++ the Jacobian is column-major, `J[6 * column + row]`: each column is one coordinate's motion.
In Python you can also pass a list of frame (or body) indices — e.g.
`arti.frame_jacobian(model, q, feet, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)` — to get all
`(len(feet), 6, nv)` Jacobians in a single shared traversal (and the same works for `articulus.batch`
and `articulus.torch`, as well as `articulus.cuda.frame_jacobian_cuda` / `body_jacobian_cuda`, which
return a flat `(robots, len(feet) * nv * 6)` CUDA tensor; the host-NumPy `articulus.cuda.frame_jacobian`
wrapper takes a single frame index).
`tutorial::times_columns` and `tutorial::allclose` are small helpers of the tutorial programs
([`tutorial.hpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/tutorial.hpp)),
not part of Articulus.

## The center of mass

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/03_kinematics.py:com"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/03_kinematics.cpp:com"
    ```

## Reuse the work: the workspace

Every function that takes `q` recomputes the kinematics from scratch. When you need several things at
the same state, compute the poses once into a **workspace** and query it. With `compute_jacobians`, each
Jacobian then only transforms what is specific to its frame:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/03_kinematics.py:workspace"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/03_kinematics.cpp:workspace"
    ```

In C++ you always pass a workspace; in Python every model has a default one, and you pass your own with
`workspace=` to cache results or to use the model from several threads (one workspace per thread).
[Workspaces](../concepts/workspaces.md) explains what each kind of workspace holds.

## Next

- [Tutorial 4](04-dynamics.md): dynamics.
- [One robot on the CPU](../guides/cpu.md): every kinematics function, the Jacobian time derivatives.
- [Frames and conventions](../concepts/frames.md): the exact conventions of poses, motions and forces.
