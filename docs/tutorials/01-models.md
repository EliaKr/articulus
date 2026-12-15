# 1. Models, URDF, and MJCF

A `Model` holds everything about a robot that does not change while it moves: its bodies and the tree
they form, the joints between them, their inertias, the frames attached to them, and gravity. Every
algorithm takes the model as its first argument.

Full runnable programs (run from the repository root):
[`01_models.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/01_models.py) ·
[`01_models.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/01_models.cpp).

## Load a URDF

![The Unitree Go2 quadruped model loaded from URDF](../assets/viewer/go2.webp)

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/01_models.py:load"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/01_models.cpp:load"
    ```

URDF files of mobile robots usually describe only the legs and the body; the six degrees of freedom of
the body in the world are the simulator's business. `free_floating_base` adds them as one SE(3) joint
between the world and the root link. A robot bolted to the ground (an arm) leaves it off.

## Load an MJCF (MuJoCo XML)

Articulus loads MuJoCo XML (`.xml` / `<mujoco>`) models into the exact same `Model` type, supporting
`<include>`, `<default>` / `childclass` inheritance, `<site>` frames, `<actuator>` effort limits,
`inertiafromgeom`, and `<freejoint/>`:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/01_models.py:load_mjcf"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/01_models.cpp:load_mjcf"
    ```

Unlike URDF, mobile robots in MJCF usually declare their own `<freejoint/>` in `<worldbody>`, so
`load_mjcf("assets/mjcf/go2/go2.xml")` already produces a floating-base model (`nq = 19`, `nv = 18`)
without needing `free_floating_base=True`.

## What is in a model

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/01_models.py:inspect"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/01_models.cpp:inspect"
    ```

```text
body  0 universe   joint fixed    q[-1] v[-1]
body  1 base       joint se3      q[0] v[0]
body  2 FL_hip     joint revolute q[7] v[6]
body  3 FL_thigh   joint revolute q[8] v[7]
...
```

- **Bodies** are numbered so that a parent comes before its children. Body 0 is the fixed world (the
  *universe*).
- **Every body has one joint** to its parent. Its coordinates start at `q_index[body]` in the
  configuration `q` and at `v_index[body]` in the velocity `v`. The free-floating base takes 7 entries of
  `q` (a quaternion and a position) but only 6 of `v` (an angular and a linear velocity): that is why
  `nq = 19` and `nv = 18`. [Tutorial 2](02-configurations.md) is about this difference.
- **Gravity** is part of the model, `(0, 0, -9.81)` by default.

## Frames

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/01_models.py:frames"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/01_models.cpp:frames"
    ```

URDF links connected by fixed joints (a foot, a camera, or a sensor) do not move relative to their parent,
so the loader merges them into the parent body and keeps each one as a **frame**, which is simply a named
placement attached to that body. Frames are where you ask for positions, velocities, and Jacobians
([tutorial 3](03-kinematics.md)). The loader also adds one frame per visual and collision geometry.

## Build a model in code

Models do not have to come from a file. A double pendulum swinging about the y axis:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/01_models.py:build"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/01_models.cpp:build"
    ```

`add_body(name, parent, joint, placement, inertia)` places the joint frame relative to the parent's frame
(at zero joint position), and the inertia is given at the body's center of mass, in the body frame.

## Next

- [Tutorial 2](02-configurations.md): configurations and velocities.
- [Models, URDF, and MJCF](../guides/models.md) in the guides: every loader option, mimic joints, the joint types.
