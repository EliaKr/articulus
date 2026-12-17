# 13. Watch It in Your Browser

Articulus has a small browser viewer for checking that a URDF loads as intended, watching a simulation,
or debugging a controller. Because it runs as an embedded web server inside your program, you simply open
the printed address in any local browser, or connect remotely over an SSH tunnel that forwards the same
port ([Viewer](../guides/viewer.md)).

![The viewer showing the Go2 quadruped](../assets/viewer/go2.webp)

The viewer is included in the Python wheels and prebuilt Linux packages, and can be enabled in C++ source
builds with `-DARTICULUS_BUILD_VIEWER=ON`.

Full runnable programs (run from the repository root):
[`11_viewer.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/11_viewer.py) ·
[`11_viewer.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/11_viewer.cpp).

## Open a viewer

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/11_viewer.py:open"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/11_viewer.cpp:open"
    ```

The meshes come from the URDF's visual geometry; the viewer serves them to the browser, which caches
them.

## Move the robot

`update(q)` sends a new configuration; the browser shows the latest one. It is cheap enough to call at
every step of a simulation:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/11_viewer.py:animate"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/11_viewer.cpp:animate"
    ```

The viewer only displays configurations: it does not simulate anything itself.

## More than one robot

A scene holds several models, each placed in the world, and simple shapes (boxes, cylinders, spheres)
that move independently:

![Go2, the Panda arm, a box and a cylinder in one viewer scene](../assets/viewer/multi-robot.webp)

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/09_multi_robot.mp4" type="video/mp4">
</video>

*From [Example 09 — Multi-robot viewer](../examples/09_multi_robot_viewer.md): animated multi-robot scene in the browser viewer.*

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/11_viewer.py:scene"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/11_viewer.cpp:scene"
    ```

- **Models** are numbered in the order you give them, **objects** too. An update names them by index.
- **An update** carries any mix of model configurations, model placements (`model_pose`) and object poses.
  The browser applies it as one change.
- [Viewer](../guides/viewer.md) lists every shape and option, and [example 09](../examples/09_multi_robot_viewer.md)
  is a complete program.

## Next

- [Viewer](../guides/viewer.md): every shape and option of the browser viewer.

## Where to go from here

You have seen the whole library at a glance. From here:

- [User guide](../guides/index.md): deep-dive guides on modeling, dynamics, backends, and ML frameworks.
- [Differentiation](../differentiation/index.md): dense derivatives, JVPs, VJPs, and coverage across backends.
- [Examples](../examples/index.md): eleven complete applications, from inverse kinematics to contact-rich policy training.
- [Mathematics](../mathematics/index.md): the 12-lesson *Robot dynamics from scratch* course, algorithm references, and formal PDFs.
