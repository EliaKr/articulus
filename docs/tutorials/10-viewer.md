# 10. The viewer

Articulus has a small browser viewer for checking that a URDF loads as intended, watching a simulation,
or debugging a controller. It is a web server inside your program: open the printed address in any
browser, on the same machine or over the network.

![The viewer showing the Go2 quadruped](../assets/viewer/go2.webp)

The viewer is optional: Python wheels include it, and C++ builds need `-DARTICULUS_BUILD_VIEWER=ON`.

## Open a viewer

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/10_viewer.py:open"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/10_viewer.cpp:open"
    ```

The meshes come from the URDF's visual geometry; the viewer serves them to the browser, which caches
them.

## Move the robot

`update(q)` sends a new configuration; the browser shows the latest one. It is cheap enough to call at
every step of a simulation:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/10_viewer.py:animate"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/10_viewer.cpp:animate"
    ```

The viewer only displays configurations: it does not simulate anything itself.

## More than one robot

A scene can hold several models, each placed in the world, and simple shapes (boxes, cylinders,
spheres) that move independently:

![Go2, the Panda arm, a box and a cylinder in one viewer scene](../assets/viewer/multi-robot.webp)

See [Viewer](../guides/viewer.md) and [example 11](../examples/11_multi_robot_viewer.md).

## Where to go from here

You have seen the whole library at a glance. From here:

- [Guides](../guides/index.md): each topic in depth, for C++ and Python.
- [Differentiation](../differentiation/index.md): every derivative, and how to use them in learning and
  optimization.
- [Examples](../examples/index.md): nineteen complete programs, from inverse kinematics to whole-body
  control and policy training.
- [FAQ](../faq.md).
