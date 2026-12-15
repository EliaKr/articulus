# 2. Configurations and velocities

A robot's configuration `q` and its velocity `v` are not vectors of the same kind, and for a floating
base they do not even have the same size. Getting this right once saves a lot of debugging later.

Full runnable programs (run from the repository root):
[`02_configurations.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/02_configurations.py) ·
[`02_configurations.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/02_configurations.cpp).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/02_configurations.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/02_configurations.cpp:setup"
    ```

## Two sizes

The free-floating base of Go2 is a rigid-body pose. Articulus stores it in `q` as a unit quaternion
`(w, x, y, z)` followed by a position: 7 numbers for 6 degrees of freedom. Its velocity in `v` is a
twist, `(angular, linear)`, both in the base's own frame: 6 numbers. The 12 leg joints are revolute, one
number each in both. So `nq = 19` and `nv = 18`.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/02_configurations.py:neutral"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/02_configurations.cpp:neutral"
    ```

`neutral` is the identity pose for the base and the middle of the limits for the joints. For a test
or a training set, sample instead:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/02_configurations.py:random"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/02_configurations.cpp:random"
    ```

## Never add a velocity to a configuration

![Manifold integration versus naive Euclidean addition and Go2 nq/nv state layout](../assets/tutorials/02_manifold_integrate-light.svg#only-light)
![Manifold integration versus naive Euclidean addition and Go2 nq/nv state layout](../assets/tutorials/02_manifold_integrate-dark.svg#only-dark)

`q + v * dt` breaks the quaternion: the result is not a unit quaternion any more, and even its direction
is wrong, because the base's angular velocity is in the base frame. `integrate` moves each joint along
its own manifold instead (a rotation for the quaternion, a sum for a revolute joint):

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/02_configurations.py:integrate"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/02_configurations.cpp:integrate"
    ```

## The other direction

`difference(q0, q1)` is the inverse: the velocity, in the layout of `v`, that takes `q0` to `q1` in unit
time. It is what an error between two configurations should be (for a controller, an inverse-kinematics
solver or a cost):

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/02_configurations.py:difference"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/02_configurations.cpp:difference"
    ```

## Why it matters for derivatives

Every derivative "with respect to `q`" in Articulus is taken along these tangent directions, so it has
`nv` columns, not `nq`. A small change `dq` of the configuration is a vector of size `nv`, applied with
`integrate(q, dq, 1)`. [Tutorial 5](05-derivatives.md) uses exactly that to check a derivative.

## Next

- [Tutorial 3](03-kinematics.md): kinematics, frames and Jacobians.
- [Configurations and manifolds](../concepts/configurations.md): every joint's layout, and the derivatives
  of `integrate`, `difference` and `interpolate`.
