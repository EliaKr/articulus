# 4. Dynamics

The equations of motion of a robot are

$$
M(q)\,a + h(q, v) = \tau + \sum_{B} J_B(q)^{\mathsf T} F_B
$$

| Term | Meaning | Size |
|---|---|---|
| $a$ | the accelerations | `nv` |
| $\tau$ | the joint forces (torques for revolute joints) | `nv` |
| $M(q)$ | the mass matrix | `nv` x `nv` |
| $h(q, v) = C(q,v)\,v + g(q)$ | the Coriolis, centrifugal and gravity terms | `nv` |
| $F_B$ | an external wrench on body $B$, `(torque, force)` in the body's frame | 6 |
| $J_B(q)$ | the Jacobian of body $B$, in its own frame (`LOCAL`) | 6 x `nv` |

Without external forces the sum is zero. Contacts are external forces too, but forces that Articulus can
compute for you ([Contacts](../guides/contacts.md), [lesson 11](11-contacts.md)).

## Inverse and forward dynamics

- **RNEA** (inverse dynamics) computes the forces $\tau$ that produce given accelerations: what a
  controller needs.
- **ABA** (forward dynamics) computes the accelerations $a$ that given forces produce: what a simulator
  needs.

Both run in time linear in the number of bodies, without ever forming $M$.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/04_dynamics.py:rnea_aba"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/04_dynamics.cpp:rnea_aba"
    ```

For the floating base, the first six entries of $\tau$ are a wrench on the base. A real legged robot
cannot produce it without contacts ([Contacts](../guides/contacts.md)); for now, it is the force a
"hand of god" would apply.

## The terms of the equation

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/04_dynamics.py:terms"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/04_dynamics.cpp:terms"
    ```

`crba` computes $M(q)$ with the composite rigid-body algorithm, and `inverse_mass_matrix` computes
$M(q)^{-1}$ directly from the articulated-body recursion, without inverting a matrix.

## External forces

A wrench on a body is one `(torque, force)` pair per body, in that body's frame. Examples are a push, a
payload, or a contact force you computed yourself. RNEA and ABA take them as an extra argument, and they
enter the equation through $J_B^{\mathsf T} F_B$:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/04_dynamics.py:external"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/04_dynamics.cpp:external"
    ```

## A first simulation

ABA and `integrate` are all a simulator needs. With no torques and nothing to stand on, Go2 falls:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/04_dynamics.py:simulate"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/04_dynamics.cpp:simulate"
    ```

The semi-implicit Euler step updates the velocity first and moves with the new one, which keeps
energy much better than the explicit order. Articulus has this step built in for batches, with its
derivatives ([Simulation steps](../guides/simulation.md)).

## Next

- [Lesson 5](05-derivatives.md): derivatives.
- [Nonlinear effects, Coriolis and centroidal dynamics](../guides/centroidal.md),
  [Contacts](../guides/contacts.md), [Constrained dynamics](../guides/constrained-dynamics.md) and
  [Armature, damping and friction](../guides/joint-dynamics.md).
