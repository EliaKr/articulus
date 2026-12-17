# 4. Simulate Your Robot

Full runnable programs (run from the repository root):
[`04_dynamics.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/04_dynamics.py) ·
[`04_dynamics.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/04_dynamics.cpp).

The equations of motion of a robot are

$$
\boldsymbol{M}(\boldsymbol{q})\,\boldsymbol{a} + \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) = \boldsymbol{\tau} + \sum_{B} \boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T} \boldsymbol{\mathcal{F}}_B
$$

| Term | Meaning | Size |
|---|---|---|
| $\boldsymbol{a}$ | the accelerations | `nv` |
| $\boldsymbol{\tau}$ | the joint forces (torques for revolute joints) | `nv` |
| $\boldsymbol{M}(\boldsymbol{q})$ | the mass matrix | `nv` x `nv` |
| $\boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) = \boldsymbol{C}(\boldsymbol{q},\boldsymbol{v})\,\boldsymbol{v} + \boldsymbol{g}(\boldsymbol{q})$ | the Coriolis, centrifugal and gravity terms | `nv` |
| $\boldsymbol{\mathcal{F}}_B$ | an external wrench on body $B$, `(torque, force)` in the body's frame | 6 |
| $\boldsymbol{J}_B(\boldsymbol{q})$ | the Jacobian of body $B$, in its own frame (`LOCAL`) | 6 x `nv` |

Without external forces, the sum vanishes. Contacts enter the same way, except Articulus can solve for the
contact forces directly ([Contacts](../guides/contacts.md), [tutorial 12](11-contacts.md)).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/04_dynamics.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/04_dynamics.cpp:setup"
    ```

## Inverse and forward dynamics

- **RNEA** (inverse dynamics) solves for the generalized forces $\boldsymbol{\tau}$ that produce given accelerations $\boldsymbol{a}$ (what a controller needs):

$$
\boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q})\,\boldsymbol{a} + \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) - \sum_{B} \boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T} \boldsymbol{\mathcal{F}}_B
$$

- **ABA** (forward dynamics) solves for the accelerations $\boldsymbol{a}$ produced by given forces $\boldsymbol{\tau}$ (what a simulator needs):

$$
\boldsymbol{a} = \boldsymbol{M}(\boldsymbol{q})^{-1}\!\left(\boldsymbol{\tau} - \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) + \sum_{B} \boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T} \boldsymbol{\mathcal{F}}_B\right)
$$

Neither algorithm forms $\boldsymbol{M}(\boldsymbol{q})$. Assembling the dense mass matrix costs $O(n_v^2)$, and solving $\boldsymbol{M}\boldsymbol{a} = \boldsymbol{\tau} - \boldsymbol{h}$ by factorizing it costs $O(n_v^3)$. Because a robot is a kinematic tree, RNEA and ABA exploit the tree structure directly through spatial recursions in $O(n)$ time (linear in the number of bodies) — only call `crba` or `inverse_mass_matrix` when you actually need the matrix itself.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/04_dynamics.py:rnea_aba"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/04_dynamics.cpp:rnea_aba"
    ```

For the floating base, the first six entries of $\boldsymbol{\tau}$ are a wrench on the base. A real legged robot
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

`crba` computes $\boldsymbol{M}(\boldsymbol{q})$ with the composite rigid-body algorithm, and `inverse_mass_matrix` computes
$\boldsymbol{M}(\boldsymbol{q})^{-1}$ directly from the articulated-body recursion, without inverting a matrix.

## External forces

External forces are given as one wrench — a `(torque, force)` pair — per body, in that body's frame. Examples are a push, a
payload, or a contact force you computed yourself. RNEA and ABA take them as an extra argument, and they
enter the equation through $\boldsymbol{J}_B^{\mathsf T} \boldsymbol{\mathcal{F}}_B$:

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

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/tutorials/04_free_fall.mp4" type="video/mp4">
</video>

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/04_dynamics.py:simulate"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/04_dynamics.cpp:simulate"
    ```

The semi-implicit Euler step updates the velocity first and moves with the new one, which keeps
energy much better than the explicit order. Articulus has this step built in for both single robots
and batches, with its derivatives ([Simulation steps](../guides/simulation.md)).

## Next

- [Tutorial 5](05-derivatives.md): derivatives.
- [Nonlinear effects, Coriolis and centroidal dynamics](../guides/centroidal.md),
  [Contacts](../guides/contacts.md), [Constrained dynamics](../guides/contacts.md#constrained-dynamics) and
  [Armature, damping and friction](../guides/parameters.md#armature-damping-and-friction).
