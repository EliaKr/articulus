# 11. Contacts and constrained dynamics

A legged robot stands, walks and pushes through its contacts. Articulus handles contacts in two ways:

| | You give | Articulus returns | Functions |
|---|---|---|---|
| **Given forces** | the contact forces $\boldsymbol{\lambda}$ | the dynamics with $\boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda}$ added | `rnea`, `aba` and their derivatives, with `contacts=` |
| **Constrained dynamics** | the contacts that hold | the accelerations **and** the forces that keep the contacts still | `constrained_aba`, `impulse_dynamics` |

Both solve the equation of motion of [tutorial 4](04-dynamics.md), with the contacts' forces as external
forces:

$$
\boldsymbol{M}(\boldsymbol{q})\,\boldsymbol{a} + \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) = \boldsymbol{\tau} + \boldsymbol{J}_c(\boldsymbol{q})^{\mathsf T} \boldsymbol{\lambda}
$$

- $\boldsymbol{J}_c$ is the **contact Jacobian**: one row per force component. For a point contact its rows map $\boldsymbol{v}$ to
  the point's linear velocity.
- $\boldsymbol{\lambda}$ holds the forces of every contact, in the set's order, as the environment applies them to the
  robot.
- The constrained dynamics add a condition: the contacts do not accelerate, $\boldsymbol{J}_c\,\boldsymbol{a} + \dot{\boldsymbol{J}}_c\,\boldsymbol{v} = 0$.
- There is no collision detection. You choose which contacts are active.

Full runnable programs (run from the repository root):
[`12_contacts.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/12_contacts.py) ·
[`12_contacts.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/12_contacts.cpp) ·
[`12_contacts_cuda.cu`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/12_contacts_cuda.cu).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts.cpp:setup"
    ```

## A contact set

A `ContactSet` lists the contacts. Each one is a frame and a kind:

- **`POINT`**: a 3D force at the frame's origin, like a foot on the ground.
- **`WRENCH`**: a 6D wrench, torque first, like a flat foot or a grasp.

The coordinates of each contact are `LOCAL_WORLD_ALIGNED` (world axes at the frame, the default), `LOCAL`
or `WORLD`.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:set"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts.cpp:set"
    ```

## Given forces

When you compute the forces yourself (a spring-damper ground model, a force sensor, a whole-body QP), pass
them to the dynamics. They enter like the external forces of tutorial 4:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:given"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts.cpp:given"
    ```

In C++, `ContactForces` pairs the set with its forces. Body wrenches (`external_forces`) can be given in
the same call, and add to the contacts.

## Constrained dynamics

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/03_contact_sim.mp4" type="video/mp4">
</video>

![Ground-reaction contact forces across all four feet during standing and crouching](../assets/examples/03_contact_forces-light.svg#only-light)
![Ground-reaction contact forces across all four feet during standing and crouching](../assets/examples/03_contact_forces-dark.svg#only-dark)

*From [Example 03 — Floating-base contact simulation](../examples/03_contact_simulation.md): Unitree Go2 standing and crouching on four rigid point contacts under a lateral push.*

When the contacts must hold, `constrained_aba` solves for the accelerations and the forces together:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:constrained"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts.cpp:constrained"
    ```

- **The solver.** The default is a recursive solver: a few passes of ABA, linear in the number of bodies.
  `ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)` (C++: `ConstraintSolver::Direct`) factors the system instead. `result.residual` tells whether it
  converged.
- **Drift.** The condition is on the accelerations, so positions drift slowly in a simulation. Baumgarte
  gains (`Kp`, `Kd` in the settings) pull the contacts back to reference poses.
- **Impacts.** `impulse_dynamics` gives the velocity jump when contacts close.
- **Redundant contacts** (four flat feet, say) have unique accelerations but not unique forces. See
  [Constrained dynamics](../guides/contacts.md#constrained-dynamics) for which forces you get.

## Derivatives

The constrained dynamics have JVPs, VJPs and dense derivatives, like ABA:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:derivatives"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts.cpp:derivatives"
    ```

With given forces, the derivatives of RNEA and ABA include the forces too. The derivatives in $\boldsymbol{\lambda}$
are $-\boldsymbol{J}_c^{\mathsf T}$ for RNEA and $\boldsymbol{M}^{-1}\boldsymbol{J}_c^{\mathsf T}$ for ABA, and the VJPs return $\bar{\boldsymbol{\lambda}}$
when given contacts.

## Many robots: SIMD

A batch takes one contact set for all its robots, and each robot's forces as a `(robots, force_dimension)`
array:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:simd"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts.cpp:simd"
    ```

## Many robots: CUDA

On the GPU, the contact set and the given forces are batch state, like the external forces: upload them
once, and every call uses them until `clear_contacts` (full CUDA C++ program:
[`12_contacts_cuda.cu`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/12_contacts_cuda.cu)):

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:cuda"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts_cuda.cu:cuda"
    ```

- `constrained_aba_cuda` takes and returns CUDA tensors (Python). In C++ it writes into your device arrays.
- Each robot converges on its own; `download_constraint_status` gives every robot's refinements and
  residual.
- In PyTorch, `at.constrained_aba` and `at.rnea`/`at.aba` with contacts are differentiable
  ([PyTorch guide](../guides/pytorch.md#constrained-dynamics)).

## Avoiding copies

The contact set is small and uploaded once; the forces and the state change at every step, so that is
where copies add up. The ways around them are those of tutorials [7](07-simd.md#copies-and-how-to-avoid-them)
and [8](08-cuda.md#copies-and-how-to-avoid-them):

| | Copies | Copy-free |
|---|---|---|
| **SIMD, Python** | forces or state of another dtype, or not C-contiguous | C-contiguous `(robots, force_dimension)` arrays of the model's dtype are read in place |
| **SIMD, C++** | none | `ContactForces` and the `Workspace` overloads take your robot-major pointers |
| **CUDA** | `upload_contact_forces` (host to device), `upload_contact_forces_cuda` (device to device) | `bind(contact_forces=...)`, with the state bound too and the outputs in `out=` |

- **Binding contact arrays** needs the set first: `upload_contacts`, then `bind`. `upload_contacts` and
  `clear_contacts` unbind them, since their size is the set's.
- **Bound forces count as uploaded:** every later call uses them, and writes into them in place are seen by
  the next call (C++: call `invalidate_body_state()` after writing).
- **`contact_force_bar`,** the VJPs' $\bar{\boldsymbol{\lambda}}$, can be bound as an output too.
- **`constrained_aba_cuda`** (Python) / **`constrained_aba`** (C++) on CUDA writes into your arrays already: `out=` in Python, device pointers in C++.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/12_contacts.py:cuda_bind"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/12_contacts_cuda.cu:bind"
    ```

## Next

- [Tutorial 12](12-parameters.md): different masses, gravity and friction for every robot.
- [Contacts and constrained dynamics](../guides/contacts.md): every option and solver detail.
- [Simulation steps](../guides/simulation.md): a whole constrained step, with its derivatives.
