---
hide:
  - toc
---

# Core & Modeling

How Articulus represents robots, configuration manifolds, reference frames, contacts, dynamics, simulation steps, and per-robot physical parameters — with Python and C++ side by side.

<div class="grid cards" markdown>

-   :material-file-tree: **Models, URDF & MJCF**

    ---

    Load URDF and MJCF files, add floating bases, inspect bundled robots, or build articulated models in code.

    [:octicons-arrow-right-24: Read guide](../guides/models.md)

-   :material-axis-arrow: **Configurations & manifolds**

    ---

    Lie-group configuration spaces ($\mathrm{SO}(3)$, $\mathrm{SE}(2)$, $\mathrm{SE}(3)$), `integrate`, `difference`, and `interpolate`.

    [:octicons-arrow-right-24: Read guide](configurations.md)

-   :material-grid: **Frames & state layout**

    ---

    `LOCAL` vs. `LOCAL_WORLD_ALIGNED` vs. `WORLD` conventions, spatial vectors, joint coordinate ordering, and robot-major batch layouts.

    [:octicons-arrow-right-24: Read guide](frames.md)

-   :material-memory: **Workspaces**

    ---

    Zero-allocation scratch workspaces, cached kinematics queries, and thread-safe reuse across scalar, SIMD, and CUDA.

    [:octicons-arrow-right-24: Read guide](workspaces.md)

-   :material-link-variant: **Mimic joints**

    ---

    Closed-form kinematic and dynamic coupling for gripper and parallel-bar mimic joints across every algorithm and derivative.

    [:octicons-arrow-right-24: Read guide](mimic.md)

-   :material-orbit: **Centroidal & Coriolis dynamics**

    ---

    Nonlinear effects $\boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v})$, gravity, Coriolis matrix, energies, and centroidal momentum & maps.

    [:octicons-arrow-right-24: Read guide](../guides/centroidal.md)

-   :material-shoe-print: **Contacts & constrained dynamics**

    ---

    `ContactSet`, external contact forces in RNEA/ABA, `constrained_aba`, `impulse_dynamics`, Delassus, and Direct vs. Recursive solvers.

    [:octicons-arrow-right-24: Read guide](../guides/contacts.md)

-   :material-play-speed: **Simulation steps**

    ---

    Fused semi-implicit Euler steps (`step`, `constrained_step`) and their analytical derivatives across CPU, SIMD, CUDA, PyTorch, and JAX.

    [:octicons-arrow-right-24: Read guide](../guides/simulation.md)

-   :material-tune-variant: **Per-robot parameters & SysID**

    ---

    Domain randomization (inertias, placements, gravity), armature/damping/friction, parameter differentiation, and Log-Cholesky SPD inertias.

    [:octicons-arrow-right-24: Read guide](../guides/parameters.md)

</div>
