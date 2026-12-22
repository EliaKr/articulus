# 03. Floating-base contact simulation

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/03_contact_simulation.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/03_contact_simulation.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/03_contact_simulation.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/03_contact_simulation.py){ .md-button }

**Robot:** Unitree Go2 / A1 (`go2` default, `a1` optional; floating base, $n_q = 19$, $n_v = 18$, 4 point foot contacts)

Simulate a floating-base Unitree Go2 (or A1) quadruped standing and crouching on four rigid point foot contacts (`FL_foot`, `FR_foot`, `RL_foot`, `RR_foot`) while absorbing a lateral push on its base, using `ContactSet` and `constrained_step`.

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/03_contact_sim.mp4" type="video/mp4">
</video>

![Go2 total vertical ground reaction force and Baumgarte foot drift](../assets/examples/03_contact_forces-light.svg#only-light)
![Go2 total vertical ground reaction force and Baumgarte foot drift](../assets/examples/03_contact_forces-dark.svg#only-dark)

## Mathematical formulation

With $n_c = 4$ rigid 3-D point contacts ($m = 12$ scalar constraints), the constrained forward dynamics solve the KKT saddle-point system for generalized acceleration $\dot{\boldsymbol{v}} \in \mathbb{R}^{n_v}$ and contact forces $\boldsymbol{\lambda} \in \mathbb{R}^m$:

$$
\begin{bmatrix}
\boldsymbol{M}(\boldsymbol{q}) & -\boldsymbol{J}_c(\boldsymbol{q})^{\mathsf T} \\
\boldsymbol{J}_c(\boldsymbol{q}) & \boldsymbol{0}
\end{bmatrix}
\begin{bmatrix}
\dot{\boldsymbol{v}} \\ \boldsymbol{\lambda}
\end{bmatrix}
=
\begin{bmatrix}
\boldsymbol{\tau} - \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) + \boldsymbol{J}_{\text{ext}}^{\mathsf T}\boldsymbol{f}_{\text{ext}} \\
-\dot{\boldsymbol{J}}_c(\boldsymbol{q}, \boldsymbol{v})\boldsymbol{v} - K_d\,\boldsymbol{J}_c(\boldsymbol{q})\boldsymbol{v} - K_p\,\boldsymbol{e}_c(\boldsymbol{q})
\end{bmatrix},
$$

followed by semi-implicit Euler integration on the configuration manifold:

$$
\boldsymbol{v}_{t+1} = \boldsymbol{v}_t + \Delta t\,\dot{\boldsymbol{v}}_t, \qquad
\boldsymbol{q}_{t+1} = \boldsymbol{q}_t \oplus (\Delta t\,\boldsymbol{v}_{t+1}).
$$

- **Baumgarte stabilization** ($K_p, K_d$): damps contact-velocity drift ($\boldsymbol{J}_c \boldsymbol{v}$) and position drift ($\boldsymbol{e}_c$) so feet remain pinned to the ground over long horizons.
- **Two exact solvers** selectable via `ConstraintSettings.solver`:
  - `Direct`: forms the Delassus operator $\boldsymbol{G} = \boldsymbol{J}_c \boldsymbol{M}^{-1} \boldsymbol{J}_c^{\mathsf T}$ (via `crba` / `aba`) and solves $\boldsymbol{G}\boldsymbol{\lambda} = \boldsymbol{b}$ via Cholesky.
  - `Recursive`: proximal iteration whose inner solve is an $O(N_b)$ ABA pass with contact inertias added to the bodies, without forming $\boldsymbol{M}$.
- **Static equilibrium sanity check**: during quiet standing ($\dot{\boldsymbol{v}} \approx \boldsymbol{0}$), the vertical ground reaction forces must sum to total robot weight: $\sum_{i=1}^{4} \lambda_{i,z} \approx m_{\text{total}} g$.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `ContactSet<T>(model, contacts)` | Compiles a list of `{ frame_index, ContactKind, ReferenceFrame }` descriptors (`Point` = 3-D linear force, `Wrench` = 6-D `[moment, force]`). Exposes `force_dimension()` ($= 12$ here). |
| `ConstraintSettings<T>` | Configures `solver` (`Direct` or `Recursive`), Baumgarte gains `Kp` and `Kd`, and solver `tolerance`. |
| `constrained_step(...)` | Advances $(\boldsymbol{q}, \boldsymbol{v})$ by `dt` under joint torques $\boldsymbol{\tau}$ and optional body-frame `external_forces`, returning $(\boldsymbol{q}_{t+1}, \boldsymbol{v}_{t+1}, \boldsymbol{\lambda}_t)$ (and solver diagnostics in Python). |
| `at.Configuration.from_blocks` / `aj.Configuration.from_blocks` | PyTorch and JAX manifold containers packing the floating-base `SE3` (`[qw, qx, qy, qz, px, py, pz]`) and joint array into a single differentiable state passed to `at.constrained_step` / `aj.constrained_step` (fused inside `jax.lax.scan` in JAX). |
| Floating-base `q` layout | Indices `0..3` are unit quaternion `(w, x, y, z)`, indices `4..6` are base position `(x, y, z)` (`q[6]` is base height), and `7..nq-1` are actuated joints. Indices `0..5` of `v` and `tau` are the unactuated 6-D base twist/wrench (`tau[0..5] = 0`). |

### Contact setup

=== "Python"

    ```python
    --8<-- "examples/python/03_contact_simulation.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/03_contact_simulation.cpp:setup"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/03_contact_simulation.py:setup"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/03_contact_simulation.py:setup"
    ```

### Constrained step with external push

=== "Python"

    ```python
    --8<-- "examples/python/03_contact_simulation.py:step"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/03_contact_simulation.cpp:step"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/03_contact_simulation.py:step"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/03_contact_simulation.py:step"
    ```

## Checks

- Maximum foot drift stays below $5\,\text{mm}$ over the full standing + crouching + push rollout.
- Quiet-standing $\sum_{i=1}^4 \lambda_{i,z}$ matches $m_{\text{total}} g$ within $5\%$.
- Base height stays strictly above $0.15\,\text{m}$ after the lateral base push.

## Options

- `--robot go2|a1` — quadruped model (default `go2`, C++ / Python)
- `--solver direct|recursive` — Delassus Cholesky vs recursive proximal ABA solver (default `direct`)
- `--seconds T`, `--dt DT` — rollout duration (default `2.0`) and timestep (default `0.002`)
- `--batch B`, `--device auto|cpu|cuda` (`gpu` also accepted in JAX) — parallel batch size (default `16`) and device (PyTorch / JAX)
- `--viewer` — watch the quadruped stand, crouch, and absorb the push in a browser (C++ / Python)

## Try it

=== "Python"

    ```sh
    python examples/python/03_contact_simulation.py --solver direct
    python examples/python/03_contact_simulation.py --solver recursive --viewer
    ```

=== "C++"

    ```sh
    ./build/articulus_example_03_contact_simulation
    ./build/articulus_example_03_contact_simulation --solver recursive --viewer
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/03_contact_simulation.py --batch 16 --solver direct
    ```

=== "JAX"

    ```sh
    python examples/jax/03_contact_simulation.py --batch 16 --solver direct
    ```
