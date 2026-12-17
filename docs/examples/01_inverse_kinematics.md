# 01. Inverse kinematics

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/01_inverse_kinematics.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/01_inverse_kinematics.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/01_inverse_kinematics.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/01_inverse_kinematics.py){ .md-button }

**Robot:** Franka Emika Panda (`panda`, fixed base, $n_q = 8$, $n_v = 8$)

Move a robot's end-effector frame to a target $\mathrm{SE}(3)$ pose (or 3-D position) by damped Gauss–Newton / Newton–Raphson iteration on the configuration manifold. The C++ and Python versions solve targets sequentially on a Panda arm (with optional `--viewer` animation); the PyTorch and JAX versions solve a batch of $B = 64$ targets in parallel on CPU or CUDA (with JAX fusing all iterations into a single `jax.jit` + `jax.lax.scan` XLA executable).

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/01_ik.mp4" type="video/mp4">
</video>

![Panda SE(3) inverse kinematics quadratic convergence](../assets/examples/01_ik_convergence-light.svg#only-light)
![Panda SE(3) inverse kinematics quadratic convergence](../assets/examples/01_ik_convergence-dark.svg#only-dark)

## Mathematical formulation

Let ${}^W\boldsymbol{T}_F(\boldsymbol{q}) = (\boldsymbol{R}(\boldsymbol{q}), \boldsymbol{p}(\boldsymbol{q})) \in \mathrm{SE}(3)$ be the current pose of frame $F$ and ${}^W\boldsymbol{T}^\star = (\boldsymbol{R}^\star, \boldsymbol{p}^\star)$ be the target pose.

- **World-aligned residual** (used in C++ and Python with `ReferenceFrame::LocalWorldAligned`):

$$
\boldsymbol{e}_{\text{rot}} = \log_{\mathrm{SO}(3)}\!\left(\boldsymbol{R}^\star \boldsymbol{R}(\boldsymbol{q})^{\mathsf T}\right) \in \mathbb{R}^3, \qquad
\boldsymbol{e}_{\text{pos}} = \boldsymbol{p}^\star - \boldsymbol{p}(\boldsymbol{q}) \in \mathbb{R}^3, \qquad
\boldsymbol{e} = \begin{bmatrix}\boldsymbol{e}_{\text{rot}} \\ \boldsymbol{e}_{\text{pos}}\end{bmatrix} \in \mathbb{R}^6.
$$

  A small joint step $\Delta \boldsymbol{q} \in \mathbb{R}^{n_v}$ produces first-order frame twist $\boldsymbol{J}_F^{\text{LWA}}(\boldsymbol{q})\,\Delta\boldsymbol{q} \approx \boldsymbol{e}$, where the top three rows of $\boldsymbol{J}_F^{\text{LWA}}$ are angular velocity and the bottom three rows are linear velocity of the frame origin, both expressed in world-aligned axes.

- **Body-frame $\mathrm{SE}(3)$ logarithm** (used in PyTorch and JAX with `ReferenceFrame.LOCAL` and `log6`):

$$
\boldsymbol{e}_{\text{local}} = \log_{\mathrm{SE}(3)}\!\left({}^W\boldsymbol{T}_F(\boldsymbol{q})^{-1}\,{}^W\boldsymbol{T}^\star\right) \in \mathbb{R}^6, \qquad
\boldsymbol{J}_F^{\text{LOCAL}}(\boldsymbol{q})\,\Delta\boldsymbol{q} \approx \boldsymbol{e}_{\text{local}}.
$$

- **Damped least-squares (Levenberg–Marquardt) update**: Because the arm can be redundant ($n_v > 6$) or near a kinematic singularity, we solve the $m \times m$ SPD normal system ($m = 6$ for full pose, $m = 3$ for position-only) with damping $\lambda > 0$:

$$
\Delta \boldsymbol{q} = \boldsymbol{J}^{\mathsf T}\!\left(\boldsymbol{J}\boldsymbol{J}^{\mathsf T} + \lambda^2 \boldsymbol{I}_m\right)^{-1}\!\boldsymbol{e}, \qquad
\boldsymbol{q} \leftarrow \operatorname{clip}\!\left(\boldsymbol{q} \oplus \Delta\boldsymbol{q},\;\boldsymbol{q}_{\min},\;\boldsymbol{q}_{\max}\right).
$$

  Solving the $6 \times 6$ system $\left(\boldsymbol{J}\boldsymbol{J}^{\mathsf T} + \lambda^2 \boldsymbol{I}\right)\boldsymbol{y} = \boldsymbol{e}$ and forming $\Delta\boldsymbol{q} = \boldsymbol{J}^{\mathsf T}\boldsymbol{y}$ is cheaper than solving the $n_v \times n_v$ system whenever $n_v > 6$ and yields the minimum-norm step in joint space.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `Model<T>` / `arti.Model` | Immutable kinematic/dynamic tree loaded from URDF; exposes `nq()`, `nv()`, `num_frames()`, `frame_index(name)`, `lower_q_limits()`, `upper_q_limits()`. |
| `Workspace<T>` / `arti.Workspace` | Reusable scratch buffer caching body poses so `frame_jacobian` does not recompute forward kinematics. |
| `forward_frame_kinematics(model, ws, q, body_poses, frame_poses)` | Computes world poses ${}^W\boldsymbol{T}_B$ (pass `nullptr` if unneeded) and frame poses ${}^W\boldsymbol{T}_F$ for every frame, populating `ws`. In Python, returns `(body_poses, frame_poses)`. |
| `frame_jacobian(model, ws, frame, J_out, ref)` | Builds the $6 \times n_v$ geometric Jacobian of `frame` from cached poses in `ws`. In C++, `J_out` is **column-major** (`J[6 * col + row]`, rows `0..2` angular, `3..5` linear); in Python / PyTorch / JAX it is `(6, nv)` / `(B, 6, nv)`. |
| `SE3<T>` / `SO3<T>::log()` / `at.log6` / `aj.log6` | Lie-group pose representation and exact logarithmic map to $\mathbb{R}^3$ (rotation vector) or $\mathbb{R}^6$ (twist `[angular, linear]`). |
| `integrate(model, q, dq, dt, q_out)` | Manifold exponential map $\boldsymbol{q} \oplus (\Delta t\,\Delta\boldsymbol{q})$ — adds scalar joints and integrates $\mathrm{SO}(3)$ / $\mathrm{SE}(3)$ joints cleanly on the manifold. |
| `at.make_workspace(model, B, device)` | Allocates a persistent CPU/CUDA batch workspace for `at.frame_pose` and `at.frame_jacobian` across $B$ robots in parallel in PyTorch. |
| `aj.frame_pose` / `aj.frame_jacobian` + `jax.lax.scan` | XLA FFI custom calls in JAX (`articulus.jax`); workspaces are managed automatically per compiled executable so the entire damped Gauss–Newton loop compiles into one XLA kernel sequence on CPU SIMD or CUDA. |

### Core iteration

=== "Python"

    ```python
    --8<-- "examples/python/01_inverse_kinematics.py:ik_step"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/01_inverse_kinematics.cpp:ik_step"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/01_inverse_kinematics.py:ik_step"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/01_inverse_kinematics.py:ik_step"
    ```

Notice how C++ and Python call `forward_frame_kinematics` first and then `frame_jacobian` *without* passing `q` again (`frame_jacobian(model, workspace, frame, ...)` in C++, `frame_jacobian(model, frame, LWA, workspace=workspace)` in Python) — reusing the body poses already stored in `workspace` so only the ancestor chain of `frame` is traversed.

All four implementations start from `neutral(model)` and use the same damping ($\lambda = 10^{-2}$, $\lambda^2 = 10^{-4}$) and step bound ($\|\Delta\boldsymbol{q}\|_\infty \le 0.5$). C++ advances a single `std::mt19937_64(seed)` across targets whereas Python, PyTorch, and JAX seed each target with `seed * 1000 + i`, so C++ draws a different set of reachable targets for the same `--seed`. JAX runs a fixed `iters` count inside `jax.lax.scan`, whereas C++, Python, and PyTorch exit early once $\|\boldsymbol{e}\| < 10^{-9}$.

## Checks

- **C++ / Python:** all targets reach $\|\boldsymbol{e}\| < 10^{-9}$ with fewer than 30 iterations on average (quadratic convergence near the solution).
- **PyTorch / JAX:** all $B = 64$ parallel targets converge below $10^{-3}\,\text{m}$ position error and $10^{-3}\,\text{rad}$ rotation error.

## Options

- `--frame NAME` — target frame (default `panda_ee`, C++ / Python)
- `--targets N` — number of random reachable targets (default `5`, C++ / Python)
- `--position-only` — solve the 3-row position system instead of full 6-D $\mathrm{SE}(3)$ pose (C++ / Python)
- `--seed S` — random seed for target generation (default `3`)
- `--batch B`, `--iters K`, `--device auto|cpu|cuda` (`gpu` also accepted in JAX) — batch size (default `64`), max iterations (default `100`), and device (PyTorch / JAX)
- `--viewer` — animate every IK iteration in the browser (C++ / Python)

## Try it

=== "Python"

    ```sh
    python examples/python/01_inverse_kinematics.py
    python examples/python/01_inverse_kinematics.py --position-only
    python examples/python/01_inverse_kinematics.py --viewer
    ```

=== "C++"

    ```sh
    ./build/articulus_example_01_inverse_kinematics
    ./build/articulus_example_01_inverse_kinematics --position-only
    ./build/articulus_example_01_inverse_kinematics --viewer
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/01_inverse_kinematics.py --batch 64
    ```

=== "JAX"

    ```sh
    python examples/jax/01_inverse_kinematics.py --batch 64
    ```
