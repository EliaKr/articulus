# 06. JVP: Gauss–Newton through contacts

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/06_jvp_gauss_newton_contacts.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/06_jvp_gauss_newton_contacts.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/06_jvp_gauss_newton_contacts.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/06_jvp_gauss_newton_contacts.py){ .md-button }

**Robot:** Unitree Go2 (`go2`, floating base, $n_q = 19$, $n_v = 18$, 4 point foot contacts)

Tune a $k = 30$ parameter standing balance controller (`log_kp`, `log_kd`, `k_base`) on a floating-base Unitree Go2 quadruped with four rigid point foot contacts under randomized lateral pushes using **forward-mode multi-tangent JVP** (`constrained_step_jvp`) and **Levenberg–Marquardt**, with **constant $O(1)$ memory in the rollout horizon $T$**. The 5.0 s rollout below shows Go2 performing three smooth vertical CoM squats while absorbing two opposing lateral torso pushes (orange arrow) with all four foot contact forces (green arrows) staying strictly inside their $\mu = 0.6$ friction cones.

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/06_jvp_go2.mp4" type="video/mp4">
</video>

![Levenberg–Marquardt balance objective across iterations](../assets/examples/06_jvp_lm-light.svg#only-light)
![Levenberg–Marquardt balance objective across iterations](../assets/examples/06_jvp_lm-dark.svg#only-dark)

## Mathematical formulation

Let $\boldsymbol{\theta} \in \mathbb{R}^k$ ($k = 2n_j + 6 = 30$) be the controller parameters. At each timestep $t = 0, \dots, T-1$, we define a vector residual $\boldsymbol{r}_t(\boldsymbol{\theta}) \in \mathbb{R}^m$ combining base $\mathrm{SE}(3)$ pose error, base velocity, joint effort, and Coulomb friction-cone excess across the four feet:

$$
\boldsymbol{r}_t = \begin{bmatrix}
5.0\,\log_{\mathrm{SE}(3)}\!\left({}^W\boldsymbol{T}_{b,t+1}^{-1}\,{}^W\boldsymbol{T}_{b,\text{ref}}\right) \\
0.5\,\boldsymbol{v}_{b,t+1} \\
0.02\,(\boldsymbol{\tau}_{j,t} - \boldsymbol{\tau}_{\text{eq}}) \\
0.35\,\max\!\left(\boldsymbol{0},\;\sqrt{\lambda_{f,x}^2 + \lambda_{f,y}^2 + \varepsilon} - \mu \max(\lambda_{f,z}, 0)\right)_{f=1..4}
\end{bmatrix}, \qquad
F(\boldsymbol{\theta}) = \frac{1}{2 B T} \sum_{b=1}^{B} \sum_{t=0}^{T-1} \|\boldsymbol{r}_{b,t}(\boldsymbol{\theta})\|_2^2.
$$

Instead of storing an autograd tape over $T$ steps (which scales as $O(T)$ in memory), **forward-mode AD** pushes all $k$ parameter tangent directions $\dot{\boldsymbol{\theta}}_1, \dots, \dot{\boldsymbol{\theta}}_k = \boldsymbol{e}_1, \dots, \boldsymbol{e}_k$ forward simultaneously through the implicit KKT contact system:

$$
\begin{bmatrix}
\boldsymbol{M} & -\boldsymbol{J}_c^{\mathsf T} \\
\boldsymbol{J}_c & \boldsymbol{0}
\end{bmatrix}
\begin{bmatrix}
\delta\dot{\boldsymbol{v}}^{(d)} \\
\delta\boldsymbol{\lambda}^{(d)}
\end{bmatrix}
=
\begin{bmatrix}
\delta\boldsymbol{\tau}^{(d)} - \delta\boldsymbol{h}^{(d)} + \delta(\boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda})^{(d)} \\
-\delta(\dot{\boldsymbol{J}}_c\boldsymbol{v})^{(d)} - K_d\,\delta(\boldsymbol{J}_c\boldsymbol{v})^{(d)} - K_p\,\delta\boldsymbol{e}_c^{(d)}
\end{bmatrix}, \qquad d = 1, \dots, k.
$$

Because the KKT matrix on the left-hand side depends only on the primal state $(\boldsymbol{q}_t, \boldsymbol{v}_t)$, **all $k$ tangents share a single Delassus / constrained-dynamics factorization per robot per step** via `TangentGroup` (C++), `tangent_group=k` (Python), `at.tangent_group(k)` (PyTorch), or automatically under `jax.vmap(jax.jvp(...))` (JAX)!

From the per-step residual Jacobian $\boldsymbol{J}_{b,t} = \frac{\partial \boldsymbol{r}_{b,t}}{\partial \boldsymbol{\theta}} \in \mathbb{R}^{m \times k}$, we accumulate the Gauss–Newton normal equations **on the fly** and immediately discard $(\boldsymbol{r}_{b,t}, \boldsymbol{J}_{b,t})$:

$$
\boldsymbol{H} = \frac{1}{B T} \sum_{b,t} \boldsymbol{J}_{b,t}^{\mathsf T} \boldsymbol{J}_{b,t}, \qquad
\boldsymbol{g} = \frac{1}{B T} \sum_{b,t} \boldsymbol{J}_{b,t}^{\mathsf T} \boldsymbol{r}_{b,t}, \qquad
\left(\boldsymbol{H} + \gamma\left(\operatorname{diag}(\boldsymbol{H}) + \boldsymbol{I}_k\right)\right)\Delta\boldsymbol{\theta} = -\boldsymbol{g}.
$$

Memory is therefore strictly **$O(1)$ in horizon length $T$** (verified directly on CUDA across a $4\times$ longer horizon!).

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `JvpWorkspace<T>(model)` | Reusable C++ scratch buffer for forward-mode contact and dynamics JVPs (`constrained_step_jvp`, `aba_jvp`, `rnea_jvp`). |
| `TangentGroup<T>(k, dq, dv, dtau)` | Packages $k$ tangent directions stored contiguously as `(k, nv)` so `constrained_step_jvp` performs **one** primal pass + contact factorization and solves all $k$ tangent right-hand sides together. |
| `SE3<T>::log_jvp` / `arti.manifold.se3_log6_jvp` | Exact analytical JVP of $\log_{\mathrm{SE}(3)}(\boldsymbol{T}_2^{-1}\boldsymbol{T}_1)$ on the Lie group. |
| `arti.batch.constrained_step_jvp(..., tangent_group=k)` | Pure-Python SIMD batch JVP taking primals `(B, nq/nv)` and grouped tangents `(B*k, nv)`, returning the 7-tuple `(q_next, v_next, lam, dq_next, dv_next, dlam, info)`. |
| `at.tangent_group(k)` | PyTorch context manager paired with `torch.autograd.forward_ad.dual_level()`. Inside `with torch.no_grad(), fwad.dual_level(), at.tangent_group(k):`, every `at.constrained_step` call automatically shares one primal factorization across each group of $k$ dual rows. |
| `at.cuda_graph(jvp_fn, params)` | Captures the entire $T$-step multi-tangent JVP rollout into a single CUDA graph on GPU in PyTorch so each Levenberg–Marquardt iteration replays with zero Python or kernel-launch overhead. |
| `jax.vmap(jax.jvp)` + `aj.constrained_step` | In JAX (`articulus.jax`), calling `jax.vmap(jax.jvp(...), out_axes=(None, 0))` per step inside `jax.lax.scan` passes unbatched primals with $k$ batched tangents, lowering directly to Articulus's multi-tangent `TangentGroup(k)` FFI kernels while accumulating $\boldsymbol{J}^{\mathsf T}\boldsymbol{J}$ and $\boldsymbol{J}^{\mathsf T}\boldsymbol{r}$ in the scan carry with $O(1)$ horizon memory. |

### Multi-tangent contact JVP

=== "Python"

    ```python
    --8<-- "examples/python/06_jvp_gauss_newton_contacts.py:jvp_step"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/06_jvp_gauss_newton_contacts.cpp:jvp_step"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/06_jvp_gauss_newton_contacts.py:jvp_step"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/06_jvp_gauss_newton_contacts.py:jvp_step"
    ```

### Levenberg–Marquardt update

=== "Python"

    ```python
    --8<-- "examples/python/06_jvp_gauss_newton_contacts.py:lm_step"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/06_jvp_gauss_newton_contacts.cpp:lm_step"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/06_jvp_gauss_newton_contacts.py:lm_step"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/06_jvp_gauss_newton_contacts.py:lm_step"
    ```

## Checks

- Forward-mode gradient $\boldsymbol{J}^{\mathsf T}\boldsymbol{r}$ matches central finite differences with relative error $< 10^{-4}$.
- Levenberg–Marquardt reduces the multi-robot balance objective by more than $25\%$ in 8 iterations.
- On CUDA (PyTorch), verifies constant peak VRAM across a $4\times$ longer horizon (`ratio < 1.25x`).
- Note: Python, PyTorch, and JAX share `np.random.default_rng(seed)` for the push schedule and produce identical iteration-by-iteration costs; C++ uses `std::mt19937_64(seed)`, producing a different random push set with comparable objective reduction.

## Options

- `--batch B` — number of robots / push scenarios (default `8`)
- `--threads N` — CPU worker threads (C++ / Python / JAX CPU, default `0` = automatic)
- `--steps T`, `--iters K`, `--dt DT`, `--seed S` — horizon, LM iterations, timestep, RNG seed
- `--device auto|cpu|cuda` (`gpu` also accepted in JAX) — device selection (PyTorch / JAX); `--no-cuda-graph` disables `at.cuda_graph` (PyTorch)

## Try it

=== "Python"

    ```sh
    python examples/python/06_jvp_gauss_newton_contacts.py --batch 8 --steps 30 --iters 8
    ```

=== "C++"

    ```sh
    ./build/articulus_example_06_jvp_gauss_newton_contacts --batch 8 --steps 30 --iters 8
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/06_jvp_gauss_newton_contacts.py --batch 8 --steps 30 --iters 8
    ```

=== "JAX"

    ```sh
    python examples/jax/06_jvp_gauss_newton_contacts.py --batch 8 --steps 30 --iters 8
    ```
