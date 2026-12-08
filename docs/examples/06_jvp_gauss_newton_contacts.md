# 06. JVP: constant-memory Gauss–Newton through contacts

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/06_jvp_gauss_newton_contacts.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/06_jvp_gauss_newton_contacts.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/06_jvp_gauss_newton_contacts.py){ .md-button }

Available in C++ (`articulus::TangentGroup<double>` + `constrained_step_jvp`), pure Python/SIMD
(`articulus.batch.constrained_step_jvp(..., tangent_group=k)`), and PyTorch
(`torch.autograd.forward_ad` + `at.tangent_group(k)` + `at.cuda_graph`).

## The big picture

Nonlinear least-squares solvers such as Gauss–Newton and Levenberg–Marquardt (LM) minimize a sum of squared
residuals over a $T$-step trajectory,

$$
\min_{\boldsymbol{\theta}\in\mathbb{R}^k} \frac{1}{2 B T} \sum_{b=1}^{B}\sum_{t=1}^{T}
\|\boldsymbol{r}_{b,t}(\boldsymbol{\theta})\|_2^2,
$$

and need the Gauss–Newton normal equations

$$
\boldsymbol{J}^{\mathsf T}\boldsymbol{J}
= \frac{1}{B T}\sum_{b,t}\boldsymbol{J}_{b,t}^{\mathsf T}\boldsymbol{J}_{b,t},
\qquad
\boldsymbol{J}^{\mathsf T}\boldsymbol{r}
= \frac{1}{B T}\sum_{b,t}\boldsymbol{J}_{b,t}^{\mathsf T}\boldsymbol{r}_{b,t},
$$

where $\boldsymbol{J}_{b,t} = \partial\boldsymbol{r}_{b,t}/\partial\boldsymbol{\theta} \in \mathbb{R}^{m \times k}$.

With reverse-mode AD (BPTT), computing $\boldsymbol{J}$ requires storing the entire $T$-step rollout tape (VRAM grows
linearly with $T$) and running $m$ separate backward passes per step (or forming per-step dense Jacobians).
With **forward-mode AD (JVP)**, we instead push $k$ parameter tangents alongside the simulation inside
`torch.no_grad()` and accumulate $\boldsymbol{J}^{\mathsf T}\boldsymbol{J}$ and $\boldsymbol{J}^{\mathsf T}\boldsymbol{r}$
**on the fly** at every step — **zero autograd tape** and **constant GPU memory regardless of horizon length $T$**.

This example puts that to work on a floating-base Go2 quadruped standing on four point contacts under randomized
lateral base pushes, tuning $k = 30$ feedback gains (`log_kp`, `log_kd`, and base posture feedback) with
Levenberg–Marquardt.

## Walkthrough

**The setup.** Load Go2 with a floating base (`nq = 19`, `nv = 18`, 12 actuated joints) and attach four point contacts
at the feet in `LOCAL_WORLD_ALIGNED` coordinates. `ConstraintSettings(solver=DIRECT, Kp=100, Kd=20)` solves the
constrained dynamics directly with Baumgarte stabilization, and a single workspace of size `B` is allocated once:

```python
robot = common.load_robot("go2", free_floating_base=True)
model = robot.model
feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
contacts = arti.ContactSet(
    model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
)
settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
ws = at.make_workspace(model, args.batch, device=device)
```

> **`at.make_workspace(model, batch_size, device=device)`** — pre-allocates reusable dynamics scratch buffers for
> `B` robots. Crucially, even when we propagate `k` tangents per robot (`B * k` rows), the workspace stays size `B`
> because `at.tangent_group(k)` shares robot `b`'s primal factorization across all `k` of its tangents.

**Sharing one contact factorization across all $k$ tangents.** To evaluate the full $m \times k$ residual Jacobian
in a single forward sweep, we repeat each robot's primal state $k$ times (`repeat_interleave(k, dim=0)`) so that
robot $b$'s $k$ tangent copies sit contiguously at rows $b k, \dots, b k + k - 1$, and seed row $b k + j$ with the
$j$-th unit parameter vector $\boldsymbol{e}_j$:

```python
q0_g = q0.repeat_interleave(k, dim=0)
v0_g = v0.repeat_interleave(k, dim=0)
base_ref_g = at.SE3.from_value(base_ref.value.repeat_interleave(k, dim=0))
p_primal = params.unsqueeze(0).repeat(B * k, 1)
p_tangent = torch.eye(k, device=device, dtype=dtype).repeat(B, 1)

with torch.no_grad(), fwad.dual_level(), at.tangent_group(k):
    q_d = at.Configuration.from_blocks(
        model,
        at.SE3.from_value(q0_g[:, :7]),
        fwad.make_dual(q0_g[:, 7:], torch.zeros(B * k, nj, device=device, dtype=dtype)),
    )
    v_d = fwad.make_dual(v0_g, torch.zeros(B * k, nv, device=device, dtype=dtype))
    p_d = fwad.make_dual(p_primal, p_tangent)
```

> **`at.tangent_group(k)`** — tells Articulus's CUDA forward-mode ops (`at.constrained_step`, `at.log6`, etc.) that
> every consecutive block of `k` rows shares the same primal state and contact factorization. Instead of factoring
> the articulated inertia and contact Delassus matrix `B * k` times, Articulus factors them **`B` times** and runs
> `k` lightweight tangent sweeps against the shared factorization.

**Differentiating through contacts and accumulating on the fly.** At each time step, the feedback law reads the
floating-base pose error on $\mathrm{SE}(3)$ via `at.log6(base_ref_g, base_pose)`, computes joint torques `tau_d`,
and advances the constrained system with `at.constrained_step`. Notice that `lam_d` (the 12-D contact-force vector
for the four feet) is itself a dual tensor — its tangent $\dot{\boldsymbol{\lambda}}_t$ is computed analytically
from the converged contact solve without finite differences or unrolling an inner solver:

```python
f_t = f_ext[t].repeat_interleave(k, dim=0)
q_d, v_d, lam_d = at.constrained_step(
    model, contacts, q_d, v_d, tau_d, dt, settings=settings,
    external_forces=f_t, workspace=ws)

r_d = step_residual(q_d, v_d, tau_d, lam_d, base_ref_g)
r_all, dr_all = fwad.unpack_dual(r_d)
m = r_all.shape[1]
r = r_all.view(B, k, m)[:, 0, :]       # (B, m)
dr = dr_all.view(B, k, m)              # (B, k, m)
total_cost += 0.5 * float((r * r).sum().item()) * scale
JTJ += torch.einsum("bkm,bjm->kj", dr, dr) * scale
JTr += torch.einsum("bkm,bm->k", dr, r) * scale
```

Because the loop runs inside `torch.no_grad()`, PyTorch builds **no reverse-mode graph** and frees each step's
intermediates as soon as `JTJ` and `JTr` are updated. The step residual `r_d` combines:

- floating-base $\mathrm{SE}(3)$ posture error `at.log6(ref_base, base_pose)` (6-D),
- base spatial velocity `v[:, :6]` (6-D),
- joint torque effort `tau[:, 6:]` (12-D), and
- Coulomb friction-cone excess $\max(0, \|\boldsymbol{\lambda}_{xy}\|_2 - \mu \max(\lambda_z, 0))$ per foot (4-D).

**Levenberg–Marquardt update.** Once the sweep finishes, one $k \times k$ linear solve computes the damped
Gauss–Newton step:

```python
step = torch.linalg.solve(JTJ + damping * (torch.diag(torch.diag(JTJ)) + eye), -JTr)
cand = params + step
```

If the candidate lowers the rollout cost, it is accepted and `damping` shrinks; otherwise `damping` grows and the
step is retried.

**Self-checks.** The script verifies three properties before exiting:

1. **Gradient accuracy:** checks $\boldsymbol{J}^{\mathsf T}\boldsymbol{r}$ against central finite differences on a
   10-step rollout (typically `< 1e-8` relative error in `float64`).
2. **Convergence:** confirms LM reduces the rollout objective by more than 25% (typically ~75% in 8 iterations,
   cutting peak foot slip from ~50% down to ~9%).
3. **Constant VRAM across horizon length (CUDA):** runs the JVP sweep at horizon $T$ and $4T$ and asserts that peak
   allocated GPU memory changes by less than 1.25× (typically ~1.06×, vs ~4× for reverse-mode BPTT).

## Options

- `--batch` (default `8`): number of parallel robots with distinct randomized lateral pushes.
- `--threads` (C++ only, default `0` = auto): worker threads across the batch.
- `--steps` (default `30`): rollout horizon $T$.
- `--iters` (default `8`): Levenberg–Marquardt iterations.
- `--dt` (default `0.005`): simulation time step [s].
- `--seed` (default `0`): RNG seed for the push disturbances.
- `--device auto|cpu|cuda` / `--no-cuda-graph` (Python only): execution backend; on CUDA, `at.cuda_graph` captures the rollout by default.

## Try it

=== "C++"

    ```sh
    ./articulus_example_06_jvp_gauss_newton_contacts --batch 8 --steps 60 --iters 10
    ```

=== "Python"

    ```sh
    python examples/python/06_jvp_gauss_newton_contacts.py --batch 8 --steps 60 --iters 10
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/06_jvp_gauss_newton_contacts.py --batch 8 --steps 60 --iters 10
    ```

Try increasing `--steps` to `200` or `500` on CUDA and watch the peak VRAM stay flat — then see
[Autodiff memory & JVP vs VJP](../benchmarks/ad_memory.md#jvp-vs-vjp) for a full JVP vs VJP memory sweep.
