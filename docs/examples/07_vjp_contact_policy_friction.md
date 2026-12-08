# 07. VJP: contact policy learning with friction-cone penalties

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/07_vjp_contact_policy_friction.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/07_vjp_contact_policy_friction.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/07_vjp_contact_policy_friction.py){ .md-button }

Available in C++ (`constrained_step_vjp` + `center_of_mass_vjp`), pure Python/SIMD
(`articulus.batch.constrained_step_vjp`), and PyTorch (`at.constrained_step` + `at.cuda_graph` with per-robot
domain randomization via `at.upload_inertias` / `at.upload_gravity`).

## The big picture

When training a neural policy with many parameters ($k \gg 1$) against a scalar rollout loss, reverse-mode AD (BPTT)
is the right tool: one backward pass computes the exact gradient with respect to every weight in the network.
In contact-rich robotics, however, two things commonly break naive differentiable simulators:

1. **Missing contact-force gradients:** differentiating only through $(\boldsymbol{q}, \boldsymbol{v})$ ignores how
   the policy's torques reshape the ground-reaction forces $\boldsymbol{\lambda}_t$, making it impossible to penalize
   foot slip directly.
2. **Memory blow-up:** tracing ABA/CRBA through general-purpose AD (or saving dense $n_v \times n_v$ Jacobians at
   every step) blows up GPU VRAM as $O(T \cdot B \cdot n_v^2)$.

Articulus's `at.constrained_step` provides an analytic, **matrix-free VJP** with respect to
$(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau})$ **and** the contact forces $\boldsymbol{\lambda}_t$ — saving
only $O(n_v)$ per robot per step. This example trains an MLP torque policy on a floating-base Go2 standing on four
point contacts, with per-robot domain randomization and a Coulomb friction-cone penalty directly on
$\boldsymbol{\lambda}_t$.

## Walkthrough

**Per-robot domain randomization.** Every robot $b \in \{0,\dots,B-1\}$ in the workspace gets its own perturbed body
masses, inertias ($\pm 10\%$), and gravity vector ($\pm 0.2\,\text{m/s}^2$) uploaded directly to the device workspace
before training:

```python
ws = at.make_workspace(model, args.batch, device=device)
at.upload_inertias(ws, mass, com, inertia)
at.upload_gravity(ws, gravity)
```

> **`at.upload_inertias` / `at.upload_gravity`** — update per-robot physical parameters inside a workspace without
> recompiling or copying the model. Every subsequent `at.constrained_step` and `at.center_of_mass` call using
> `workspace=ws` evaluates both its primal pass and its VJP with each robot's own parameters.

**Manifold-aware rollout with a neural torque policy.** Go2 has a floating base (`nq = 19`, `nv = 18`), so its
configuration is represented as an `at.Configuration` built from a base `SE3` block and a 12-D joint block. At each
step, the policy observes the joint-angle offset, full spatial + joint velocity `v`, and center-of-mass tracking error
`target_com[t] - com`, and adds a bounded torque correction on top of a stabilizing PD baseline:

```python
q_cfg = at.Configuration.from_blocks(model, at.SE3.from_value(q0[:, :7]), q0[:, 7:])
v = v0
for t in range(steps):
    com = at.center_of_mass(model, q_cfg, workspace=ws)
    com_err = target_com[t] - com
    _, q_joints = q_cfg.blocks()
    tau_pd = 35.0 * (q_stand_t[:, 7:] - q_joints) - 2.0 * v[:, 6:]
    tau_j = tau_pd + policy(q_joints - q_stand_t[:, 7:], v, com_err)
    tau = torch.cat([zeros_base, tau_j], dim=1)
    q_cfg, v, lam = at.constrained_step(
        model, contacts, q_cfg, v, tau, dt, settings=settings, workspace=ws
    )
```

> **`at.Configuration.from_blocks(model, base, joints)` / `q_cfg.blocks()`** — keeps the floating-base pose on
> $\mathrm{SE}(3)$ via its 6-D tangent carrier while exposing the 12-D joint angles as an ordinary PyTorch tensor.
> During `loss.backward()`, Articulus propagates 6-D Lie-algebra cotangents across every step without ever
> differentiating redundant quaternion coordinates.

**Differentiating directly through the Coulomb friction cone.** Each foot's 3-D contact force
$\boldsymbol{\lambda}_i = (\lambda_{i,x}, \lambda_{i,y}, \lambda_{i,z})$ is unpacked from `lam`, and any tangential
force exceeding $\mu \max(\lambda_{i,z}, 0)$ is penalized directly in the loss alongside CoM tracking:

```python
com_next = at.center_of_mass(model, q_cfg, workspace=ws)
com_loss = com_loss + (com_next - target_com[t]).pow(2).mean()
lam3 = lam.view(B, -1, 3)
tang = torch.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
norm = lam3[..., 2].clamp(min=0.0)
excess = torch.relu(tang - mu * norm)
slip_loss = slip_loss + excess.pow(2).mean()
```

When `loss.backward()` runs, PyTorch feeds the cotangent $\bar{\boldsymbol{\lambda}}_t$ from `slip_loss` straight into
`at.constrained_step`'s analytic VJP, which pulls it back through the constrained dynamics solve into `tau`, `q_cfg`,
`v`, and all earlier time steps — steering the policy to shift body weight and coordinate joint torques so the feet
stay inside the friction cone.

**Self-checks.** Before exiting, the script verifies:

1. **End-to-end BPTT gradient check:** computes the directional derivative $\langle \nabla_\theta L, \boldsymbol{d}\rangle$
   over a 6-step rollout (with the friction-cone penalty active) and compares it against a central finite difference
   along a random unit direction $\boldsymbol{d}$ (typically `< 1e-7` relative error in `float64`).
2. **Policy optimization:** trains the MLP for `--epochs` steps of Adam and verifies that total loss drops by more
   than 30% (typically `0.0314 -> 0.00076`, cutting foot-slip rate roughly in half while improving CoM tracking).

## Options

- `--batch` (default `8`): number of domain-randomized robots trained in parallel.
- `--threads` (C++ only, default `0` = auto): worker threads across the batch.
- `--steps` (default `30`): BPTT rollout horizon $T$.
- `--epochs` (default `25`): Adam optimization steps.
- `--dt` (default `0.005`): simulation time step [s].
- `--mu` (default `0.25`): Coulomb friction coefficient $\mu$.
- `--seed` (default `0`): RNG seed for domain randomization and policy initialization.
- `--device auto|cpu|cuda` / `--no-cuda-graph` (Python only): execution backend; on CUDA, `at.cuda_graph` captures the BPTT step by default.

## Try it

=== "C++"

    ```sh
    ./articulus_example_07_vjp_contact_policy_friction --batch 8 --mu 0.20 --epochs 40
    ```

=== "Python"

    ```sh
    python examples/python/07_vjp_contact_policy_friction.py --batch 8 --mu 0.20 --epochs 40
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/07_vjp_contact_policy_friction.py --batch 8 --mu 0.20 --epochs 40
    ```

Try lowering `--mu` (slipperier ground) or setting `w_slip = 0.0` in `rollout_loss` to see how directly
differentiating through $\boldsymbol{\lambda}_t$ changes the learned foot forces. For VRAM and runtime scaling of
matrix-free VJP vs dense Jacobians and `frax` (JAX AD), see
[Autodiff memory & JVP vs VJP](../benchmarks/ad_memory.md#vjp-vs-dense-vs-frax).
