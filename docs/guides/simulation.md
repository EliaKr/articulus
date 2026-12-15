# Simulation steps

A step advances one robot (scalar CPU) or a batch of robots (SIMD, CUDA) by one semi-implicit Euler step,
with its JVP, VJP, and dense Jacobians:

$$
\boldsymbol{v}' = \boldsymbol{v} + \Delta t\, \boldsymbol{a}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{\tau}), \qquad \boldsymbol{q}' = \mathrm{integrate}(\boldsymbol{q}, \boldsymbol{v}', \Delta t)
$$

- **`step`** takes `a` from `aba`, with optional given contact forces and body wrenches.
- **`constrained_step`** takes `a` from `constrained_aba`, and returns the contact forces too.
- **Every backend:** scalar (`articulus.step`, `articulus/algorithm/step.hpp`, `step_jvp.hpp`, `step_vjp.hpp`,
  `step_derivatives.hpp`), SIMD (`articulus.batch`, `algorithm/simd/step.hpp`, `step_derivatives.hpp`),
  and CUDA (`articulus.cuda`, `algorithm/cuda/step.hpp`).
- **Every joint** integrates on its own group: the floating base on SE(3).
- **Tangents and cotangents of `q`** are in the layout of `v`, as for `aba_vjp`.

## A step

=== "Python (scalar)"

    ```python
    import articulus as arti

    q_next, v_next = arti.step(model, q, v, tau, dt)                          # (nq,), (nv,)
    q_next, v_next, dq_next, dv_next = arti.step_jvp(model, q, v, tau, dq, dv, dtau, dt)
    q_bar, v_bar, tau_bar = arti.step_vjp(model, q, v, tau, dt, v_next, q_next_bar=qb, v_next_bar=vb)
    dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q_next, v_next = arti.step_derivatives(
        model, q, v, tau, dt
    )
    ```

=== "Python (batch)"

    ```python
    import articulus.batch as B

    q_next, v_next = B.step(ws, q, v, tau, dt)                                # (robots, nq), (robots, nv)
    q_next, v_next = B.step(ws, q, v, tau, dt, external_forces=wrenches,     # both optional
                            contacts=contacts, contact_forces=forces)
    q_next, v_next, dq_next, dv_next = B.step_jvp(ws, q, v, tau, dq, dv, dtau, dt)
    q_bar, v_bar, tau_bar = B.step_vjp(ws, q, v, tau, dt, v_next, q_next_bar=qb, v_next_bar=vb)
    dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q_next, v_next = B.step_derivatives(
        ws, q, v, tau, dt
    )
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/simd/step.hpp>

    articulus::simd::step(model, ws, q, v, tau, dt, q_next, v_next); // the outputs may be q and v
    articulus::simd::step(model, ws, q, v, tau, dt, articulus::ContactForces<double> { &contacts, forces }, q_next, v_next);
    articulus::simd::step(model, ws, q, v, tau, dt, body_wrenches, &given, q_next, v_next); // either may be null
    articulus::simd::step_jvp(model, ws, q, v, tau, dq, dv, dtau, dt, q_next, v_next, dq_next, dv_next);
    articulus::simd::step_vjp(model, ws, q, v, tau, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, tau_bar);
    ```

## A constrained step

=== "Python"

    ```python
    q_next, v_next, lam, result = B.constrained_step(
        ws, contacts, q, v, tau, dt, settings=settings,
        external_forces=wrenches,                       # body wrenches
        applied=pushes, applied_forces=w)               # a second set: tau + J_a^T w
    ```

=== "C++"

    ```cpp
    const articulus::ContactForces<double> applied { &pushes, push_values }; // optional
    articulus::simd::constrained_step(model, ws, contacts, q, v, tau, dt, settings, q_next, v_next, lambda,
        references, &applied, body_wrenches);
    articulus::simd::constrained_step_vjp(model, ws, contacts, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
        lambda_bar, settings, lambda, q_bar, v_bar, tau_bar, references, &applied, body_wrenches);
    ```

- **Applied forces** are the forces of a second contact set, added as $\boldsymbol{\tau} + \boldsymbol{J}_a^{\mathsf T} \boldsymbol{f}_a$. Their
  cotangent goes into `applied.cotangents` (C++).
- **Warm start:** with `settings.warm_start`, `lambda` is the solver's first guess. Pass the previous
  step's forces (Python: `lambda_guess=`).

## Derivatives

- **The VJPs take the step's own `v_next`** and recompute the dynamics. A missing `q_next_bar`,
  `v_next_bar` or `lambda_bar` is zero.
- **Given contact forces:** their tangents and cotangents go through `ContactForces::tangents` and
  `::cotangents` (C++), or `contact_force_tangents=` and the extra VJP output (Python), as for `aba`.
- **Body wrenches:** their tangents are a JVP argument (`external_force_tangents`). Their cotangent is
  $\boldsymbol{J}_i(\boldsymbol{q})\,\bar{\boldsymbol{\tau}}$, the bodies' local velocities at $\boldsymbol{v} = \bar{\boldsymbol{\tau}}$ (`forward_velocities`), so no VJP returns it.

## On CUDA

- **Functions:** `cuda::step`, `step_jvp`, `step_vjp`, `step_derivatives`, `constrained_step`,
  `constrained_step_jvp`, `constrained_step_vjp`, and `constrained_step_derivatives` (Python:
  `cu.step_cuda(batch, dt)` / `cu.step_derivatives_cuda(batch, dt)` and host-NumPy `cu.step_derivatives(batch, dt)`).
- **Inputs:** they run on the batch's uploaded state, tangents, body wrenches and contact set.
- **Outputs:** device arrays of yours, in the batch layout. They may be the batch's own `q_data()` and
  `v_data()`, to step in place.
- **Applied forces:** a batch holds one contact set, so add $\boldsymbol{J}_a^{\mathsf T} \boldsymbol{f}_a$ to `tau` yourself, with
  `contact_jacobian_transpose_matvec` on a batch holding that set. Its cotangent is the step's `tau_bar`.

## Copies

- **Stepping in place, SIMD:** the outputs may be the inputs (`simd::step(..., q, v)` overwrites `q` and
  `v`), and the state arrays are yours, so a rollout copies nothing.
- **Stepping in place, CUDA, C++:** pass the batch's own `q_data()` and `v_data()` (or your bound arrays) as
  the outputs. Nothing moves between steps; only `tau` changes.
- **Stepping in place, CUDA, Python:** bind `q`, `v` and `tau`, and give `q` and `v` as `out=`:

    ```python
    batch.bind(q=q, v=v, tau=tau)
    for k in range(steps):
        cu.step_cuda(batch, dt, out=(q, v))     # q and v advance in place
    ```

    Because the outputs overlap the bound inputs, the call computes into the batch's scratch and copies the
    result back: one device copy of `q` and `v` per step, and nothing else.
- **Python, SIMD:** the step functions return new arrays; inputs are read in place when C-contiguous and of
  the model's dtype.
- **PyTorch:** `at.step` on CUDA copies the state into a cached batch on each step. For a loop of small
  batches, capture it with `at.cuda_graph` ([PyTorch](pytorch.md#cuda-graphs)).
- **JAX:** wrap `aj.step` or `aj.constrained_step` inside `jax.lax.scan` (and `jax.checkpoint` for long
  horizons) to fuse the rollout and BPTT inside XLA with zero Python per-step overhead
  ([JAX](jax.md#rollouts-laxscan-checkpointing-remat-and-threads)).

**C++ API reference:** [`articulus::simd` dynamics & steps](../reference/cpp/simd/dynamics.md), [`articulus::cuda` dynamics & steps](../reference/cpp/cuda/dynamics.md).
