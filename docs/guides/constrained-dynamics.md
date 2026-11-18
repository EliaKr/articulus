# Constrained dynamics

The forward dynamics under contacts solve `M a + h - Jc^T lambda = tau` and `contact_acceleration(q, v, a) + gamma = 0`
for the accelerations and the forces together, with `lambda` in the contacts' coordinates as above:

```cpp
#include <articulus/algorithm/constrained_dynamics.hpp>              // constrained_aba, impulse_dynamics, delassus
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>  // (_jvp.hpp, _vjp.hpp: tangents, cotangents)

articulus::ConstraintSettings<double> settings;           // Recursive solver, adaptive mu, tolerance 1e-10
const auto result = articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda);
if (result.residual > settings.tolerance) { /* not converged in settings.max_iterations refinements */ }

settings.Kp = 100.0; settings.Kd = 20.0;                  // Baumgarte: r + Kd Jc v + Kp e = 0
articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda, references);
// references: 7 values per contact, a unit quaternion (w, x, y, z) and a position, as a free-flyer configuration

settings.warm_start = true;                              // start from the forces already in lambda:
articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda);   // e.g. the previous step's

articulus::impulse_dynamics(model, workspace, contacts, q, v, restitution, settings, v_plus, impulse);
articulus::delassus(model, workspace, contacts, q, G, damping);   // Jc M^-1 Jc^T + damping I, column-major
```

The `Recursive` solver is a proximal iteration whose inner solve is ABA with each contact's constrained directions
added to its body's inertia, `O(N)` per refinement; `mu` is the proximal parameter (each refinement shrinks the error by
`mu / (mu + sigma)` along an eigenvalue `sigma` of the Delassus matrix) and decreases from `mu` to `mu_min` when the
refinements stall. With `warm_start` it starts from the forces already in `lambda` (`impulse` for `impulse_dynamics`)
instead of zero; in a simulation loop the previous step's forces typically leave nothing to refine. The `Direct` solver
factors the mass matrix from CRBA on the tree's sparsity, forms the Delassus matrix from that factor and factors it,
exact whenever it is not singular; it ignores `warm_start`. `constrained_aba_jvp`, `_vjp` and `_derivatives` (and the
same for `impulse_dynamics`) are the derivatives of the converged solution by the implicit function theorem; the
references are constants. The dense `_derivatives` take their primal from the solver of the settings, and with
`Direct` from the factors they build anyway.

!!! tip "Pick `Direct` for the dense derivatives"

    A dense derivative has one column per coordinate, and every column is a
    solve with the same constraint matrix, so the `_derivatives` functions always factor it (CRBA, the tree-sparse factor
    of the mass matrix, the Delassus matrix). With `Direct` the primal comes out of those factors almost for free; with
    `Recursive` (the default) the iterative solve runs first, so that the primal matches `constrained_aba` or
    `impulse_dynamics` with the same settings exactly, warm start included. That costs one extra iterative solve. For a
    single direction, the `_jvp` and `_vjp` functions (which `articulus.torch` uses) are much cheaper than a dense
    matrix, with either solver.

`simd::` takes robot-major arrays
(references `[(robot * contacts + contact) * 7 + entry]`); `cuda::` runs on the batch's attached set and state, with each robot's status from
`Batch::download_constraint_status`.

!!! warning "Redundant contacts"

    When the contacts are redundant (for example four foot wrenches on flat ground, or a wrench
    and a point on the same frame) the Delassus matrix is singular: the accelerations are unique, the forces are not.

    - **Forces:** both solvers return the forces of **least norm in the contacts' frames**. For point contacts and for
    `Local` or `LocalWorldAligned` wrenches that is also the least-norm `lambda`; for `World` wrenches it is not.
    - **Warm start:** the recursive solver keeps the guess's part along the redundancy: with `warm_start` the forces are
    those **nearest the guess** in the contacts' frames, not those of least norm.
    - **Tangents:** `dlambda` is the least-norm solution of the linearized system. It omits the change of the forces
    along the redundancy, which is nonzero when the redundancy turns with `q`. `Jc^T lambda` and the accelerations'
    derivatives are exact.
    - **Cotangents:** the VJPs **project `lambda_bar`** onto what can change the least-norm forces (the range of the
    frame-space Delassus matrix); without it the cotangent system has no solution. The VJPs stay the exact adjoints of
    the JVPs.
    - **Accuracy:** the forces' error is about `tolerance` over the Delassus matrix's smallest nonzero eigenvalue.
    `float` resolves condition numbers well below `1e5` only; at a kinematic singularity `float` does not converge and
    `result.residual` stays above the tolerance.
    - **Roundoff:** the recursive solution carries a roundoff of about `epsilon / mu` of its size (`4e-11` on
    accelerations of size 100 at the default `mu = 1e-4`). Finite-difference checks of it need `mu >= 1e-2` or a step
    well above that; the analytic derivatives do not depend on it.

The math is in [articulus_math.pdf](../articulus_math.pdf), Section "Constrained dynamics".

## Python

`constrained_aba` solves the forward dynamics under a contact set, the accelerations and the forces together
(`M a + h - Jc^T lambda = tau` with `contact_acceleration` zero), and returns a `ConstraintResult` last:

```python
S = arti.ConstraintSolver
a, lam, result = arti.constrained_aba(model, contacts, q, v, tau)        # result.iterations, result.residual
settings = arti.ConstraintSettings(solver=S.DIRECT, Kp=100.0, Kd=20.0)   # mu, tolerance, mu_min: None = defaults
a, lam, _ = arti.constrained_aba(model, contacts, q, v, tau, settings=settings, references=refs)
# refs: 7 values per contact, a unit quaternion (w, x, y, z) and a position, as a free-flyer configuration

a, lam, da, dlam, _ = arti.constrained_aba_jvp(model, contacts, q, v, tau, dq, dv, dtau)
a, lam, q_bar, v_bar, tau_bar, _ = arti.constrained_aba_vjp(model, contacts, q, v, tau, a_bar, lambda_bar=lam_bar)
da_dq, da_dv, da_dtau, dl_dq, dl_dv, dl_dtau, a, lam, _ = arti.constrained_aba_derivatives(model, contacts, q, v, tau)
v_plus, impulse, _ = arti.impulse_dynamics(model, contacts, q, v, restitution=0.2)   # also _jvp, _vjp, _derivatives
G = arti.delassus(model, contacts, q, damping=1e-6)                      # (force_dimension, force_dimension)

a, lam, result = arti.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam)   # warm start, e.g. last step's
```

`ConstraintSettings` is one class for `Model` and `Model32`: `mu`, `tolerance` and `mu_min` left as `None` take the
precision's defaults (float64 `1e-4`, `1e-10`, `1e-9`; float32 `1e-3`, `1e-5`, `1e-5`). A residual above the tolerance
means the solve did not converge, and its derivatives are those of the last iterate. `arti.batch` has the same
functions with `(batch, dim)` arrays, references `(batch, 7 * contacts)` and dense outputs `(batch, rows, nv)`; its
result is the largest over the batch. On CUDA, `cu.constrained_aba_cuda(b, settings=..., references=...)` and the other
`*_cuda` functions take and return CUDA `(batch, dim)` tensors on the batch's attached set and state, the dense outputs
`(batch, rows * nv)`; `b.download_constraint_status()` gives each robot's refinements and residual. `lambda_guess=`
(`impulse_guess=` for the impulses), in the shape of the forces, warm-starts the recursive solver of `constrained_aba`,
`impulse_dynamics` and their `_jvp` and `_vjp`, on every backend; the direct solver ignores it.

`arti.batch.step` and `constrained_step` advance the batch by one semi-implicit Euler step, `v' = v + dt a` and
`q' = integrate(q, v', dt)` with `a` from `aba` or `constrained_aba`, with their `_jvp` and `_vjp` (see [Simulation steps](simulation.md)):

```python
q_next, v_next = B.step(ws, q, v, tau, dt, external_forces=w_body, contacts=contacts, contact_forces=f)  # optional
q_next, v_next, dq_next, dv_next = B.step_jvp(ws, q, v, tau, dq, dv, dtau, dt)
q_bar, v_bar, tau_bar = B.step_vjp(ws, q, v, tau, dt, v_next, q_next_bar=qb, v_next_bar=vb)  # [, f_bar] with forces
q_next, v_next, lam, result = B.constrained_step(ws, contacts, q, v, tau, dt, settings=settings,
                                                 external_forces=w_body,                    # body wrenches
                                                 applied=wrenches, applied_forces=w)        # tau + J_a^T w
```

`external_forces` are body-local wrenches, `(batch, num_bodies, 6)`, as for `aba`; the constrained
dynamics (`constrained_aba`, its `_jvp`, `_vjp` and `_derivatives`, on every surface) take them too. Their cotangent is
not returned: it is `J_i(q) tau_bar` per body, the bodies' local velocities at `v = tau_bar` (`forward_velocities`).

`q_next_bar` and `q_bar` are in the tangent layout of `v`. On CUDA, `cu.step_cuda(b, dt)`, `step_jvp_cuda`,
`step_vjp_cuda(b, dt, v_next, q_next_bar=..., v_next_bar=...)` and the `constrained_step*_cuda` functions take the
uploaded state (and the batch's contact set) and return CUDA `(batch, dim)` tensors, with `out=`; body wrenches are the
batch's uploaded ones (`upload_external_forces_cuda(forces, tangents)`, `(batch, num_bodies * 6)` tensors, `None`
clears them), and applied forces go into the uploaded `tau` (`contact_jacobian_transpose_matvec_cuda` on a batch
holding their set).

!!! tip "Pick `S.DIRECT` for the dense `_derivatives`"

    They factor the constraint matrix whatever the solver (one solve per
    column), and with the direct solver the primal comes from those factors too. With the default recursive solver the
    iterative solve runs first, so that the primal matches `constrained_aba` or `impulse_dynamics` exactly, which costs
    one extra solve. For one direction, `_jvp`, `_vjp` and `articulus.torch` are much cheaper than a dense matrix, with
    either solver.

!!! warning "Redundant contacts"

    When the contacts are redundant (for example four foot wrenches on flat ground, or a wrench
    and a point on the same frame) the accelerations are unique and the forces are not.

    - **Forces:** both solvers return the forces of **least norm in the contacts' frames** (for `WORLD` wrenches this is
    not the least-norm `lam` in their coordinates). With `lambda_guess` the recursive solver returns those **nearest the
    guess** instead.
    - **Gradients:** the tangents of `lam` are the least-norm solution of the linearized system, and the VJPs (and
    `backward` in `articulus.torch`) **project the cotangent of `lam`** onto what can change the least-norm forces. The
    accelerations' derivatives are exact.
    - **Accuracy:** the forces' error is about `tolerance` over the Delassus matrix's smallest nonzero eigenvalue; float32
    resolves condition numbers well below `1e5` only, and does not converge at a kinematic singularity (check
    `result.residual`).
    - **Finite differences:** the recursive solver's values carry a roundoff of about `epsilon / mu` of their size, which
    central differences divide by their step. `gradcheck` of it needs `mu=1e-2` (and a step around `1e-5`); the
    analytic gradients do not depend on it.
