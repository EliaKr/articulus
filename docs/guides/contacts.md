# Contacts and constrained dynamics

Contact forces as an input of the dynamics: you give the forces $\boldsymbol{\lambda}$, and RNEA and ABA add
$\boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda}$. [Tutorial 11](../tutorials/11-contacts.md) is a gentler start.

$$
\boldsymbol{M}(\boldsymbol{q})\,\boldsymbol{a} + \boldsymbol{h}(\boldsymbol{q}, \boldsymbol{v}) - \boldsymbol{J}_c(\boldsymbol{q})^{\mathsf T}\boldsymbol{\lambda} = \boldsymbol{\tau}
$$

## A contact set

=== "Python"

    ```python
    K, R = arti.ContactKind, arti.ReferenceFrame
    contacts = arti.ContactSet(model, [
        ("left_foot", K.POINT),                       # LOCAL_WORLD_ALIGNED by default
        ("right_foot", K.POINT),
        ("hand", K.WRENCH, R.LOCAL),
    ])
    lam = np.zeros(contacts.force_dimension)          # 3 + 3 + 6 = 12, in the set's order
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/contacts.hpp>

    const articulus::ContactSet<double> contacts(model, {
        { left_foot, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned },
        { right_foot, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned },
        { hand, articulus::ContactKind::Wrench, articulus::ReferenceFrame::Local },
    });
    const articulus::ContactForces<double> forces { &contacts, lambda }; // force_dimension() values
    ```

| Kind | Values | Coordinates |
|---|---|---|
| `POINT` | a 3D force at the frame's origin | `LOCAL_WORLD_ALIGNED` (world axes, the default), `LOCAL` (the frame's axes) or `WORLD` (world axes) |
| `WRENCH` | torque, then force | `LOCAL_WORLD_ALIGNED` (world axes, about the frame's origin), `LOCAL`, or `WORLD` (world axes, about the world origin) |

- **The forces** are those the environment applies to the robot, one array in the set's order
  (`contacts.offsets` gives where each contact starts).
- **No collision detection:** you choose which contacts are active.

## In the dynamics

=== "Python"

    ```python
    tau = arti.rnea(model, q, v, a, contacts=contacts, contact_forces=lam)   # M a + h - Jc^T lam
    a = arti.aba(model, q, v, tau, contacts=contacts, contact_forces=lam)
    Jc = arti.contact_jacobian(model, contacts, q)                           # (force_dimension, nv)
    y = arti.contact_jacobian_transpose_matvec(model, contacts, q, lam)      # Jc^T lam, without Jc
    r = arti.contact_acceleration(model, contacts, q, v, a)                  # the contact residual
    ```

=== "C++"

    ```cpp
    const articulus::SpatialForce<double>* wrenches = nullptr; // body wrenches add to the contacts
    articulus::rnea(model, workspace, q, v, a, wrenches, forces, tau);
    articulus::aba(model, workspace, q, v, tau, wrenches, forces, a);
    articulus::contact_jacobian(model, workspace, contacts, q, Jc);          // Jc[column * force_dimension + row]
    articulus::contact_jacobian_transpose_matvec(model, workspace, forces, q, y); // Jc^T lambda, without Jc
    articulus::contact_acceleration(model, workspace, contacts, q, v, a, r);
    ```

- **Every RNEA and ABA function** takes them: `nonlinear_effects`, the dense derivatives, the JVPs and the
  VJPs. Omitted forces are zero.
- **Body wrenches** (`external_forces`) can be given in the same call and add to the contacts.
- **The contact residual** is the classical acceleration of each point contact, and the time derivative of
  each wrench contact's twist, in the contact's coordinates, without gravity. It is $\boldsymbol{J}_c \boldsymbol{a} + \dot{\boldsymbol{J}}_c \boldsymbol{v}$,
  except for a point contact in `LOCAL` axes, where it adds $\boldsymbol{\omega} \times (\boldsymbol{J}_c \boldsymbol{v})$, zero at a contact at rest.
- **Single precision:** `ContactSet32` goes with a `Model32`.

## Derivatives

- **In $\boldsymbol{\lambda}$:** $-\boldsymbol{J}_c^{\mathsf T}$ for RNEA and $\boldsymbol{M}^{-1}\boldsymbol{J}_c^{\mathsf T}$ for ABA, from `contact_jacobian`.
- **JVPs** read the forces' tangent: `contact_force_tangents=` (Python), `ContactForces::tangents` (C++).
- **VJPs** return $\bar{\boldsymbol{\lambda}}$: last in Python when given contacts, into `ContactForces::cotangents` in C++.

    ```python
    tau, q_bar, v_bar, a_bar, lam_bar = arti.rnea_vjp(model, q, v, a, tau_bar, contacts=contacts, contact_forces=lam)
    ```

- **Dense derivatives** include the rotation of forces given in world axes.
- **The contact functions** (`contact_jacobian`, `contact_acceleration`, ...) have JVPs and VJPs in
  `contacts_jvp.hpp` and `contacts_vjp.hpp`.

## Batches

=== "Python: SIMD"

    ```python
    tau = arti.batch.rnea(ws, Q, V, A, contacts=contacts, contact_forces=LAM)   # LAM (robots, force_dimension)
    ```

=== "Python: CUDA"

    ```python
    cuda_batch.upload_contacts(contacts)            # the set is batch state
    cuda_batch.upload_contact_forces(LAM)           # (robots, force_dimension)
    tau = cu.rnea(cuda_batch)                       # includes the contacts
    cu.rnea_vjp(cuda_batch)
    lam_bar = cuda_batch.download_contact_force_bar()
    r = cu.contact_acceleration(cuda_batch)
    cuda_batch.clear_contacts()
    ```

=== "C++"

    ```cpp
    // SIMD: one set for the batch, forces[robot * force_dimension + entry]
    articulus::simd::rnea(model, workspace, q, v, a, articulus::ContactForces<double> { &contacts, forces }, tau);

    // CUDA: the set and the forces are batch state
    batch.upload_contacts(contacts);
    batch.upload_contact_forces(forces);
    articulus::cuda::rnea(device_model, batch);
    // contact_force_bar_device(): the VJPs' lambda_bar
    batch.clear_contacts();
    ```

### Copies

| | Copied | Not copied |
|---|---|---|
| **Python, SIMD** | forces of another dtype, or not C-contiguous | C-contiguous `(robots, force_dimension)` arrays of the model's dtype, read in place |
| **C++, SIMD** | nothing | `ContactForces` holds your pointer |
| **CUDA, the set** | `upload_contacts`, once (the contacts' frames and kinds) | |
| **CUDA, the forces** | `upload_contact_forces` (host), `upload_contact_forces_cuda` (device to device) | `bind(contact_forces=...)` (Python) or `bind(BatchArray::contact_forces, pointer)` (C++), after `upload_contacts` |
| **CUDA, $\bar{\boldsymbol{\lambda}}$** | `download_contact_force_bar()` copies to the host | read `contact_force_bar_device()` in place (C++), or bind `contact_force_bar` |

- **Bound forces count as uploaded:** every later call uses them until they are unbound.
- **`upload_contacts` and `clear_contacts` unbind** the contact arrays, since their size is the set's.
- **Contact arrays are reused** when the set changes, and grow only for a larger set;
  `upload_contacts(contacts, reallocate=True)` frees them and sizes them for this set.
- **In PyTorch,** contact calls on CUDA copy the state and the forces into a cached batch per set
  ([PyTorch](pytorch.md#copies)).
- **In JAX,** `ContactSet` is captured statically at trace time and contact forces flow directly through XLA FFI on both CPU SIMD and CUDA ([JAX — Contacts](jax.md#contacts), [Constrained dynamics](jax.md#constrained-dynamics)).

The math is in [articulus_math.pdf](../articulus_math.pdf), Section "Contacts".
**C++ API reference:** [`articulus`](../reference/cpp/articulus/contacts.md), [`articulus::simd`](../reference/cpp/simd/contacts.md), [`articulus::cuda`](../reference/cpp/cuda/contacts.md).

## Constrained dynamics {#constrained-dynamics}

The forward dynamics under contacts: the accelerations **and** the contact forces, so that the contacts do
not accelerate. [Tutorial 11](../tutorials/11-contacts.md) is a gentler start.

$$
\boldsymbol{M} \boldsymbol{a} + \boldsymbol{h} - \boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda} = \boldsymbol{\tau}, \qquad \mathrm{contact\_acceleration}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a}) + \boldsymbol{\gamma} = \boldsymbol{0}
$$

$\boldsymbol{\gamma}$ is zero, or the Baumgarte term below. $\boldsymbol{\lambda}$ is in the contacts' coordinates, as in
[Contacts](contacts.md).

### Solving

=== "Python"

    ```python
    S = arti.ConstraintSolver
    a, lam, result = arti.constrained_aba(model, contacts, q, v, tau)        # result.iterations, .residual

    settings = arti.ConstraintSettings(solver=S.DIRECT, Kp=100.0, Kd=20.0)   # None keeps a default
    a, lam, _ = arti.constrained_aba(model, contacts, q, v, tau, settings=settings, references=refs)

    a, lam, _ = arti.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam)   # warm start
    v_plus, impulse, _ = arti.impulse_dynamics(model, contacts, q, v, restitution=0.2)
    G = arti.delassus(model, contacts, q, damping=1e-6)                     # (force_dimension, force_dimension)
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/constrained_dynamics.hpp>

    articulus::ConstraintSettings<double> settings;
    const auto result = articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda);
    if (result.residual > settings.tolerance) { /* not converged */ }

    settings.Kp = 100.0;
    settings.Kd = 20.0;
    articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda, references);

    settings.warm_start = true; // start from the forces already in lambda
    articulus::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda);

    articulus::impulse_dynamics(model, workspace, contacts, q, v, restitution, settings, v_plus, impulse);
    articulus::delassus(model, workspace, contacts, q, G, damping); // Jc M^-1 Jc^T + damping I, column-major
    ```

| Function | Solves for |
|---|---|
| `constrained_aba` | the accelerations and the contact forces |
| `impulse_dynamics` | the velocity after an impact and the contact impulses, with a restitution coefficient |
| `delassus` | the Delassus matrix $\boldsymbol{J}_c \boldsymbol{M}^{-1} \boldsymbol{J}_c^{\mathsf T}$, plus `damping` on its diagonal |

### Settings

| Setting | Default (double / float) | Meaning |
|---|---|---|
| `solver` | `Recursive` | `Recursive` or `Direct` (below) |
| `mu` | `1e-4` / `1e-3` | the proximal parameter of the recursive solver |
| `mu_min` | `1e-9` / `1e-5` | the smallest `mu` the adaptive schedule goes to (`mu_min = mu` keeps `mu` fixed) |
| `mu_decrease` | `0.1` | factor by which `mu` shrinks when refinements stall |
| `mu_stall` | `0.5` | residual-reduction ratio above which an iteration counts as stalled |
| `tolerance` | `1e-10` / `1e-5` | convergence threshold on the residual |
| `max_iterations` | 50 | the most refinements |
| `Kp`, `Kd` | 0 | scalar Baumgarte gains: $\boldsymbol{r} + K_d \boldsymbol{J}_c \boldsymbol{v} + K_p \boldsymbol{e} = \boldsymbol{0}$, pulling the contacts to `references` |
| `warm_start` | off (C++) | start from the forces in `lambda`; Python passes `lambda_guess=` instead |

- **`references`:** 7 values per contact, a unit quaternion `(w, x, y, z)` and a position, like a
  free-flyer configuration. They are constants for the derivatives.
- **The result** has the refinements taken and the final residual. A residual above the tolerance means the
  solve did not converge, and the derivatives are those of the last iterate.
- **Python's `ConstraintSettings`** is one class for both precisions: `None` takes the precision's default.

### The two solvers

| | `Recursive` (default) | `Direct` |
|---|---|---|
| Method | a proximal iteration; each refinement is one ABA with the contacts' directions added to their bodies' inertias | CRBA, the mass matrix factored on the tree's sparsity, then the Delassus matrix formed and factored |
| Cost | $O(N)$ per refinement | one factorization |
| Warm start | yes: in a simulation loop, the previous step's forces usually leave nothing to refine | ignored |
| Best for | single solves, JVPs and VJPs | the dense `_derivatives` |

- **`mu`** decides the speed: each refinement shrinks the error by `mu / (mu + sigma)` along an eigenvalue
  `sigma` of the Delassus matrix. It decreases from `mu` to `mu_min` when the refinements stall.
- **`Direct`** is exact whenever the Delassus matrix is not singular.

### Derivatives

=== "Python"

    ```python
    a, lam, da, dlam, _ = arti.constrained_aba_jvp(model, contacts, q, v, tau, dq, dv, dtau)
    a, lam, q_bar, v_bar, tau_bar, _ = arti.constrained_aba_vjp(model, contacts, q, v, tau, a_bar, lambda_bar=lam_bar)
    da_dq, da_dv, da_dtau, dl_dq, dl_dv, dl_dtau, a, lam, _ = arti.constrained_aba_derivatives(model, contacts, q, v, tau)
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/constrained_dynamics_derivatives.hpp> // _jvp.hpp, _vjp.hpp

    articulus::constrained_aba_vjp(model, workspace, vjp, contacts, q, v, tau, a_bar, lambda_bar, settings,
        a, lambda, q_bar, v_bar, tau_bar);
    ```

- **The implicit function theorem:** the derivatives are those of the converged solution, the same for
  `impulse_dynamics`.
- **Body wrenches** (`external_forces`) are accepted everywhere. Their cotangent is not returned: it is
  $\boldsymbol{J}_i(\boldsymbol{q})\,\bar{\boldsymbol{\tau}}$ per body, the bodies' local velocities at $\boldsymbol{v} = \bar{\boldsymbol{\tau}}$ (`forward_velocities`).

!!! tip "Pick `Direct` for the dense `_derivatives`"

    - A dense derivative has one column per coordinate, each a solve with the same constraint matrix, so
      the `_derivatives` functions always factor it.
    - With `Direct`, the primal comes from those factors almost for free.
    - With `Recursive`, the iterative solve runs first, so that the primal matches `constrained_aba` with
      the same settings exactly. That costs one more solve.
    - For one direction, the `_jvp` and `_vjp` functions (which `articulus.torch` and `articulus.jax`
      use) are much cheaper than a dense matrix, with either solver.

### Batches

=== "Python: SIMD"

    ```python
    A, LAM, result = arti.batch.constrained_aba(ws, contacts, Q, V, TAU)   # result: the worst over the batch
    ```

=== "Python: CUDA"

    ```python
    cuda_batch.upload_contacts(contacts)
    cuda_batch.upload_cuda(q=q, v=v, tau=tau)                  # CUDA tensors
    a, lam = cu.constrained_aba_cuda(cuda_batch, settings=settings)
    iterations, residuals = cuda_batch.download_constraint_status()   # per robot
    ```

=== "C++"

    ```cpp
    // SIMD: robot-major arrays; references[(robot * contacts + contact) * 7 + entry]
    articulus::simd::constrained_aba(model, workspace, contacts, q, v, tau, settings, a, lambda);

    // CUDA: on the batch's attached set and state, into your device arrays
    batch.upload_contacts(contacts);
    articulus::cuda::constrained_aba(device_model, batch, settings, a_device, lambda_device);
    batch.download_constraint_status(iterations, residuals);
    ```

- **Dense outputs:** `(batch, rows, nv)` on SIMD, `(batch, rows * nv)` on CUDA.
- **No copy out on CUDA:** `constrained_aba`, `impulse_dynamics` and their derivatives write into the
  device arrays you pass (C++) or into `out=` (Python); the references and the warm-start guesses are read in
  place.
- **No copy in on CUDA:** bind the state and the given forces (`bind(q=..., v=..., tau=...)`), or upload
  them. The contact set is uploaded once ([Contacts](contacts.md#copies)).
- **Each robot** converges on its own on CUDA.
- **A whole step** with its derivatives is `constrained_step` ([Simulation steps](simulation.md)).

### Redundant contacts

When the contacts are redundant (four foot wrenches on flat ground, or a wrench and a point on the same
frame), the Delassus matrix is singular: a solution exists only when the constraint right-hand side is
**compatible** ($\boldsymbol{b} = -\dot{\boldsymbol{J}}_c\boldsymbol{v} - \boldsymbol{\gamma} \in \operatorname{range}(\boldsymbol{J}_c)$). Under compatibility, the accelerations are unique while the forces are determined up to $\ker(\boldsymbol{J}_c^{\mathsf T})$.

- **Compatibility & status:** `ConstraintResult` reports `iterations`, `residual`, `converged`
  (`residual <= tolerance`), and `compatible`. Inconsistent Baumgarte reference poses on redundant contacts
  violate compatibility (`result.compatible == false`, and throw `std::runtime_error` on scalar / NaN-poison
  on batched backends when runtime validation is enabled).
- **Forces:** cold-started, both solvers return the forces of **least norm in the contacts' frames**
  ($\boldsymbol{\lambda}_f = \boldsymbol{P}_f\boldsymbol{\lambda}_f$, $\boldsymbol{\lambda} = \boldsymbol{Q}^{-\mathsf T}\boldsymbol{\lambda}_f$). For point contacts and `LOCAL` or `LOCAL_WORLD_ALIGNED` wrenches, that is also the least-norm $\boldsymbol{\lambda}$; for 6D `WORLD` wrenches it minimizes $\|\boldsymbol{Q}^{\mathsf T}\boldsymbol{\lambda}\|_2$ instead.
- **Warm start:** the recursive solver keeps the guess's part along the redundancy, so with a warm start the
  forces are those **nearest the guess** in the frame norm. Under a fixed warm-start guess, recursive JVP,
  VJP, and dense derivatives differentiate this exact warm-started map using $\Delta\boldsymbol{\lambda} = \boldsymbol{\lambda}^* - \boldsymbol{\lambda}_{\mathrm{guess}}$ (reducing identically to the cold-start least-norm derivatives when $\boldsymbol{\lambda}_{\mathrm{guess}} = \boldsymbol{0}$).
- **Tangents & dense derivatives:** under constant contact Jacobian rank, JVP and dense $\partial\boldsymbol{\lambda}/\partial\boldsymbol{q}$ include the exact frame-local null-space projector-and-frame-turn correction $(\boldsymbol{I}-\boldsymbol{P}_f)((\delta\boldsymbol{J}_{\mathrm{loc}})\boldsymbol{u} - (\delta\boldsymbol{Q}^{\mathsf T})\Delta\boldsymbol{\lambda})$, matching central finite differences even when the redundant subspace or contact frames move with `q`.
- **Cotangents:** the VJPs split $\bar{\boldsymbol{\lambda}}$ into its oblique range projection $\boldsymbol{Q}\boldsymbol{P}_f\boldsymbol{Q}^{-1}\bar{\boldsymbol{\lambda}}$ and null-space residual $\boldsymbol{\eta} = (\boldsymbol{I}-\boldsymbol{P}_f)\boldsymbol{Q}^{-1}\bar{\boldsymbol{\lambda}}$, and add the exact pullback of $\boldsymbol{\eta}$ into $\bar{\boldsymbol{q}}$. They are the exact adjoints of the JVPs for arbitrary $\bar{\boldsymbol{\lambda}}$.
- **Accuracy:** the forces' error is about `tolerance` over the Delassus matrix's smallest nonzero
  eigenvalue. `float` resolves condition numbers well below `1e5` only, and does not converge at a
  kinematic singularity (`result.converged == false`).
- **Roundoff:** the recursive solution carries a roundoff of about `epsilon / mu` of its size. Finite
  differences of it need `mu >= 1e-2` and a step around `1e-5`; the analytic derivatives do not depend on it.

The math is in [articulus_math.pdf](../articulus_math.pdf), Section "Constrained dynamics".
**C++ API reference:** [`articulus`](../reference/cpp/articulus/contacts.md), [`articulus::simd`](../reference/cpp/simd/contacts.md), [`articulus::cuda`](../reference/cpp/cuda/contacts.md).
