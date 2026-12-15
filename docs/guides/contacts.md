# Contacts

Contact forces as an input of the dynamics: you give the forces $\boldsymbol{\lambda}$, and RNEA and ABA add
$\boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda}$. To solve for the forces, see [Constrained dynamics](constrained-dynamics.md).
[Tutorial 12](../tutorials/12-contacts.md) is a gentler start.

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
- **In JAX,** `ContactSet` is captured statically at trace time and contact forces flow directly through
  XLA FFI on both CPU SIMD and CUDA ([JAX — Contacts and constrained dynamics](jax.md#contacts-and-constrained-dynamics)).

The math is in [articulus_math.pdf](../articulus_math.pdf), Section "Contacts".
**C++ API reference:** [`articulus`](../reference/cpp/articulus/contacts.md), [`articulus::simd`](../reference/cpp/simd/contacts.md), [`articulus::cuda`](../reference/cpp/cuda/contacts.md).
