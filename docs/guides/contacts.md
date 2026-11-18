# Contacts

The inverse-dynamics formulations (whole-body QPs, direct transcription, MPC) treat the accelerations `a` and the
contact forces `lambda` as unknowns and enforce `M a + h - Jc^T lambda = tau` and `Jc a + dJc v = 0`. Contacts are an
optional input of the dynamics: a `ContactSet` lists frames, each with a point force (3 values) or a wrench (6, torque
first) in `Local`, `LocalWorldAligned` (world axes at the frame) or `World` (world axes about the world origin)
coordinates; for a point force `World` means world axes. The forces are one array in the set's order, those the
environment applies to the robot.

```cpp
#include <articulus/algorithm/contacts.hpp>      // contact_jacobian, contact_jacobian_transpose_matvec, contact_acceleration
#include <articulus/algorithm/contacts_vjp.hpp>  // their VJPs (contacts_jvp.hpp: their JVPs)

const articulus::ContactSet<double> contacts(model, {
    { left_foot, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned },
    { right_foot, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned },
    { hand, articulus::ContactKind::Wrench, articulus::ReferenceFrame::Local },
});
const articulus::ContactForces<double> forces { &contacts, lambda };   // contacts.force_dimension() values

articulus::rnea(model, workspace, q, v, a, nullptr, forces, tau);       // tau = M a + h - Jc^T lambda
articulus::aba(model, workspace, q, v, tau, nullptr, forces, a);        // a = M^-1 (tau - h + Jc^T lambda)
articulus::contact_jacobian(model, workspace, contacts, q, Jc);         // Jc[column * force_dimension + row]
articulus::contact_jacobian_transpose_matvec(model, workspace, forces, q, y);   // Jc^T lambda, without Jc
articulus::contact_acceleration(model, workspace, contacts, q, v, a, r);        // the contact residual
```

The `nullptr` is the body wrenches `external_forces`, which add to the contacts. `rnea_jvp`, `aba_jvp` and
`nonlinear_effects_jvp` read the forces' tangent from `ContactForces::tangents`, the VJPs write `lambda_bar` to
`ContactForces::cotangents`, and `rnea_derivatives` and `aba_derivatives` include the rotation of the forces given in
world coordinates. The derivatives in `lambda` are `-Jc^T` and `M^-1 Jc^T`, from `contact_jacobian`. The residual is the
classical acceleration of each point contact and the time derivative of each wrench contact's twist, in the contact's
coordinates and without gravity. It equals `Jc a + dJc v` except for a point contact in `Local` axes, where the
classical acceleration adds `w x (Jc v)`, which vanishes at a contact at rest.

`simd::` takes one set for the batch and each robot's forces, `forces[robot * force_dimension + entry]`. On CUDA the set and the
forces are batch state, like the external forces: `Batch::upload_contacts(contacts)`, `upload_contact_forces(...)`,
`upload_contact_force_tangent(...)`, and `contact_force_bar_device()` for the VJPs' `lambda_bar`; `clear_contacts()`
detaches the set. The math is in [articulus_math.pdf](../articulus_math.pdf), Section "Contacts".

## Python

A `ContactSet` lists contacts at frames, each a point force (3 values) or a wrench (6, torque first), in `LOCAL`,
`LOCAL_WORLD_ALIGNED` (the default) or `WORLD` coordinates. The dynamics take it with `contacts=` and the forces with
`contact_forces=`, those the environment applies, so `rnea` returns `M a + h - Jc^T lambda`:

```python
K, R = arti.ContactKind, arti.ReferenceFrame
contacts = arti.ContactSet(model, [("left_foot", K.POINT), ("right_foot", K.POINT), ("hand", K.WRENCH, R.LOCAL)])
lam = np.zeros(contacts.force_dimension)                     # the contacts' values in order (contacts.offsets)

tau = arti.rnea(model, q, v, a, contacts=contacts, contact_forces=lam)
a = arti.aba(model, q, v, tau, contacts=contacts, contact_forces=lam)
tau, q_bar, v_bar, a_bar, lam_bar = arti.rnea_vjp(model, q, v, a, tau_bar, contacts=contacts, contact_forces=lam)
Jc = arti.contact_jacobian(model, contacts, q)               # (force_dimension, nv)
y = arti.contact_jacobian_transpose_matvec(model, contacts, q, lam)   # Jc^T lambda, without Jc
r = arti.contact_acceleration(model, contacts, q, v, a)      # the contact residual
```

Every RNEA and ABA function takes them, with their derivatives and `nonlinear_effects`; the JVPs also take
`contact_force_tangents=`, and the VJPs return `lam_bar` last when given contacts. Omitted forces are zero. The residual
is the classical acceleration of each point contact and the time derivative of each wrench contact's twist, in their
coordinates; it is `Jc a + dJc v` except for a point contact in `LOCAL` axes, which adds `w x (Jc v)`, zero at rest.
`ContactSet32` goes with a `Model32`.

`arti.batch` takes the same keywords and functions, with forces of shape `(batch, force_dimension)`. On CUDA the set
and forces are batch state, as the external forces are:

```python
b.upload_contacts(contacts)
b.upload_contact_forces(lam_batch)                            # (batch, force_dimension)
tau = cu.rnea(b)                                              # includes the contacts
cu.rnea_vjp(b); lam_bar = b.download_contact_force_bar()
r = cu.contact_acceleration(b)
b.clear_contacts()
```
