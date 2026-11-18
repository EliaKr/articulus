# Simulation steps

A step advances every robot by one semi-implicit Euler step, `v' = v + dt a` then `q' = integrate(q, v', dt)` (the
floating base on SE(3), every joint on its own group), with `a` from `aba` (given contact forces optional) or from
`constrained_aba`. Both take body-local wrenches (`external_forces`, in `aba`'s batch layout
`[(robot * num_bodies + body) * 6 + component]`, in both namespaces), and the forces of a second contact set (the
`applied` forces) enter the constrained step as `tau + J_a^T f_a`. The JVPs and VJPs are those of the composition; tangents and cotangents of `q` are in the
tangent layout of `v`, as for `aba_vjp`.

```cpp
#include <articulus/algorithm/simd/step.hpp>

simd::step(model, ws, q, v, tau, dt, q_next, v_next);                     // outputs may be q and v
simd::step(model, ws, q, v, tau, dt, articulus::ContactForces<double> { &contacts, forces }, q_next, v_next);
simd::step_jvp(model, ws, q, v, tau, dq, dv, dtau, dt, q_next, v_next, dq_next, dv_next);
simd::step_vjp(model, ws, q, v, tau, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, tau_bar);
simd::step(model, ws, q, v, tau, dt, body_wrenches, &given, q_next, v_next);   // either may be null

const articulus::ContactForces<double> applied { &wrenches, wrench_values };    // optional
simd::constrained_step(model, ws, contacts, q, v, tau, dt, settings, q_next, v_next, lambda, references, &applied,
    body_wrenches);
simd::constrained_step_vjp(model, ws, contacts, q, v, tau, dt, v_next, q_next_bar, v_next_bar, lambda_bar, settings,
    lambda, q_bar, v_bar, tau_bar, references, &applied, body_wrenches);   // applied.cotangents receives f_a's
```

The VJPs take the step's own `v_next` and recompute the dynamics; a null `q_next_bar`, `v_next_bar` or `lambda_bar` is
zero. Given forces' tangents and cotangents go through `ContactForces::tangents` and `::cotangents`, as for `aba`; the
body wrenches' tangents are a JVP argument (`external_force_tangents`), and their cotangent is `J_i(q) tau_bar`, the
bodies' local velocities at `v = tau_bar` (`forward_velocities`), so no VJP returns it. With
`settings.warm_start`, `lambda` is also the solver's initial guess (pass the previous step's). The SIMD scratch is
allocated in the workspace on the first call.

`cuda::step`, `step_jvp`, `step_vjp`, `constrained_step`, `constrained_step_jvp` and `constrained_step_vjp` run on the
batch's uploaded state, tangents and attached contact set, into device arrays of the caller in the batch layout (which
may be the batch's own `q_data()` and `v_data()`). They read the batch's uploaded body wrenches (and their tangents), as
`cuda::aba` and `cuda::constrained_aba` do. A batch holds one contact set, so applied forces go into `tau`: compute
`J_a^T f_a` with `cuda::contact_jacobian_transpose_matvec` on a batch holding their set and add it before uploading;
its cotangent is the step's `tau_bar`.
