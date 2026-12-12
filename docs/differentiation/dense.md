# Dense derivatives

The derivatives of RNEA and ABA as dense $n_v \times n_v$ matrices, and the inverse mass matrix. Use them when you need the whole Jacobian, for a linearization (MPC, iLQR, DDP) or a small model; for products with a vector, the [JVPs](jvp.md) and [VJPs](vjp.md) are much cheaper. [Tutorial 5](../tutorials/05-derivatives.md) is a gentler start.

Closed-form (not finite-difference, not autodiff) derivatives of the dynamics live in Python on the main
`articulus` module (and `articulus.batch` / `articulus.cuda`), and in C++ in dedicated headers
(`rnea_derivatives.hpp` and `aba_derivatives.hpp` are not pulled in by `articulus.hpp`; include
`inverse_mass_matrix.hpp` explicitly as well when using `inverse_mass_matrix`):

=== "Python"

    ```python
    import articulus as arti

    dtau_dq, dtau_dv = arti.rnea_derivatives(model, q, v, a)                    # (nv, nv) each
    da_dq, da_dv, da_dtau, a = arti.aba_derivatives(model, q, v, tau)           # da_dtau == M^-1
    Minv = arti.inverse_mass_matrix(model, q)                                   # (nv, nv)
    dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q_next, v_next = arti.step_derivatives(
        model, q, v, tau, dt
    )                                                                           # (nv, nv) each
    ```

=== "C++"

    ```cpp
    #include <articulus/algorithm/rnea_derivatives.hpp>
    #include <articulus/algorithm/aba_derivatives.hpp>
    #include <articulus/algorithm/inverse_mass_matrix.hpp>

    articulus::DerivativeWorkspace<double> derivatives(model);   // scratch, reused like Workspace
    const int nv = model.nv();
    std::vector<double> dtau_dq(nv * nv), dtau_dv(nv * nv);
    articulus::rnea_derivatives(model, workspace, derivatives, q, v, a,
                                dtau_dq.data(), dtau_dv.data());

    std::vector<double> ddq_dq(nv * nv), ddq_dv(nv * nv), ddq_dtau(nv * nv);
    articulus::aba_derivatives(model, workspace, derivatives, q, v, tau,
                               ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

    std::vector<double> Minv(nv * nv);
    articulus::inverse_mass_matrix(model, workspace, q, Minv.data());
    ```

* `rnea_derivatives` returns $\partial\boldsymbol{\tau}/\partial \boldsymbol{q}$ and $\partial\boldsymbol{\tau}/\partial \boldsymbol{v}$ at
  the given $(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a})$, and accepts an optional trailing `dtau_da` output to also write
  the mass matrix $\partial\boldsymbol{\tau}/\partial \boldsymbol{a} = \boldsymbol{M}(\boldsymbol{q})$ (the same matrix returned by `crba`).
* `inverse_mass_matrix` returns $\boldsymbol{M}(\boldsymbol{q})^{-1}$ directly from the articulated-body
  quantities (Featherstone's efficient recursion); it never factorizes or
  solves against a dense `M`.
* `aba_derivatives` returns $\partial \boldsymbol{a}/\partial \boldsymbol{q}$, $\partial \boldsymbol{a}/\partial \boldsymbol{v}$ and
  $\partial \boldsymbol{a}/\partial\boldsymbol{\tau}=\boldsymbol{M}^{-1}$ for the acceleration `aba` would produce, in one fused traversal;
  pass an optional trailing `double* a` to also receive that acceleration.
* All matrices are dense, row-major, $n_v\times n_v$. The derivative with respect to
  $\boldsymbol{q}$ is taken along the same local tangent directions $\boldsymbol{v}$ lives in (every
  joint's motion subspace is configuration-independent and manifold joints use
  the body-local perturbation $\boldsymbol{q}\,\exp(\delta \boldsymbol{q})$), so it is $n_v\times n_v$ even for
  joints with $n_q\ne n_v$. Both `rnea_derivatives` and `aba_derivatives` accept
  the same optional body-frame `external_forces` array as `rnea`/`aba`; the
  forces are treated as constant in their body frames.
* `DerivativeWorkspace` is a per-model scratch object like `Workspace` (it is
  not allocated per call). The scalar algorithms above are CPU-only.
* SIMD batch versions live in `articulus::simd` (headers
  `algorithm/simd/rnea_derivatives.hpp`, `inverse_mass_matrix.hpp` and
  `aba_derivatives.hpp`): `simd::rnea_derivatives(model, workspace, q, v, a[,
  external_forces], dtau_dq, dtau_dv)`, `simd::inverse_mass_matrix(model, workspace,
  q, Minv)` and `simd::aba_derivatives(model, workspace, q, v, tau[,
  external_forces], ddq_dq, ddq_dv, ddq_dtau[, a])`, plus `Batch`/`BatchView`
  overloads that take only the output pointers. Outputs use the same dense
  $n_v \times n_v$ batch layout as `simd::crba` (`out[(environment * nv + row) * nv +
  column]`). They need no `DerivativeWorkspace`: the `simd::Workspace`
  allocates its Minv/derivative scratch on the first call that needs it (so that
  first call allocates; later calls do not).
* CUDA versions live in `articulus::cuda` (headers `algorithm/cuda/rnea_derivatives.hpp`,
  `inverse_mass_matrix.hpp`, `aba_derivatives.hpp`): `cuda::rnea_derivatives(model,
  batch)`, `cuda::inverse_mass_matrix(model, batch)` and `cuda::aba_derivatives(model,
  batch)` work on the batch's own `q`, `v`, `a`/`tau` and external forces, like
  `cuda::rnea`/`aba`/`crba`. Results stay on the device and are read with
  `Batch::download_rnea_derivatives`, `download_inverse_mass_matrix` and
  `download_aba_derivatives` (or the `dtau_dq_device()`, `dtau_dv_device()`,
  `inverse_mass_matrix_device()`, `ddq_dq_device()`, `ddq_dv_device()` pointers), in the
  same robot-major $n_v \times n_v$ layout as `download_mass_matrix`.
  The device scratch (about 125-180 KB per robot on a humanoid in double, G1 to Talos) is allocated on the
  first call that needs it. `aba_derivatives` also writes the primal accelerations and
  overwrites the $\partial\boldsymbol{\tau}/\partial\boldsymbol{q}$, $\partial\boldsymbol{\tau}/\partial\boldsymbol{v}$ buffers (used as scratch).

## Derivatives with respect to external forces

`rnea_derivatives`/`aba_derivatives` hold `external_forces` fixed and return no
`dtau_dexternal`/`ddq_dexternal`, and there is no dedicated function for either: that
derivative is given directly by the (transposed) body Jacobian. By virtual work,
$\partial\boldsymbol{\tau}/\partial \boldsymbol{\mathcal{F}}_{\mathrm{ext},B}=-\boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T}$ (the
body Jacobian of `jacobian.hpp` in the body's own frame, transposed; RNEA subtracts the external forces) and
$\partial\boldsymbol{a}/\partial \boldsymbol{\mathcal{F}}_{\mathrm{ext},B}=\boldsymbol{M}(\boldsymbol{q})^{-1}\boldsymbol{J}_B(\boldsymbol{q})^{\mathsf T}$, so a dedicated
function can be constructed by composing `jacobian` and `inverse_mass_matrix`.

Composing those two dense primitives is also not the cheapest way to get it. `rnea_jvp`/
`aba_jvp` already accept an `external_force_tangent` array for exactly this: a single
directional derivative in $O(N_b)$, with no $\boldsymbol{J}_B$ or $\boldsymbol{M}^{-1}$ ever formed. Backward-propagating
one unit wrench component at body $B$ through the tree (the same transfer `rnea`'s own force
propagation already does) produces that column of $\boldsymbol{J}_B^{\mathsf T}$ for free, and `aba_jvp`'s
matrix-free $\boldsymbol{M}(\boldsymbol{q})^{-1}$ solve (reusing `aba`'s own cached articulated-body $\boldsymbol{\mathcal{U}}$/$\boldsymbol{D}$ factors) turns it directly
into the matching column of $\partial\boldsymbol{a}/\partial \boldsymbol{\mathcal{F}}_{\mathrm{ext},B}$ — so the dense
$n_v\times 6$ block for one body is six `rnea_jvp`/`aba_jvp` calls (one per wrench
component, `dq = dv = dtau = 0`, a unit `external_force_tangent`), each $O(N_b)$ and without
forming a dense `Minv`. Articulus does not ship that looping wrapper; build it at the
call site if the dense block is needed.

## Other dense derivatives & API reference

- **Other families:** dense derivatives also exist for [centroidal dynamics](../guides/centroidal.md) (`centroidal_dynamics_derivatives`), [constrained dynamics](../guides/constrained-dynamics.md) (`constrained_aba_derivatives`, `impulse_dynamics_derivatives`), and [configuration operations](configuration.md) (`integrate_derivatives`, `difference_derivatives`, `interpolate_derivatives`). See the [coverage table](coverage.md).
- **C++ API reference:** [`articulus`](../reference/cpp/articulus/dynamics-derivatives.md), [`articulus::simd`](../reference/cpp/simd/dynamics-derivatives.md), [`articulus::cuda`](../reference/cpp/cuda/dynamics-derivatives.md).
