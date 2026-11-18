# JVPs: forward mode

A JVP returns the change of an algorithm's output along one direction of its inputs, $J\,\dot x$, in one or two extra passes over the tree, without assembling $J$. [Tutorial 6](../tutorials/06-jvp-vjp.md) is a gentler start.

When only one (or a few) directional derivatives are needed at a given state, computing
them directly is cheaper than assembling a full `nv x nv` Jacobian and then contracting it:

```cpp
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>

articulus::JvpWorkspace<double> jvp(model);   // scratch, reused like Workspace
std::vector<double> tau(nv), dtau(nv);
articulus::rnea_jvp(model, workspace, jvp, q, v, a, dq, dv, da, tau.data(), dtau.data());

std::vector<double> Mx(nv);
articulus::mass_matvec(model, workspace, jvp, q, dq_direction, Mx.data());   // M(q) . x, no M

std::vector<double> aba_a(nv), aba_da(nv);
articulus::aba_jvp(model, workspace, jvp, q, v, tau_input, dq, dv, dtau,
                   aba_a.data(), aba_da.data());

std::vector<double> Minv_x(nv);
articulus::inverse_mass_matvec(model, workspace, jvp, q, dtau.data(), Minv_x.data());   // M(q)^-1 . x, no Minv
```

* `rnea_jvp` returns `tau` (same as `rnea`) and `dtau`, the directional derivative of `tau`
  in direction `(dq, dv, da)`, in one extra `O(N_b)` tree pass over `rnea` itself (about
  twice its cost) — never building `dtau_dq`/`dtau_dv`. It mirrors `rnea`'s own local-frame
  recursion rather than `rnea_derivatives`'s world-frame one, and accepts the same optional
  `external_forces` array, plus an optional `external_force_tangent` array (a capability
  `rnea_derivatives` does not have, since it holds external forces fixed).
* `mass_matvec` returns `M(q) . x` directly, without ever assembling `M`. It is the special
  case of `rnea_jvp` with `dq = dv = 0`, `da = x` (RNEA is affine in its acceleration
  argument), implemented as its own cheaper recursion that skips the then-provably-zero
  velocity tangent and the primal `rnea` pass entirely — it needs only `q` and `x`.
* `aba_jvp` returns `a` (same as `aba`) and `da`, the directional derivative of
  `a` in direction `(dq, dv, dtau)`. It is built from `rnea_jvp`, evaluated at the
  ABA-consistent acceleration with `da = 0`, plus a matrix-free application of `M(q)^{-1}`
  that reuses (not recomputes) the articulated-inertia factorization `aba` itself already
  leaves behind — never building `ddq_dq`/`ddq_dv` or a dense `Minv`. Models with mimic
  joints are supported too: the matrix-free solve instead reuses the constraint-embedding
  factorization `aba`'s cluster recursion leaves behind, through a second, RHS-only pass
  over the same elimination tree.
* `inverse_mass_matvec` returns `M(q)^{-1} . x` directly, without ever assembling
  `Minv`. It is `aba_jvp`'s own chain rule with `dq = dv = 0`, so the RNEA-JVP term `g`
  vanishes identically and no primal `aba`/`rnea` pass runs at all; what remains is the
  position-only articulated-inertia factorization `inverse_mass_matrix` itself already
  builds, followed by `aba_jvp`'s matrix-free backward/forward solve against it — needing
  only `q` and `x`, and cheaper than `inverse_mass_matrix` itself (which still has to
  assemble the dense `nv x nv` output). Models with mimic joints are supported the same
  way `aba_jvp` supports them.
* All four also have a packed CPU SIMD backend (headers `algorithm/simd/rnea_jvp.hpp`,
  `mass_matvec.hpp`, `aba_jvp.hpp`, `inverse_mass_matvec.hpp`): the exact same shared
  recursions evaluated on `Width` independent robots per pack, including mimic-model
  support, with the batch layout `simd::rnea`/`aba`/`crba` already use (robot-major) --
  `simd::rnea_jvp(model, workspace, q, v, a, dq, dv, da[, external_forces,
  external_force_tangents], tau, dtau)`, `simd::mass_matvec(model, workspace, q, x, Mx)`,
  `simd::aba_jvp(model, workspace, q, v, tau, dq, dv, dtau[, external_forces,
  external_force_tangents], a, da)`, `simd::inverse_mass_matvec(model,
  workspace, q, x, z)`. They take no separate workspace of their own: the tangent scratch
  lives inside `Workspace<T, Width>`, allocated lazily on first use like the Minv/derivative
  scratch.
* All four also have a CUDA batch backend (headers `algorithm/cuda/rnea_jvp.hpp`,
  `mass_matvec.hpp`, `aba_jvp.hpp`, `inverse_mass_matvec.hpp`), one thread per robot,
  mirroring `cuda::aba`'s own `Batch<T>`-only call shape: `cuda::rnea_jvp(model, batch)`,
  `cuda::mass_matvec(model, batch)`, `cuda::aba_jvp(model, batch)`,
  `cuda::inverse_mass_matvec(model, batch)` (each with an optional trailing
  `cudaStream_t`). Tangent inputs go through `Batch::upload_dq`/`upload_dv`/`upload_da`/
  `upload_dtau`/`upload_external_force_tangent` and results through
  `Batch::rnea_jvp_dtau_device`/`mass_matvec_Mx_device`/`aba_jvp_da_device`/
  `inverse_mass_matvec_z_device` (or the generic `Batch::download`). `da` doubles as `mass_matvec`'s own
  input direction `x`, and `dtau` doubles as `inverse_mass_matvec`'s own `x`, the same
  role each plays on the scalar/SIMD backends; `aba_jvp`/`rnea_jvp` legitimately overwrite
  `Batch::a_data`/`tau_data` (same as `aba`/`rnea` themselves), so re-upload the original
  state between them if both are needed from the same inputs.
* As with `rnea_derivatives`/`aba_derivatives`, `dq` uses the same right (body-local)
  tangent layout as `v`, so it has length `nv` even when `nq != nv`.
