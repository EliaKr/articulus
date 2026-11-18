# VJPs: reverse mode

A VJP returns the cotangents of every input for a cotangent on the output, $J^{\mathsf T}\bar y$: with $\bar y = \partial L/\partial y$, the gradient of a loss. It is what backpropagation through the dynamics needs, and costs a few passes over the tree, without assembling $J$. [Tutorial 6](../tutorials/06-jvp-vjp.md) is a gentler start.

The reverse-mode companion to JVP: given a cotangent on `rnea`'s or `aba`'s own output
(e.g. the gradient of a scalar loss with respect to `tau` or `a`, backpropagated this
far), compute the cotangents on every input directly, again without ever assembling a
Jacobian:

```cpp
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>

articulus::VjpWorkspace<double> vjp(model);   // scratch, reused like Workspace
std::vector<double> tau(nv), q_bar(nv), v_bar(nv), a_bar(nv);
articulus::rnea_vjp(model, workspace, vjp, q, v, a, tau_bar, tau.data(),
                    q_bar.data(), v_bar.data(), a_bar.data());

std::vector<double> aba_a(nv), tau_bar_out(nv), q_bar2(nv), v_bar2(nv);
articulus::aba_vjp(model, workspace, vjp, q, v, tau_input, a_bar,
                   aba_a.data(), tau_bar_out.data(), q_bar2.data(), v_bar2.data());
```

* `rnea_vjp` returns `tau` (same as `rnea`) and `(q_bar, v_bar, a_bar)`, the cotangents of
  `tau_bar` (a cotangent on `tau`) with respect to `(q, v, a)`, in one extra `O(N_b)` tree
  pass — never building `dtau_dq`/`dtau_dv`/`M`. It reverses `rnea`'s own forward/backward
  recursion one pass at a time, each pass transposed directly against the primal code
  (not re-derived abstractly from the dense Jacobians), and satisfies the adjoint identity
  $\bar\tau\cdot\delta\tau=\bar q\cdot\delta q+\bar v\cdot\delta v+\bar a\cdot\delta a$ for
  every tangent direction `rnea_jvp` would accept, to floating-point precision (not just up
  to a finite-difference step). Models with mimic joints are supported: a mimic body's
  cotangent reduces onto its source scaled by the mimic multiplier, the adjoint of the
  forward projection `rnea`'s own mimic torque accumulation performs.
* `aba_vjp` returns `a` (same as `aba`) and `(tau_bar, q_bar, v_bar)`, the cotangents of
  `a_bar` (a cotangent on `a`) with respect to `(tau, q, v)`. From differentiating the
  identity $\mathrm{RNEA}(q,v,\mathrm{ABA}(q,v,\tau))\equiv\tau$ and dualizing:
  $\bar\tau=M(q)^{-1}\bar a=:z$ (the same matrix-free solve `aba_jvp` uses, reusing `aba`'s
  own cached articulated-inertia factorization — never building a dense `Minv`), then
  $\bar q=-\bar q_{\mathrm{rnea\_vjp}}(z)$, $\bar v=-\bar v_{\mathrm{rnea\_vjp}}(z)$ (i.e.
  `rnea_vjp`'s own `q_bar`/`v_bar` seeded with `tau_bar = z`, negated). Models with mimic
  joints are supported the same way `aba_jvp` supports them (the matrix-free solve reuses
  the constraint-embedding factorization through a second, RHS-only pass).
* Both also have a packed CPU SIMD backend (headers `algorithm/simd/rnea_vjp.hpp`,
  `aba_vjp.hpp`): the exact same shared recursions evaluated on `Width` independent robots
  per pack, including mimic-model support, with the same batch layout as `simd::rnea_jvp`/
  `aba_jvp` — `simd::rnea_vjp(model, workspace, q, v, a, tau_bar[, external_forces], tau,
  q_bar, v_bar, a_bar)`, `simd::aba_vjp(model, workspace, q, v, tau, a_bar[,
  external_forces], a, tau_bar, q_bar, v_bar)`. No separate workspace: the cotangent
  scratch lives inside `Workspace<T, Width>`, allocated lazily on first use.
* Both also have a CUDA batch backend (headers `algorithm/cuda/rnea_vjp.hpp`,
  `aba_vjp.hpp`), one thread per robot: `cuda::rnea_vjp(model, batch)`, `cuda::aba_vjp(model,
  batch)` (each with an optional trailing `cudaStream_t`). Cotangent inputs go through
  `Batch::upload_tau_bar`/`upload_a_bar` and results through
  `Batch::rnea_vjp_q_bar_device`/`v_bar_device`/`a_bar_device` and
  `Batch::aba_vjp_tau_bar_device`/`q_bar_device`/`v_bar_device` (or the generic
  `Batch::download`); `aba_vjp`/`rnea_vjp` legitimately overwrite `Batch::a_data`/`tau_data`
  (same as `aba`/`rnea` themselves), so re-upload the original state between them if both
  are needed from the same inputs.
* As with `rnea_jvp`/`aba_jvp`, `q_bar` uses the same right (body-local) tangent layout as
  `v_bar`, so it has length `nv` even when `nq != nv`. Neither function differentiates
  with respect to external forces; see the next section for that.
