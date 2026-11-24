#pragma once

// step() keeping ABA's factorization (simd/detail/aba_factors.hpp), and a step_vjp that starts
// from it instead of running ABA again (internal: articulus.torch calls the first in its forward
// and the second in its backward). Only the ABA inside the step is kept: the integration's own
// VJP is cheap and reads v_next, the forward's output.

#include <articulus/algorithm/simd/detail/aba_factors.hpp>
#include <articulus/algorithm/simd/step.hpp>

namespace articulus::simd::detail
{

    // step(), also writing ABA's factorization into `factors` and the accelerations into `a`
    // (batch layout, like v).
    template <class T, int Width>
    void step_keep_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, T dt,
        const T* external_forces, const ContactForces<T>* contacts, T* q_next, T* v_next, T* a)
    {
        validate_step(dt);
        aba_keep_factors(model, workspace, factors, q, v, tau, external_forces, a, contacts);
        step_axpy(v, dt, a, v_next, step_size(model, workspace));
        step_integrate(model, workspace, q, v_next, dt, q_next);
    }

    // step_vjp()'s cotangents from what step_keep_factors() left in `factors` and `a` for the
    // same (q, v, tau, dt, external_forces, contacts), and its v_next.
    template <class T, int Width>
    void step_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, const T* a, T dt,
        const T* v_next, const T* q_next_bar, const T* v_next_bar, const T* external_forces,
        const ContactForces<T>* contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
        validate_step(dt);
        step_reverse_update(model, workspace, dt, v_next, q_next_bar, v_next_bar);
        auto& storage = workspace.step_storage();
        aba_vjp_from_factors(model, workspace, factors, q, v, tau, a, storage.a_bar.data(),
            external_forces, tau_bar, q_bar, v_bar, contacts);
        step_reverse_finish(model, workspace, q_bar, v_bar);
    }

} // namespace articulus::simd::detail
