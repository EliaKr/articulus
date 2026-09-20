#pragma once

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

namespace articulus::simd
{

    // Compute forward dynamics for every robot in the batch. Generalized
    // vectors use coordinate-major, robot-fastest storage. External forces
    // use body-major, robot-fastest storage and are expressed in body frames.
    template <bool Validate, class T, int Width>
    void aba_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
            articulus::detail::require_buffer(
                v, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "v input");
            articulus::detail::require_buffer(
                tau, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "tau input");
            articulus::detail::require_buffer(
                a, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "a output");
        }
#else
        (void)Validate;
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);

        using P = Pack<T, Width>;
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
            detail::DynamicsContext<T, Width> context { model, workspace, v, nullptr, packed_robot,
                external_forces, nullptr, tau, a };
            articulus::detail::algorithm_core::forward_velocities(context);
            articulus::detail::algorithm_core::aba(
                context, SpatialMotion<P> { { }, { -gravity_x, -gravity_y, -gravity_z } });
        });
    }

    // The raw workspace entry point retains boundary validation. Batch and
    // BatchView already validate their storage and ownership when constructed,
    // so their hot path goes directly through the unchecked implementation.
    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
        aba_impl<true>(model, workspace, q, v, tau, external_forces, a);
    }

    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Batch<T, Width>& batch)
    {
        aba_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.tau_data(),
            batch.external_forces_data(), batch.a_data());
        batch.mark_generalized_accelerations();
    }

    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, BatchView<T, Width>& batch)
    {
        aba_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.tau_data(),
            batch.external_forces_data(), batch.a_data());
    }

} // namespace articulus::simd
