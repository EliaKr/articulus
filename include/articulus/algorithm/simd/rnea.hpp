#pragma once

/**
 * @file rnea.hpp
 * @brief Packed CPU SIMD inverse dynamics.
 *
 * Generalized arrays are coordinate-major/environment-fastest; external
 * wrenches are body-major/environment-fastest and body-local.
 */

#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    /** @brief Compute inverse dynamics for every independent batch environment. */
    template <bool Validate, class T, int Width>
    void rnea_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
            articulus::detail::require_buffer(
                v, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "v input");
            articulus::detail::require_buffer(
                a, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "a input");
            articulus::detail::require_buffer(
                tau, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "tau output");
        }
#else
        (void)Validate;
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);

        using P = Pack<T, Width>;
        const int packed_batch_size = workspace.packed_batch_size();
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        workspace.parallel_for(packed_batch_size, [&](int packed_robot) {
            detail::DynamicsContext<T, Width> context { model, workspace, v, a, packed_robot,
                external_forces, tau };
            articulus::detail::algorithm_core::rnea(
                context, SpatialMotion<P> { { }, { -gravity_x, -gravity_y, -gravity_z } });
        });
    }

    // The raw workspace entry point retains boundary validation. Batch and
    // BatchView already validate their storage and ownership when constructed,
    // so their hot path goes directly through the unchecked implementation.
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
    {
        rnea_impl<true>(model, workspace, q, v, a, external_forces, tau);
    }

    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, T* tau)
    {
        rnea(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr), tau);
    }

    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Batch<T, Width>& batch)
    {
        rnea_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_data(), batch.tau_data());
    }

    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, BatchView<T, Width>& batch)
    {
        rnea_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_data(), batch.tau_data());
    }

} // namespace articulus::simd
