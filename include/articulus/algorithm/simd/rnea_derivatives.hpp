#pragma once

/** @file rnea_derivatives.hpp @brief Packed CPU SIMD analytical RNEA derivatives. */

#include <articulus/algorithm/detail/core/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    template <bool Validate, class T, int Width>
    void rnea_derivatives_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            articulus::detail::require_buffer(v, batch * model.nv(), "v input");
            articulus::detail::require_buffer(a, batch * model.nv(), "a input");
            articulus::detail::require_buffer(
                dtau_dq, batch * model.nv() * model.nv(), "dtau_dq output");
            articulus::detail::require_buffer(
                dtau_dv, batch * model.nv() * model.nv(), "dtau_dv output");
        }
#else
        (void)Validate;
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);
        auto& storage = workspace.derivative_storage();

        using P = Pack<T, Width>;
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            detail::DynamicsContext<T, Width> context { model, workspace, v, a, packed_robot,
                external_forces, nullptr };
            context.storage = &storage;
            context.slot = worker;
            // The recursion only writes structurally nonzero entries; the
            // outputs are dense.
            const std::size_t count = static_cast<std::size_t>(model.nv()) * model.nv();
            std::fill(context.dtau_dq_block(), context.dtau_dq_block() + count, P { });
            std::fill(context.dtau_dv_block(), context.dtau_dv_block() + count, P { });
            articulus::detail::algorithm_core::rnea_derivatives(
                context, SpatialMotion<P> { { }, { -gravity_x, -gravity_y, -gravity_z } });
            context.write_matrix(dtau_dq, context.dtau_dq_block());
            context.write_matrix(dtau_dv, context.dtau_dv_block());
        });
    }

    /**
     * @brief Compute dense \f$\partial \tau/\partial q\f$ and \f$\partial \tau/\partial v\f$ for every environment.
     *
     * Matrices use `out[(row * nv + column) * batch_size + environment]`.
     * The first call allocates derivative-only workspace storage.
     */
    // dtau[(row * nv + column) * batch_size + environment] (see crba()). The
    // first call allocates the derivative scratch.
    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives_impl<true>(model, workspace, q, v, a, external_forces, dtau_dq, dtau_dv);
    }

    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr),
            dtau_dq, dtau_dv);
    }

    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Batch<T, Width>& batch, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), batch.external_forces_data(), dtau_dq, dtau_dv);
    }

    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, BatchView<T, Width>& batch, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), batch.external_forces_data(), dtau_dq, dtau_dv);
    }

} // namespace articulus::simd
