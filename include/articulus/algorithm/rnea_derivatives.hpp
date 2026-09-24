#pragma once

/**
 * @file rnea_derivatives.hpp
 * @brief Analytical derivatives of recursive Newton--Euler inverse dynamics.
 */

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/detail/core/rnea_derivatives.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>

namespace articulus
{

    namespace detail
    {

        // Analytical (closed-form) derivatives, not finite differences or
        // autodiff. See detail/core/rnea_derivatives.hpp for the derivation.
        template <class T>
        void rnea_derivatives_unchecked(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
            const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            DynamicsContext<T> context { model, v, a, workspace.Xup.data(), workspace.v.data(),
                workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
                workspace.frame_a.data(), workspace.f.data(), external_forces, nullptr };
            context.world_v_data = derivatives.world_v_data();
            context.world_a_data = derivatives.world_a_data();
            context.inertia6_data = derivatives.inertia6_data();
            context.coriolis6_data = derivatives.coriolis6_data();
            context.coord_c0_data = derivatives.coord_c0_data();
            context.coord_dv_data = derivatives.coord_dv_data();
            context.coord_e_data = derivatives.coord_e_data();
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.world_subspace_data = workspace.world_subspace_data();
            context.ancestor_column_offset_data = workspace.ancestor_column_offset_data();
            context.ancestor_columns_data = workspace.ancestor_columns_data();
            // The backward pass only writes the structurally nonzero entries
            // (ancestor/subtree pairs); the outputs are documented dense, so
            // the rest must be zeroed here.
            const std::size_t nv2
                = static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv);
            std::fill(dtau_dq, dtau_dq + nv2, T(0));
            std::fill(dtau_dv, dtau_dv + nv2, T(0));
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            algorithm_core::rnea_derivatives(
                context, SpatialMotion<T> { Vec3<T> { }, -model.gravity });
        }

    } // namespace detail

    /**
     * @brief Compute analytical \f$\partial \tau/\partial q\f$ and \f$\partial \tau/\partial v\f$.
     *
     * Outputs are dense row-major \f$n_v\times n_v\f$ matrices. Configuration columns
     * use the same local tangent layout as `v`; \f$\partial \tau/\partial a=M(q)\f$ from
     * CRBA and is not recomputed here. External wrenches are held constant in
     * their body frames.
     */
    template <class T>
    void rnea_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        const std::size_t nv2
            = static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv);
        detail::require_buffer(dtau_dq, nv2, "dtau_dq output");
        detail::require_buffer(dtau_dv, nv2, "dtau_dv output");
#endif
        detail::rnea_derivatives_unchecked(
            model, workspace, derivatives, q, v, a, external_forces, dtau_dq, dtau_dv);
    }

    template <class T>
    void rnea_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a,
        const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv()), "a input");
        const std::size_t nv2
            = static_cast<std::size_t>(model.nv()) * static_cast<std::size_t>(model.nv());
        detail::require_buffer(dtau_dq, nv2, "dtau_dq output");
        detail::require_buffer(dtau_dv, nv2, "dtau_dv output");
#endif
        detail::rnea_derivatives_unchecked(
            model.view(), workspace, derivatives, q, v, a, external_forces, dtau_dq, dtau_dv);
    }

    template <class T>
    void rnea_derivatives(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a, T* dtau_dq,
        T* dtau_dv)
    {
        rnea_derivatives(model, workspace, derivatives, q, v, a,
            static_cast<const SpatialForce<T>*>(nullptr), dtau_dq, dtau_dv);
    }

    template <class T>
    void rnea_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* a, T* dtau_dq,
        T* dtau_dv)
    {
        rnea_derivatives(model, workspace, derivatives, q, v, a,
            static_cast<const SpatialForce<T>*>(nullptr), dtau_dq, dtau_dv);
    }

} // namespace articulus
