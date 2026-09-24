#pragma once

/**
 * @file mass_matrix_inverse.hpp
 * @brief Direct articulated-body computation of \f$M(q)^{-1}\f$.
 */

#include <articulus/algorithm/detail/core/mass_matrix_inverse.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <algorithm>
#include <limits>

namespace articulus
{

    namespace detail
    {

        // Minv(q) is position-only, like crba()'s M(q): velocity, tau, and
        // external forces never enter Featherstone's Table 6.5 recursion, so
        // they are held at zero here rather than exposed as parameters.
        template <class T>
        void mass_matrix_inverse_unchecked(
            const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(), nullptr,
                nullptr };
            // tau_input stays nullptr (reads as zero - see DynamicsContext::tau()):
            // Minv is position-only, so no per-call allocation is needed here.
            context.articulated_inertia_data = workspace.articulated_inertia.data();
            context.articulated_U_data = workspace.articulated_U.data();
            context.articulated_bias_data = workspace.articulated_bias.data();
            context.articulated_D_factor_data = workspace.articulated_D_factor.data();
            context.articulated_D_inverse_scalar_data
                = workspace.articulated_D_inverse_scalar.data();
            context.articulated_u_data = workspace.articulated_u.data();
            context.crba_subtree_force_data = workspace.crba_subtree_force_data();
            context.crba_subtree_column_offset_data = workspace.crba_subtree_column_offset_data();
            context.crba_subtree_columns_data = workspace.crba_subtree_columns_data();
            context.crba_subtree_child_offset_data = workspace.crba_subtree_child_offset_data();
            context.crba_composite_inertia_data = workspace.crba_composite_inertia_data();
            context.mass_matrix_inverse_fcrb_data = workspace.mass_matrix_inverse_fcrb_data();
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.world_subspace_data = workspace.world_subspace_data();
            context.minv_world_u_data = workspace.minv_world_u_data();
            context.minv_world_udinv_data = workspace.minv_world_udinv_data();
            try {
                if (!algorithm_core::mass_matrix_inverse(context, Minv)) {
                    context.handle_aba_failure(0);
                }
            } catch (...) {
                // Same policy as ABA: a failed call never leaves a partly written or
                // stale result. (The failure handler throws from inside the core.)
                std::fill(Minv, Minv + static_cast<std::size_t>(model.nv) * model.nv,
                    std::numeric_limits<T>::quiet_NaN());
                throw;
            }
        }

    } // namespace detail

    /**
     * @brief Compute the dense row-major inverse mass matrix \f$M(q)^{-1}\f$.
     *
     * The result has `model.nv()` rows and columns and uses a dedicated
     * articulated-body recursion rather than factoring a separately formed
     * CRBA matrix.
     */
    template <class T>
    void mass_matrix_inverse(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(Minv,
            static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv), "Minv output");
#endif
        detail::mass_matrix_inverse_unchecked(model, workspace, q, Minv);
    }

    template <class T>
    void mass_matrix_inverse(const Model<T>& model, Workspace<T>& workspace, const T* q, T* Minv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(Minv,
            static_cast<std::size_t>(model.nv()) * static_cast<std::size_t>(model.nv()),
            "Minv output");
#endif
        detail::mass_matrix_inverse_unchecked(model.view(), workspace, q, Minv);
    }

} // namespace articulus
