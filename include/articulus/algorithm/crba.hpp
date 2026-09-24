#pragma once

/**
 * @file crba.hpp
 * @brief Composite rigid-body computation of the dense mass matrix.
 */

#include <articulus/algorithm/detail/core/crba.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <cstddef>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void crba_unchecked(const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* M)
        {
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, q, workspace);
            // Only the fields CRBA actually touches (model, Xup, and the
            // composite-inertia scratch it shares with ABA) are supplied;
            // every other DynamicsContext pointer defaults to null and is
            // never dereferenced by the crba() core recursion.
            DynamicsContext<T> context { model, nullptr, nullptr, workspace.Xup.data(), nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                workspace.articulated_inertia.data() };
            context.crba_composite_inertia_data = workspace.crba_composite_inertia_data();
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            context.world_subspace_data = workspace.world_subspace_data();
            context.ancestor_column_offset_data = workspace.ancestor_column_offset_data();
            context.ancestor_columns_data = workspace.ancestor_columns_data();
            algorithm_core::crba_world(context, M);
        }

    } // namespace detail

    /**
     * @brief Compute the dense row-major joint-space mass matrix \f$M(q)\f$.
     *
     * CRBA is position-only; unlike RNEA and ABA it does not read `v`, `a`,
     * `tau`, or external forces. `M` is the acceleration slope of RNEA and is
     * the mass matrix used by ABA, although ABA normally avoids materializing it.
     */
    template <class T>
    void crba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, T* M)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            M, static_cast<std::size_t>(model.nv) * static_cast<std::size_t>(model.nv), "M output");
#endif
        detail::crba_unchecked(model, workspace, q, M);
    }

    template <class T> void crba(const Model<T>& model, Workspace<T>& workspace, const T* q, T* M)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(M,
            static_cast<std::size_t>(model.nv()) * static_cast<std::size_t>(model.nv()),
            "M output");
#endif
        detail::crba_unchecked(model.view(), workspace, q, M);
    }

} // namespace articulus
