#pragma once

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
            context.crba_subtree_force_data = workspace.crba_subtree_force_data();
            context.crba_subtree_column_offset_data
                = workspace.crba_subtree_column_offset_data();
            context.crba_subtree_columns_data = workspace.crba_subtree_columns_data();
            context.crba_subtree_local_column_data
                = workspace.crba_subtree_local_column_data();
            context.crba_composite_inertia_data = workspace.crba_composite_inertia_data();
            algorithm_core::crba_subtree(context, M);
        }

    } // namespace detail

    // Joint-space mass matrix M(q), dense and row-major with model.nv() rows
    // and columns. Position-only: unlike RNEA and ABA, CRBA does not need v.
    // M is exactly RNEA's slope in a (tau = M(q) a + h(q, v)), so it is also
    // usable as ABA's mass matrix, e.g. to solve M x = rhs directly instead
    // of going through ABA's articulated-body elimination.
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
