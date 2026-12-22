#pragma once

// clang-format off
/**
 * @file coriolis.hpp
 * @brief The Coriolis matrix, in a factorization with skew-symmetric @f$\dot M-2C@f$, and its products without forming it.
 *
 * @details
 * @f$C(q,v)@f$ satisfies @f$C(q,v)v=\mathrm{RNEA}(q,v,0)-g(q)@f$ with @f$\dot M-2C@f$
 * skew-symmetric. It collects velocity products only: armature, damping, friction and external
 * forces do not enter. Per body, @f$B(v,I)=\tfrac12([v]_{\times^{*}}I-I[v]_\times+(Iv)\bar\times)@f$, and
 * @f$C=\sum_iJ_i^{\mathsf T}(B_iJ_i+I_i\dot J_i)@f$.
 *
 * The matrix costs what `rnea_derivatives` costs; @f$Cx@f$, @f$C^{\mathsf T}x@f$ and their JVPs and
 * VJPs in @f$(q,v,x)@f$ are one tree pass each, with no second-order tensor.
 *
 * @guide{implementation,Section "Coriolis matrix and nonlinear effects"}
 *
 * The tangents are in `coriolis_jvp.hpp` and the cotangents in `coriolis_vjp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/detail/dense_derivatives.hpp>
#include <articulus/algorithm/detail/dynamics_products.hpp>
#include <articulus/algorithm/detail/mimic_tree.hpp>

namespace articulus
{

    namespace detail
    {

        // Runs on `model`, or with TreeLayout on a tree_view() of a mimic model, its entries then
        // accumulated onto the public coordinates (see mimic_tree.hpp): G^T C_tree G.
        template <bool TreeLayout, class T>
        void coriolis_matrix_run(const ModelView<T>& model, Workspace<T>& workspace,
            DerivativeWorkspace<T>& derivatives, const T* q, const T* v, T* C, int public_nv)
        {
            workspace.invalidate_body_state();
            compute_dynamics_kinematics(model, q, workspace);
            DynamicsContext<T, TreeLayout> context { model, v, nullptr, workspace.Xup.data(),
                workspace.v.data(), workspace.a.data(), workspace.c.data(),
                workspace.frame_v.data(), workspace.frame_a.data(), workspace.f.data(), nullptr,
                nullptr };
            context.world_v_data = derivatives.world_v_data();
            context.inertia6_data = derivatives.inertia6_data();
            context.coriolis6_data = derivatives.coriolis6_data();
            context.coord_dv_data = derivatives.coord_dv_data();
            context.minv_world_transform_data = workspace.minv_world_transform_data();
            int output_nv = model.nv;
            if constexpr (TreeLayout) {
                auto& tree = workspace.mimic_tree;
                context.world_subspace_data = tree.world_subspace.data();
                context.ancestor_column_offset_data = model.ancestor_column_offset;
                context.ancestor_columns_data = model.ancestor_columns;
                context.crba_map_data = tree.map.data();
                context.crba_weight_data = tree.weight.data();
                context.crba_public_nv = public_nv;
                output_nv = public_nv;
            } else {
                context.world_subspace_data = workspace.world_subspace_data();
                context.ancestor_column_offset_data = model.ancestor_column_offset;
                context.ancestor_columns_data = model.ancestor_columns;
            }
            const std::size_t entries
                = static_cast<std::size_t>(output_nv) * static_cast<std::size_t>(output_nv);
            std::fill(C, C + entries, T(0));
            context.dtau_dq_output = C;
            algorithm_core::coriolis_matrix(context);
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief The dense @f$n_v\times n_v@f$ Coriolis matrix, row-major (`C[row * nv + column]`).
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param C Output, @f$n_v\times n_v@f$ row-major.
     * @math @f$\dot M-2C@f$ is skew-symmetric, and @f$C(q,v)v@f$ is the Coriolis term of RNEA.
     * @complexity @f$O(N_bd^2)@f$ for tree depth @f$d@f$.
     * @see coriolis_matvec, nonlinear_effects
     */
    // clang-format on
    template <class T>
    void coriolis_matrix(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, T* C)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(
            C, static_cast<std::size_t>(model.nv) * model.nv, "Coriolis matrix output");
#endif
        if (model.nmimic > 0) {
            auto& tree = workspace.mimic_tree;
            detail::mimic_expand_positions(model, q, tree.q.data());
            detail::mimic_expand_rates(model, v, tree.v.data());
            detail::coriolis_matrix_run<true>(detail::tree_view(model), workspace, derivatives,
                tree.q.data(), tree.v.data(), C, model.nv);
        } else {
            detail::coriolis_matrix_run<false>(model, workspace, derivatives, q, v, C, 0);
        }
    }

    /** @overload */
    template <class T>
    void coriolis_matrix(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, T* C)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
#endif
        coriolis_matrix(model.view(), workspace, derivatives, q, v, C);
    }

    // clang-format off
    /**
     * @brief @f$y=C(q,v)x@f$ without forming @f$C@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* x, T* y)
    {
        detail::require_coordinate_arrays(model, v, x, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_matvec(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* x, T* y)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        coriolis_matvec(model.view(), workspace, q, v, x, y);
    }

    // clang-format off
    /**
     * @brief @f$y=C(q,v)^{\mathsf T}x@f$ without forming @f$C@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec(const ModelView<T>& model, Workspace<T>& workspace, const T* q,
        const T* v, const T* x, T* y)
    {
        detail::require_coordinate_arrays(model, v, x, y);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_transpose_matvec(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* x, T* y)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        coriolis_transpose_matvec(model.view(), workspace, q, v, x, y);
    }

} // namespace articulus
