#pragma once

// clang-format off
/**
 * @file coriolis.hpp
 * @brief The Coriolis matrix, in a factorization with skew-symmetric @f$\dot M-2C@f$, and its products without forming it.
 *
 * @details
 * @f$C(q,v)@f$ satisfies @f$C(q,v)v=\mathrm{RNEA}(q,v,0)-g(q)@f$ with @f$\dot M-2C@f$
 * skew-symmetric. It collects velocity products only: armature, damping, friction and external
 * forces do not enter. Per body, @f$B(v,I)=\tfrac12(v\times^{*}I-Iv\times+(Iv)\bar\times)@f$, and
 * @f$C=\sum_iJ_i^{\mathsf T}(B_iJ_i+I_i\dot J_i)@f$.
 *
 * The matrix costs what `rnea_derivatives` costs; @f$Cx@f$, @f$C^{\mathsf T}x@f$ and their JVPs and
 * VJPs in @f$(q,v,x)@f$ are one tree pass each, with no second-order tensor.
 *
 * @guide{implementation,Section "Coriolis matrix and nonlinear effects"}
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
                context.ancestor_column_offset_data = tree.ancestor_column_offset.data();
                context.ancestor_columns_data = tree.ancestor_columns.data();
                context.crba_map_data = tree.map.data();
                context.crba_weight_data = tree.weight.data();
                context.crba_public_nv = public_nv;
                output_nv = public_nv;
            } else {
                context.world_subspace_data = workspace.world_subspace_data();
                context.ancestor_column_offset_data = workspace.ancestor_column_offset_data();
                context.ancestor_columns_data = workspace.ancestor_columns_data();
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
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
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
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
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
        coriolis_matrix(model.view(), workspace, derivatives, q, v, C);
    }

    // clang-format off
    /**
     * @brief @f$C(q,v)@f$ and its tangent @f$dC=\partial_qC[dq]+C(q,dv)@f$, both dense and row-major.
     *
     * @param C Output, @f$n_v\times n_v@f$, or null.
     * @param dC Output, @f$n_v\times n_v@f$.
     * @complexity One forward and one backward pass, @f$O(N_bd^2)@f$ for tree depth @f$d@f$, as
     * `coriolis_matrix`.
     * @see coriolis_matvec_jvp
     */
    // clang-format on
    template <class T>
    void coriolis_matrix_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv, T* C,
        T* dC)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            dC, static_cast<std::size_t>(model.nv) * model.nv, "Coriolis matrix tangent output");
#endif
        detail::require_coordinate_arrays(model, v, dq, dv);
        detail::dense_jvp_run<T>(
            model, workspace, derivatives, q, v, dq, dv, C, dC, nullptr, nullptr);
    }

    /** @overload */
    template <class T>
    void coriolis_matrix_jvp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* dq, const T* dv, T* C,
        T* dC)
    {
        coriolis_matrix_jvp(model.view(), workspace, derivatives, q, v, dq, dv, C, dC);
    }

    // clang-format off
    /**
     * @brief The gradients of @f$\bar C\cdot C(q,v)@f$, for a dense row-major cotangent
     * @f$\bar C@f$: @f$\bar q@f$ and @f$\bar v@f$, overwritten.
     *
     * @param v_bar Output, or null.
     * @complexity One forward and one backward pass of `coriolis_matrix`, and one more of each
     * over 6-vectors.
     * @see coriolis_matvec_vjp
     */
    // clang-format on
    template <class T>
    void coriolis_matrix_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* C_bar, T* q_bar,
        T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::validate_derivative_workspace(model, derivatives);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            C_bar, static_cast<std::size_t>(model.nv) * model.nv, "Coriolis matrix cotangent");
#endif
        detail::require_coordinate_arrays(model, v, q_bar);
        detail::dense_vjp_run<T>(
            model, workspace, derivatives, q, v, C_bar, nullptr, nullptr, q_bar, v_bar);
    }

    /** @overload */
    template <class T>
    void coriolis_matrix_vjp(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, const T* q, const T* v, const T* C_bar, T* q_bar,
        T* v_bar)
    {
        coriolis_matrix_vjp(model.view(), workspace, derivatives, q, v, C_bar, q_bar, v_bar);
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
        coriolis_transpose_matvec(model.view(), workspace, q, v, x, y);
    }

    // clang-format off
    /**
     * @brief @f$y=Cx@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const T* dq, const T* dv,
        const T* dx, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, x, dq, dv, dx, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_matvec_jvp(const Model<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
        const T* q, const T* v, const T* x, const T* dq, const T* dv, const T* dx, T* y, T* dy)
    {
        coriolis_matvec_jvp(model.view(), workspace, jvp, q, v, x, dq, dv, dx, y, dy);
    }

    // clang-format off
    /**
     * @brief @f$y=C^{\mathsf T}x@f$ and its tangent along @f$(\delta q,\delta v,\delta x)@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const T* dq, const T* dv,
        const T* dx, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, v, x, dq, dv, dx, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.dx = dx;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_transpose_matvec_jvp>(
            model, workspace, &jvp, nullptr, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const T* v, const T* x, const T* dq, const T* dv,
        const T* dx, T* y, T* dy)
    {
        coriolis_transpose_matvec_jvp(model.view(), workspace, jvp, q, v, x, dq, dv, dx, y, dy);
    }

    // clang-format off
    /**
     * @brief @f$y=Cx@f$ and the cotangents of @f$\bar y@f$ in @f$(q,v,x)@f$; @f$\bar x=C^{\mathsf T}\bar y@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar,
        T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = x;
        arguments.y_bar = y_bar;
        arguments.y = y;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = x_bar;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_matvec_vjp(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar, T* v_bar, T* x_bar)
    {
        coriolis_matvec_vjp(model.view(), workspace, vjp, q, v, x, y_bar, y, q_bar, v_bar, x_bar);
    }

    // clang-format off
    /**
     * @brief @f$y=C^{\mathsf T}x@f$ and the cotangents of @f$\bar y@f$: since @f$\bar y\cdot C^{\mathsf T}x=x\cdot C\bar y@f$ this is `coriolis_matvec_vjp` with the two swapped, and @f$\bar x=C\bar y@f$.
     */
    // clang-format on
    template <class T>
    void coriolis_transpose_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar,
        T* v_bar, T* x_bar)
    {
        detail::require_coordinate_arrays(model, v, x, y_bar, y, q_bar, v_bar, x_bar);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.x = y_bar;
        arguments.y_bar = x;
        arguments.y = x_bar;
        arguments.q_bar = q_bar;
        arguments.v_bar = v_bar;
        arguments.x_bar = y;
        detail::run_dynamics_product<detail::DynamicsProduct::coriolis_matvec_vjp>(
            model, workspace, nullptr, &vjp, q, arguments);
    }

    /** @overload */
    template <class T>
    void coriolis_transpose_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const T* q, const T* v, const T* x, const T* y_bar, T* y, T* q_bar,
        T* v_bar, T* x_bar)
    {
        coriolis_transpose_matvec_vjp(
            model.view(), workspace, vjp, q, v, x, y_bar, y, q_bar, v_bar, x_bar);
    }

} // namespace articulus
