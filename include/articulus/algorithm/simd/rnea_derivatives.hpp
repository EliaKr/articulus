#pragma once

// clang-format off
/**
 * @file rnea_derivatives.hpp
 * @brief Packed CPU SIMD analytical RNEA derivatives.
 *
 * @details
 * Closed-form @f$\partial\tau/\partial q@f$ and @f$\partial\tau/\partial v@f$ (see
 * `articulus::rnea_derivatives` for the derivation) with one robot per lane. The derivative
 * scratch (world-frame body matrices and per-coordinate vectors, about @f$0.3\,\mathrm{MB}@f$ per
 * worker for a humanoid) lives in the `Workspace` and is allocated on the first call; no separate
 * `DerivativeWorkspace` is needed.
 */
// clang-format on

#include <articulus/algorithm/detail/core/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

namespace articulus::simd
{

    // Mimic models: the derivatives of the tree layout projected onto the independent coordinates.
    template <class T, int Width>
    void rnea_derivatives_mimic(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv);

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
        if (workspace.has_mimic()) {
            rnea_derivatives_mimic(model, workspace, q, v, a, external_forces, dtau_dq, dtau_dv);
            return;
        }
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

    template <class T, int Width>
    void rnea_derivatives_mimic(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv)
    {
        auto& tree = workspace.tree_state();
        detail::mimic_expand_positions(model, workspace, q, tree.q.data());
        detail::mimic_expand_rates(model, workspace, v, tree.v.data());
        detail::mimic_expand_rates(model, workspace, a, tree.a.data());
        rnea_derivatives_impl<false>(workspace.tree_model(), workspace.tree_workspace(),
            tree.q.data(), tree.v.data(), tree.a.data(), external_forces, tree.dense_a.data(),
            tree.dense_b.data());
        detail::mimic_project_matrix(model, workspace, tree.dense_a.data(), dtau_dq);
        detail::mimic_project_matrix(model, workspace, tree.dense_b.data(), dtau_dv);
    }

    // clang-format off
    /**
     * @brief Compute dense @f$\partial\tau/\partial q@f$ and @f$\partial\tau/\partial v@f$ for
     * every environment.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace (derivative scratch allocated on first use).
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `a`.
     * @param a Accelerations, same layout.
     * @param external_forces Optional body-local wrenches (constant in each body frame), or
     * `nullptr`.
     * @param dtau_dq Output, `dtau_dq[(row * nv + column) * batch_size + env]`, dense.
     * @param dtau_dv Output, same layout, dense.
     *
     * Matrices use `out[(row * nv + column) * batch_size + environment]`.
     * The first call allocates derivative-only workspace storage.
     *
     * @math
     * With composite world-frame matrices @f$I^c_j,C^c_j@f$ and per-coordinate vectors
     * @f$c_{0,k},\delta v_k,e_k@f$: for @f$k@f$ at or above @f$j@f$,
     * @f$\partial\tau_j/\partial q_k=I^c_js_j\cdot c_{0,k}+(C^c_j)^{\mathsf T}s_j\cdot\delta v_k@f$
     * and
     * @f$\partial\tau_j/\partial v_k=(C^c_j)^{\mathsf T}s_j\cdot s_k-I^c_js_j\cdot e_k@f$; entries
     * between coordinates not on a common root path are zero. The derivative is taken on the
     * manifold (right trivialization).
     * @hint Outputs are zero-filled for the structural zeros (they are documented dense).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const SpatialForce<T>* external_forces, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives_impl<true>(model, workspace, q, v, a, external_forces, dtau_dq, dtau_dv);
    }

    // clang-format off
    /**
     * @overload
     * @brief `rnea_derivatives` on raw batch arrays with an explicit `Workspace`
     * (boundary-validated when validation is enabled).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr),
            dtau_dq, dtau_dv);
    }

    // clang-format off
    /**
     * @overload
     * @brief `rnea_derivatives` on a `Batch`: reads `q`, `v`, `a`, and the external wrenches from
     * the batch's own packed storage.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Batch<T, Width>& batch, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), batch.external_forces_data(), dtau_dq, dtau_dv);
    }

    // clang-format off
    /**
     * @overload
     * @brief `rnea_derivatives` on a `BatchView` over caller-owned state (no copy; `q`, `v`, `a`,).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, BatchView<T, Width>& batch, T* dtau_dq, T* dtau_dv)
    {
        rnea_derivatives_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.a_data(), batch.external_forces_data(), dtau_dq, dtau_dv);
    }

} // namespace articulus::simd
