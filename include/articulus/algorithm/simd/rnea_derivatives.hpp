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
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

namespace articulus::simd
{

    namespace detail
    {

        // Mimic models: the derivatives of the tree layout projected onto the independent
        // coordinates.
        template <bool AtRest = false, class T, int Width>
        void rnea_derivatives_mimic(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* external_forces, T* dtau_dq, T* dtau_dv,
            const ContactForces<T>* contacts = nullptr, T* mass_matrix = nullptr);

        // With `AtRest`, `v` must be zero, gravity is left out and only `dtau_dq` is written
        // (`dtau_dv` may be null; see core/rnea_derivatives.hpp).
        template <bool Validate, bool AtRest = false, class T, int Width>
        void rnea_derivatives_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* external_forces, T* dtau_dq, T* dtau_dv,
            const ContactForces<T>* contacts = nullptr, T* mass_matrix = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                validate_workspace(model, workspace);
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
            validate_contacts(model, workspace, contacts);
            if (workspace.has_mimic()) {
                rnea_derivatives_mimic<AtRest>(model, workspace, q, v, a, external_forces, dtau_dq,
                    dtau_dv, contacts, mass_matrix);
                return;
            }
            workspace.invalidate_body_state();
            auto& storage = workspace.derivative_storage();
            const ContactSetView<T> contact_arrays = contact_view(contacts);

            using P = Pack<T, Width>;
            const std::size_t entries = static_cast<std::size_t>(model.nv()) * model.nv();
            const int nv = model.nv();
            if (!AtRest && mass_matrix != nullptr) {
                const std::array<TileOutput<T>, 1> outputs {
                    { { mass_matrix, entries, TileStart::zero } }
                };
                for_each_block_tile<false>(model, workspace, q, outputs,
                    [&](int packed_robot, int worker, PackBlock<T, Width>& block,
                        const OutputTile<T, 1>& tile) {
                        const T* pack_v = block.input(v, nv);
                        const T* pack_a = block.input(a, nv);
                        DynamicsPassContext<T, Width> context { model, workspace, pack_v, pack_a,
                            packed_robot, external_forces, nullptr };
                        context.slot = worker;
                        context.storage = &storage;
                        context.rnea_mass_tile = tile.output(0);
                        block.attach(context);
                        tile.attach(context);
                        attach_contacts(context, contacts, contact_arrays);
                        std::fill(
                            context.dtau_dq_block(), context.dtau_dq_block() + entries, P { });
                        std::fill(
                            context.dtau_dv_block(), context.dtau_dv_block() + entries, P { });
                        articulus::detail::algorithm_core::rnea_derivatives<false, true>(
                            context, workspace.root_acceleration(packed_robot));
                        context.scatter_packed_matrix(context.dtau_dv_block(), dtau_dv, 3);
                        context.scatter_packed_matrix(context.dtau_dq_block(), dtau_dq, 3);
                    });
                return;
            }
            for_each_block_pack<false>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    DynamicsPassContext<T, Width> context { model, workspace, pack_v, pack_a,
                        packed_robot, external_forces, nullptr };
                    context.slot = worker;
                    context.storage = &storage;
                    block.attach(context);
                    attach_contacts(context, contacts, contact_arrays);
                    // The recursion only writes structurally nonzero entries; the
                    // outputs are dense.
                    std::fill(context.dtau_dq_block(), context.dtau_dq_block() + entries, P { });
                    if constexpr (AtRest) {
                        articulus::detail::algorithm_core::rnea_derivatives<true>(
                            context, SpatialMotion<P> { });
                        context.scatter_packed_matrix(context.dtau_dq_block(), dtau_dq, 1);
                    } else {
                        std::fill(
                            context.dtau_dv_block(), context.dtau_dv_block() + entries, P { });
                        articulus::detail::algorithm_core::rnea_derivatives<false, false>(
                            context, workspace.root_acceleration(packed_robot));
                        context.scatter_packed_matrix(context.dtau_dv_block(), dtau_dv, 2);
                        context.scatter_packed_matrix(context.dtau_dq_block(), dtau_dq, 2);
                    }
                });
        }

        template <bool AtRest, class T, int Width>
        void rnea_derivatives_mimic(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* external_forces, T* dtau_dq, T* dtau_dv,
            const ContactForces<T>* contacts, T* mass_matrix)
        {
            auto& tree = workspace.tree_state();
            mimic_expand_positions(model, workspace, q, tree.q.data());
            mimic_expand_rates(model, workspace, v, tree.v.data());
            mimic_expand_rates(model, workspace, a, tree.a.data());
            rnea_derivatives_impl<false, AtRest>(workspace.tree_model(), workspace.tree_workspace(),
                tree.q.data(), tree.v.data(), tree.a.data(), external_forces, tree.dense_a.data(),
                tree.dense_b.data(), contacts,
                (!AtRest && mass_matrix != nullptr) ? tree.dense_c.data() : nullptr);
            mimic_project_matrix(model, workspace, tree.dense_a.data(), dtau_dq);
            if constexpr (!AtRest) {
                mimic_project_matrix(model, workspace, tree.dense_b.data(), dtau_dv);
                mimic_add_passive_slope(model, workspace, v, dtau_dv);
                if (mass_matrix != nullptr) {
                    mimic_project_matrix(model, workspace, tree.dense_c.data(), mass_matrix);
                    mimic_add_armature(model, workspace, mass_matrix);
                }
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute dense @f$\partial\tau/\partial q@f$ and @f$\partial\tau/\partial v@f$ for
     * every environment.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace (derivative scratch allocated on first use).
     * @param q Configurations, `q[env * nq + coordinate]`.
     * @param v Velocities, same layout as `a`.
     * @param a Accelerations, same layout.
     * @param external_forces Optional body-local wrenches (constant in each body frame), laid
     * out as `F[(env * num_bodies + body) * 6 + component]`, or `nullptr`.
     * @param dtau_dq Output, `dtau_dq[(env * nv + row) * nv + column]`, dense.
     * @param dtau_dv Output, same layout, dense.
     * @param mass_matrix Optional output: the joint-space inertia @f$M(q)@f$ (armature included)
     * of every environment, same layout, from the same pass; `nullptr` to skip it.
     *
     * Matrices use `out[(environment * nv + row) * nv + column]`.
     * The first call allocates derivative-only workspace storage.
     *
     * @math
     * With composite world-frame matrices @f$I^c_j,C^c_j@f$ and per-coordinate vectors
     * @f$c_{0,k},\delta v_k,e_k@f$: for @f$k@f$ at or above @f$j@f$,
     * @f$\partial\tau_j/\partial q_k=(I^c_js_j)^{\mathsf T} c_{0,k}+((C^c_j)^{\mathsf T}s_j)^{\mathsf T}\delta v_k@f$
     * and
     * @f$\partial\tau_j/\partial v_k=((C^c_j)^{\mathsf T}s_j)^{\mathsf T} s_k-(I^c_js_j)^{\mathsf T} e_k@f$; entries
     * between coordinates not on a common root path are zero. The derivative is taken on the
     * manifold (right trivialization).
     * @hint Outputs are zero-filled for the structural zeros (they are documented dense).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* external_forces, T* dtau_dq, T* dtau_dv,
        T* mass_matrix = nullptr)
    {
        detail::rnea_derivatives_impl<true>(model, workspace, q, v, a, external_forces, dtau_dq,
            dtau_dv, static_cast<const ContactForces<T>*>(nullptr), mass_matrix);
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
        rnea_derivatives(
            model, workspace, q, v, a, static_cast<const T*>(nullptr), dtau_dq, dtau_dv);
    }

    // Batch and BatchView overloads: q, v, a, and the external wrenches come from the batch's
    // own packed storage (a Batch's own copy, or a BatchView's caller-owned state; no copy).
    template <class T, class BatchType>
    void rnea_derivatives(
        const Model<T>& model, BatchType& batch, T* dtau_dq, T* dtau_dv, T* mass_matrix = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, batch.workspace());
        const std::size_t nv2
            = static_cast<std::size_t>(batch.batch_size()) * model.nv() * model.nv();
        articulus::detail::require_buffer(dtau_dq, nv2, "dtau_dq output");
        articulus::detail::require_buffer(dtau_dv, nv2, "dtau_dv output");
#endif
        detail::rnea_derivatives_impl<false>(model, batch.workspace(), batch.q_data(),
            batch.v_data(), batch.a_data(), batch.external_forces_data(), dtau_dq, dtau_dv,
            static_cast<const ContactForces<T>*>(nullptr), mass_matrix);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[robot * force_dimension + entry]`. They add to any
     * `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* external_forces, const ContactForces<T>& contacts,
        T* dtau_dq, T* dtau_dv, T* mass_matrix = nullptr)
    {
        detail::rnea_derivatives_impl<true>(
            model, workspace, q, v, a, external_forces, dtau_dq, dtau_dv, &contacts, mass_matrix);
    }

} // namespace articulus::simd
