#pragma once

// clang-format off
/**
 * @file aba_derivatives.hpp
 * @brief Packed CPU SIMD analytical ABA derivatives.
 *
 * @details
 * The fused algorithm of `articulus::aba_derivatives` per lane: ABA (keeping @f$I^A,U,D@f$ and
 * the consistent acceleration @f$a^{*}@f$), the RNEA-derivative sweeps at @f$a^{*}@f$, the inverse
 * mass matrix from the kept products, and the sparse chain rule
 * @f$\partial a/\partial x=-M^{-1}\,\partial\tau/\partial x@f$ (@f$x=q,v@f$), whose inner kernel
 * keeps a block of output rows for both matrices in packed registers.
 *
 * @failure As for `aba`: with `ARTICULUS_ENABLE_RUNTIME_VALIDATION` a robot with a non-positive
 * joint-space inertia gets NaN in the acceleration and all three matrices; nothing throws and
 * healthy lanes are unaffected.
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>

#include <type_traits>
#include <vector>

namespace articulus::simd
{

    namespace detail
    {

        // ddq_dq = -Minv * dtau_dq and ddq_dv = -Minv * dtau_dv for one packed
        // robot, exploiting the same structure as the scalar backend: column c
        // of dtau is nonzero only on the ancestor and subtree rows of its
        // body, and Minv is symmetric so its column k is its row k. Columns
        // are independent, so each column's sparse nonzeros are gathered into a
        // small contiguous buffer once and the finished column is written back
        // in place into dtau_dq/dtau_dv, avoiding a second pair of dense
        // staging matrices per worker.
        //
        // This is intentionally not shared with the scalar (algorithm/aba_derivatives.hpp) or
        // CUDA (src/cuda/derivatives.cu) versions of the same accumulation: each backend spends
        // its available vector width on a different axis. Here, Pack<T, Width> has already
        // spent the width covering Width robots, so the `Rows` blocking below is register
        // budgeting for scalar accumulators of packed values, not SIMD width - unlike the
        // scalar backend, which has a free axis across one robot's nv row dimension and uses it
        // with raw AVX2/FMA intrinsics instead.
        template <class T, int Width>
        void negated_sparse_products_in_place(DynamicsPassContext<T, Width>& context)
        {
            using P = Pack<T, Width>;
            const auto& model = context.model;
            const int nv = model.nv();
            const P* minv = context.minv_block();
            P* dtau_q = context.dtau_dq_block();
            P* dtau_v = context.dtau_dv_block();
            const int* ancestor_offset = model.ancestor_column_offset().data();
            const int* ancestor_columns = model.ancestor_columns().data();

            constexpr int kStackLimit = 128;
            int stack_k[kStackLimit];
            P stack_q[kStackLimit];
            P stack_v[kStackLimit];
            std::vector<int> heap_k;
            std::vector<P> heap_q;
            std::vector<P> heap_v;
            int* ks = stack_k;
            P* col_q = stack_q;
            P* col_v = stack_v;
            if (nv > kStackLimit) {
                heap_k.resize(static_cast<std::size_t>(nv));
                heap_q.resize(static_cast<std::size_t>(nv));
                heap_v.resize(static_cast<std::size_t>(nv));
                ks = heap_k.data();
                col_q = heap_q.data();
                col_v = heap_v.data();
            }

            for (int body = 0; body < model.num_bodies(); ++body) {
                const int dimension = context.joint_dimension(body);
                const int ancestor_begin = ancestor_offset[body];
                const int ancestor_end = ancestor_offset[body + 1];
                const int subtree_begin = context.crba_subtree_column_begin(body) + dimension;
                const int subtree_end = context.crba_subtree_column_end(body);
                int nnz = 0;
                for (int index = ancestor_begin; index < ancestor_end; ++index) {
                    ks[nnz++] = ancestor_columns[index];
                }
                for (int index = subtree_begin; index < subtree_end; ++index) {
                    ks[nnz++] = context.crba_subtree_column(index);
                }
                for (int c = 0; c < dimension; ++c) {
                    const int column = model.v_index()[body] + c;
                    for (int m = 0; m < nnz; ++m) {
                        const int offset = ks[m] * nv + column;
                        col_q[m] = dtau_q[offset];
                        col_v[m] = dtau_v[offset];
                    }
                    // `Rows` result rows at a time, so the 2 * Rows
                    // accumulators stay in vector registers across the whole
                    // k loop instead of round-tripping through memory.
                    const auto block = [&](auto rows_tag, int start) {
                        constexpr int Rows = decltype(rows_tag)::value;
                        P acc_q[Rows] { };
                        P acc_v[Rows] { };
                        for (int m = 0; m < nnz; ++m) {
                            const P value_q = col_q[m];
                            const P value_v = col_v[m];
                            const P* row = minv + ks[m] * nv + start;
                            for (int i = 0; i < Rows; ++i) {
                                acc_q[i] += value_q * row[i];
                                acc_v[i] += value_v * row[i];
                            }
                        }
                        for (int i = 0; i < Rows; ++i) {
                            dtau_q[(start + i) * nv + column] = -acc_q[i];
                            dtau_v[(start + i) * nv + column] = -acc_v[i];
                        }
                    };
                    int start = 0;
                    for (; start + 6 <= nv; start += 6) {
                        block(std::integral_constant<int, 6> { }, start);
                    }
                    switch (nv - start) {
                    case 5:
                        block(std::integral_constant<int, 5> { }, start);
                        break;
                    case 4:
                        block(std::integral_constant<int, 4> { }, start);
                        break;
                    case 3:
                        block(std::integral_constant<int, 3> { }, start);
                        break;
                    case 2:
                        block(std::integral_constant<int, 2> { }, start);
                        break;
                    case 1:
                        block(std::integral_constant<int, 1> { }, start);
                        break;
                    default:
                        break;
                    }
                }
            }
        }

        // Mimic models: cluster ABA and Minv, tree RNEA derivatives projected onto the independent
        // coordinates, and da/dx = -Minv dtau/dx.
        template <class T, int Width>
        void aba_derivatives_mimic(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* tau, const T* external_forces, T* ddq_dq, T* ddq_dv,
            T* ddq_dtau, T* a, const ContactForces<T>* contacts = nullptr)
        {
            auto& tree = workspace.tree_state();
            const int batch = workspace.batch_size();
            const std::size_t n = static_cast<std::size_t>(model.nv());
            aba_impl<false>(model, workspace, q, v, tau, external_forces, a, contacts);
            inverse_mass_matrix_impl<false>(model, workspace, q, ddq_dtau);
            mimic_expand_positions(model, workspace, q, tree.q.data());
            mimic_expand_rates(model, workspace, v, tree.v.data());
            mimic_expand_rates(model, workspace, a, tree.a.data());
            rnea_derivatives_impl<false>(workspace.tree_model(), workspace.tree_workspace(),
                tree.q.data(), tree.v.data(), tree.a.data(), external_forces, tree.dense_a.data(),
                tree.dense_b.data(), contacts);
            mimic_project_matrix(model, workspace, tree.dense_a.data(), tree.reduced_a.data());
            mimic_project_matrix(model, workspace, tree.dense_b.data(), tree.reduced_b.data());
            mimic_add_passive_slope(model, workspace, v, tree.reduced_b.data());
            // Row r of da/dx is -sum_k Minv[r][k] D[k][.]; keeping r outer keeps each output row
            // contiguous and hot across all k while reading Minv[r][k] and D[k][.] unit-stride.
            workspace.parallel_for(batch, [&](int env_index) {
                const std::size_t e = static_cast<std::size_t>(env_index);
                const T* minv = ddq_dtau + e * n * n;
                const T* d_q = tree.reduced_a.data() + e * n * n;
                const T* d_v = tree.reduced_b.data() + e * n * n;
                T* out_q = ddq_dq + e * n * n;
                T* out_v = ddq_dv + e * n * n;
                std::fill_n(out_q, n * n, T(0));
                std::fill_n(out_v, n * n, T(0));
                for (std::size_t r = 0; r < n; ++r) {
                    T* row_q = out_q + r * n;
                    T* row_v = out_v + r * n;
                    const T* minv_row = minv + r * n;
                    for (std::size_t k = 0; k < n; ++k) {
                        const T weight = minv_row[k];
                        const T* dk_q = d_q + k * n;
                        const T* dk_v = d_v + k * n;
                        for (std::size_t column = 0; column < n; ++column) {
                            row_q[column] -= dk_q[column] * weight;
                            row_v[column] -= dk_v[column] * weight;
                        }
                    }
                }
            });
        }

        template <bool Validate, class T, int Width>
        void aba_derivatives_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* external_forces, T* ddq_dq, T* ddq_dv, T* ddq_dtau,
            T* a, const ContactForces<T>* contacts = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                validate_workspace(model, workspace);
                const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, batch * model.nq(), "q input");
                articulus::detail::require_buffer(v, batch * model.nv(), "v input");
                articulus::detail::require_buffer(tau, batch * model.nv(), "tau input");
                const std::size_t nv2 = batch * model.nv() * model.nv();
                articulus::detail::require_buffer(ddq_dq, nv2, "ddq_dq output");
                articulus::detail::require_buffer(ddq_dv, nv2, "ddq_dv output");
                articulus::detail::require_buffer(ddq_dtau, nv2, "ddq_dtau output");
            }
#else
            (void)Validate;
#endif
            validate_contacts(model, workspace, contacts);
            if (workspace.has_mimic()) {
                if (a == nullptr) {
                    a = workspace.derivative_storage().acceleration.data();
                }
                aba_derivatives_mimic(model, workspace, q, v, tau, external_forces, ddq_dq, ddq_dv,
                    ddq_dtau, a, contacts);
                return;
            }
            workspace.invalidate_body_state();
            auto& storage = workspace.derivative_storage();
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            if (a == nullptr) {
                a = storage.acceleration.data();
            }

            const int nv = model.nv();
            for_each_block_pack<false>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_tau = block.input(tau, nv);
                    T* pack_a = block.output(nv);
                    DynamicsPassContext<T, Width> context { model, workspace, pack_v, nullptr,
                        packed_robot, external_forces, nullptr, pack_tau, pack_a };
                    context.slot = worker;
                    context.storage = &storage;
                    block.attach(context);
                    attach_contacts(context, contacts, contact_arrays);
                    articulus::detail::algorithm_core::aba_derivatives(context,
                        workspace.root_acceleration(packed_robot), static_cast<T*>(nullptr));
                    negated_sparse_products_in_place(context);
                    context.poison_packed_matrix(context.minv_block());
                    context.poison_packed_matrix(context.dtau_dq_block());
                    context.poison_packed_matrix(context.dtau_dv_block());
                    context.scatter_packed_matrix(context.minv_block(), ddq_dtau, 3);
                    context.scatter_packed_matrix(context.dtau_dq_block(), ddq_dq, 3);
                    context.scatter_packed_matrix(context.dtau_dv_block(), ddq_dv, 3);
                    block.store(pack_a, a, nv);
                });
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Analytical @f$\partial a/\partial q@f$, @f$\partial a/\partial v@f$, and @f$\partial
     * a/\partial\tau=M^{-1}@f$ for every robot.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace (derivative scratch allocated on first use).
     * @param q Configurations, `q[env * nq + coordinate]`.
     * @param v Velocities, same layout as `a`.
     * @param tau Applied generalized forces, same layout.
     * @param external_forces Optional body-local wrenches laid out as
     * `F[(env * num_bodies + body) * 6 + component]`, or `nullptr`.
     * @param ddq_dq Output @f$\partial a/\partial q@f$, `[(env * nv + row) * nv + column]`.
     * @param ddq_dv Output @f$\partial a/\partial v@f$, same layout.
     * @param ddq_dtau Output @f$\partial a/\partial\tau=M^{-1}@f$, same layout.
     * @param a Optional output for the primal accelerations (as `aba` would return).
     *
     * @math @f$\partial a/\partial\tau=M^{-1}@f$, @f$\partial a/\partial
     * x=-M^{-1}\,\partial\tau/\partial x|_{a=a^{*}}@f$ for @f$x\in\{q,v\}@f$, with @f$a^{*}@f$ the
     * ABA-consistent acceleration computed by this call.
     * @impl Column @f$c@f$ of @f$\partial\tau/\partial x@f$ is nonzero only on the ancestor and
     * subtree rows of its body and @f$M^{-1}@f$ is symmetric, so each output column is a sum of a
     * few scaled contiguous rows.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* tau, const T* external_forces, T* ddq_dq, T* ddq_dv, T* ddq_dtau,
        T* a = nullptr)
    {
        detail::aba_derivatives_impl<true>(
            model, workspace, q, v, tau, external_forces, ddq_dq, ddq_dv, ddq_dtau, a);
    }

    // clang-format off
    /**
     * @overload
     * @brief `aba_derivatives` on raw batch arrays with an explicit `Workspace` (boundary-validated
     * when validation is enabled).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* tau, T* ddq_dq, T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
        aba_derivatives(model, workspace, q, v, tau, static_cast<const T*>(nullptr), ddq_dq, ddq_dv,
            ddq_dtau, a);
    }

    // The Batch overloads write the primal accelerations to the batch's own
    // acceleration storage.
    // clang-format off
    /**
     * @overload
     * @brief `aba_derivatives` on a `Batch`: reads `q`, `v`, `tau`, and the external wrenches;
     * writes the primal accelerations to the batch storage from the batch's own packed storage.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_derivatives(
        const Model<T>& model, Batch<T, Width>& batch, T* ddq_dq, T* ddq_dv, T* ddq_dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, batch.workspace());
        const std::size_t nv2
            = static_cast<std::size_t>(batch.batch_size()) * model.nv() * model.nv();
        articulus::detail::require_buffer(ddq_dq, nv2, "ddq_dq output");
        articulus::detail::require_buffer(ddq_dv, nv2, "ddq_dv output");
        articulus::detail::require_buffer(ddq_dtau, nv2, "ddq_dtau output");
#endif
        detail::aba_derivatives_impl<false>(model, batch.workspace(), batch.q_data(),
            batch.v_data(), batch.tau_data(), batch.external_forces_data(), ddq_dq, ddq_dv,
            ddq_dtau, batch.a_data());
        batch.mark_generalized_accelerations();
    }

    // clang-format off
    /**
     * @overload
     * @brief `aba_derivatives` on a `BatchView` over caller-owned state (no copy; `q`, `v`,
     * `tau`,).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_derivatives(
        const Model<T>& model, BatchView<T, Width>& batch, T* ddq_dq, T* ddq_dv, T* ddq_dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, batch.workspace());
        const std::size_t nv2
            = static_cast<std::size_t>(batch.batch_size()) * model.nv() * model.nv();
        articulus::detail::require_buffer(ddq_dq, nv2, "ddq_dq output");
        articulus::detail::require_buffer(ddq_dv, nv2, "ddq_dv output");
        articulus::detail::require_buffer(ddq_dtau, nv2, "ddq_dtau output");
#endif
        detail::aba_derivatives_impl<false>(model, batch.workspace(), batch.q_data(),
            batch.v_data(), batch.tau_data(), batch.external_forces_data(), ddq_dq, ddq_dv,
            ddq_dtau, batch.a_data());
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[robot * force_dimension + entry]`. They add to any
     * `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_derivatives(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* tau, const T* external_forces, const ContactForces<T>& contacts,
        T* ddq_dq, T* ddq_dv, T* ddq_dtau, T* a = nullptr)
    {
        detail::aba_derivatives_impl<true>(
            model, workspace, q, v, tau, external_forces, ddq_dq, ddq_dv, ddq_dtau, a, &contacts);
    }

} // namespace articulus::simd
