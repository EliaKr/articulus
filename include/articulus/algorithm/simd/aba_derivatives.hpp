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
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

#include <type_traits>

namespace articulus::simd
{

    namespace detail
    {

        // ddq_dq = -Minv * dtau_dq and ddq_dv = -Minv * dtau_dv for one packed
        // robot, exploiting the same structure as the scalar backend: column c
        // of dtau is nonzero only on the ancestor and subtree rows of its
        // body, and Minv is symmetric so its column k is its row k.
        template <class T, int Width>
        void negated_sparse_products(DynamicsContext<T, Width>& context, T* ddq_dq, T* ddq_dv)
        {
            using P = Pack<T, Width>;
            const auto& model = context.model;
            const int nv = model.nv();
            const P* minv
                = &context.storage->minv[0] + static_cast<std::size_t>(context.slot) * nv * nv;
            const P* dtau_q = context.dtau_dq_block();
            const P* dtau_v = context.dtau_dv_block();
            const int* ancestor_offset = model.ancestor_column_offset().data();
            const int* ancestor_columns = model.ancestor_columns().data();

            for (int body = 0; body < model.num_bodies(); ++body) {
                const int dimension = context.joint_dimension(body);
                const int ancestor_begin = ancestor_offset[body];
                const int ancestor_end = ancestor_offset[body + 1];
                const int subtree_begin = context.crba_subtree_column_begin(body) + dimension;
                const int subtree_end = context.crba_subtree_column_end(body);
                for (int c = 0; c < dimension; ++c) {
                    const int column = model.v_index()[body] + c;
                    // `Rows` result rows at a time, so the 2 * Rows
                    // accumulators stay in vector registers across the whole
                    // k loop instead of round-tripping through memory.
                    const auto block = [&](auto rows_tag, int start) {
                        constexpr int Rows = decltype(rows_tag)::value;
                        P acc_q[Rows] { };
                        P acc_v[Rows] { };
                        const auto accumulate = [&](int k) {
                            const P value_q = dtau_q[k * nv + column];
                            const P value_v = dtau_v[k * nv + column];
                            const P* row = minv + k * nv + start;
                            for (int i = 0; i < Rows; ++i) {
                                acc_q[i] += value_q * row[i];
                                acc_v[i] += value_v * row[i];
                            }
                        };
                        for (int index = ancestor_begin; index < ancestor_end; ++index) {
                            accumulate(ancestor_columns[index]);
                        }
                        for (int index = subtree_begin; index < subtree_end; ++index) {
                            accumulate(context.crba_subtree_column(index));
                        }
                        for (int i = 0; i < Rows; ++i) {
                            context.store_mass_matrix_entry(ddq_dq, start + i, column, -acc_q[i]);
                            context.store_mass_matrix_entry(ddq_dv, start + i, column, -acc_v[i]);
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

    } // namespace detail

    template <bool Validate, class T, int Width>
    void aba_derivatives_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* tau, const SpatialForce<T>* external_forces, T* ddq_dq, T* ddq_dv,
        T* ddq_dtau, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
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
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);
        auto& storage = workspace.derivative_storage();
        if (a == nullptr) {
            a = storage.acceleration.data();
        }

        using P = Pack<T, Width>;
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            detail::DynamicsContext<T, Width> context { model, workspace, v, nullptr, packed_robot,
                external_forces, nullptr, tau, a };
            context.storage = &storage;
            context.slot = worker;
            articulus::detail::algorithm_core::aba_derivatives(context,
                SpatialMotion<P> { { }, { -gravity_x, -gravity_y, -gravity_z } }, ddq_dtau);
            detail::negated_sparse_products(context, ddq_dq, ddq_dv);
            context.poison_matrix(ddq_dtau);
            context.poison_matrix(ddq_dq);
            context.poison_matrix(ddq_dv);
        });
    }

    // clang-format off
    /**
     * @brief Analytical @f$\partial a/\partial q@f$, @f$\partial a/\partial v@f$, and @f$\partial
     * a/\partial\tau=M^{-1}@f$ for every robot.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace (derivative scratch allocated on first use).
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `a`.
     * @param tau Applied generalized forces, same layout.
     * @param external_forces Optional body-local wrenches, or `nullptr`.
     * @param ddq_dq Output @f$\partial a/\partial q@f$, `[(row * nv + column) * batch_size + env]`.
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
        const T* v, const T* tau, const SpatialForce<T>* external_forces, T* ddq_dq, T* ddq_dv,
        T* ddq_dtau, T* a = nullptr)
    {
        aba_derivatives_impl<true>(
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
        aba_derivatives(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr),
            ddq_dq, ddq_dv, ddq_dtau, a);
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
        aba_derivatives_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.tau_data(), batch.external_forces_data(), ddq_dq, ddq_dv, ddq_dtau,
            batch.a_data());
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
        aba_derivatives_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(),
            batch.tau_data(), batch.external_forces_data(), ddq_dq, ddq_dv, ddq_dtau,
            batch.a_data());
    }

} // namespace articulus::simd
