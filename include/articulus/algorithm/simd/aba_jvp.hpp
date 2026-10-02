#pragma once

// clang-format off
/**
 * @file aba_jvp.hpp
 * @brief Packed CPU SIMD forward-mode (Jacobian-vector product) companion to ABA.
 *
 * @details
 * The scalar `articulus::aba_jvp` evaluated on `Width` independent robots per pack: given a
 * tangent direction @f$(\delta q,\delta v,\delta\tau)@f$, computes @f$\delta\ddot q@f$ by
 * combining one `rnea_jvp`-style tangent pass at the ABA-consistent acceleration with a
 * matrix-free application of @f$M(q)^{-1}@f$ reusing `aba()`'s own cached articulated-inertia
 * factorization -- never assembling @f$\partial\ddot q/\partial q@f$, @f$\partial\ddot
 * q/\partial v@f$, or a dense @f$M^{-1}@f$. Only the value type differs from the scalar
 * backend; the recursion is the exact same shared code, including its mimic support (the
 * constraint-embedding cluster ABA's own RHS-only matrix-free solve).
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; a failed lane's whole `qddot` AND `dqddot`
 * become NaN, other lanes are unaffected, and nothing throws.
 *
 * @see articulus::aba_jvp
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void aba_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, const T* external_forces,
            const T* external_force_tangents, T* qddot, T* dqddot,
            const SpatialMotion<Pack<T, Width>>& root_acceleration)
        {
            auto& jvp_storage = workspace.jvp_storage();
            if constexpr (HasMimic) {
                auto& clusters = workspace.mimic_storage();
                workspace.parallel_for(
                    workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                        DynamicsContext<T, Width, true> context { model, workspace, v, nullptr,
                            packed_robot, external_forces, nullptr, tau, qddot };
                        context.mimic_storage = &clusters;
                        context.slot = worker;
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::aba_clustered(
                            context, root_acceleration);

                        context.a_input = qddot;
                        context.dq_input = dq;
                        context.dv_input = dv;
                        context.da_input = nullptr;
                        context.external_force_tangents = external_force_tangents;
                        context.jvp_storage = &jvp_storage;
                        // Scratch for aba_jvp_tangent_clustered()'s own RNEA force
                        // recompute (initialize_rnea_forces/propagate_rnea_forces):
                        // its tau_output is discarded, only force(body) is read back.
                        context.tau_output = dqddot;
                        context.dtau_output = dqddot;
                        context.ddq_output = dqddot;
                        context.tau_input = dtau;
                        articulus::detail::algorithm_core::aba_jvp_tangent_clustered(context);
                        context.poison(dqddot);
                    });
            } else {
                workspace.parallel_for(
                    workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                        DynamicsContext<T, Width> context { model, workspace, v, nullptr,
                            packed_robot, external_forces, nullptr, tau, qddot };
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::aba(context, root_acceleration);

                        context.a_input = qddot;
                        context.dq_input = dq;
                        context.dv_input = dv;
                        context.da_input = nullptr;
                        context.external_force_tangents = external_force_tangents;
                        context.jvp_storage = &jvp_storage;
                        context.slot = worker;
                        // Scratch for aba_jvp_tangent()'s own RNEA force recompute
                        // (initialize_rnea_forces/propagate_rnea_forces): its
                        // tau_output is discarded, only force(body) is read back.
                        context.tau_output = dqddot;
                        context.dtau_output = dqddot;
                        context.ddq_output = dqddot;
                        context.tau_input = dtau;
                        articulus::detail::algorithm_core::aba_jvp_tangent(context);
                        context.poison(dqddot);
                    });
            }
        }

        template <bool Validate, class T, int Width>
        void aba_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents, T* qddot, T* dqddot)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(v, n * model.nv(), "v input");
                articulus::detail::require_buffer(tau, n * model.nv(), "tau input");
                articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
                articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
                articulus::detail::require_buffer(dtau, n * model.nv(), "dtau input");
                articulus::detail::require_buffer(qddot, n * model.nv(), "qddot output");
                articulus::detail::require_buffer(dqddot, n * model.nv(), "dqddot output");
            }
#else
            (void)Validate;
#endif
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, workspace, q);

            using P = Pack<T, Width>;
            const P gravity_x(model.gravity().x);
            const P gravity_y(model.gravity().y);
            const P gravity_z(model.gravity().z);
            const SpatialMotion<P> root_acceleration { { },
                { -gravity_x, -gravity_y, -gravity_z } };
            if (model.num_mimic_joints() > 0) {
                aba_jvp_pass<true>(model, workspace, v, tau, dq, dv, dtau, external_forces,
                    external_force_tangents, qddot, dqddot, root_acceleration);
            } else {
                aba_jvp_pass<false>(model, workspace, v, tau, dq, dv, dtau, external_forces,
                    external_force_tangents, qddot, dqddot, root_acceleration);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\ddot q@f$ and its directional derivative @f$\delta\ddot q@f$ for every
     * robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `tau`/`qddot`.
     * @param tau Applied generalized forces, same layout.
     * @param dq Tangent direction for `q` (same tangent layout as `v`).
     * @param dv Tangent direction for `v`.
     * @param dtau Tangent direction for `tau`.
     * @param external_forces Optional body-local wrenches, same layout as `aba`'s; `nullptr`
     *        for none.
     * @param external_force_tangents Optional tangent direction for `external_forces`, same
     *        layout; `nullptr` for none.
     * @param qddot Output generalized acceleration (same as `aba`).
     * @param dqddot Output directional derivative, same layout.
     *
     * @see articulus::aba_jvp, aba, rnea_jvp, mass_matrix_inverse_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, const T* external_forces,
        const T* external_force_tangents, T* qddot, T* dqddot)
    {
        detail::aba_jvp_impl<true>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, qddot, dqddot);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T* qddot, T* dqddot)
    {
        aba_jvp(model, workspace, q, v, tau, dq, dv, dtau, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), qddot, dqddot);
    }

} // namespace articulus::simd
