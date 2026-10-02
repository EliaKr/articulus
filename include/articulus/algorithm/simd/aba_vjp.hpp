#pragma once

// clang-format off
/**
 * @file aba_vjp.hpp
 * @brief Packed CPU SIMD reverse-mode (vector-Jacobian product) companion to ABA.
 *
 * @details
 * The scalar `articulus::aba_vjp` evaluated on `Width` independent robots per pack: given a
 * cotangent `a_bar` on `aba`'s own output `qddot`, computes `tau_bar = M(q)^-1 . a_bar` via a
 * matrix-free solve reusing `aba()`'s own cached articulated-inertia factorization, then
 * `q_bar`/`v_bar` as `rnea_vjp`'s own `q_bar`/`v_bar` seeded with that `tau_bar`, negated. Only
 * the value type differs from the scalar backend; the recursion is the exact same shared code,
 * including its mimic support (the constraint-embedding cluster ABA's own RHS-only
 * matrix-free solve).
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; a failed lane's whole `qddot`, `tau_bar`, `q_bar`,
 * and `v_bar` become NaN, other lanes are unaffected, and nothing throws.
 *
 * @see articulus::aba_vjp
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_vjp.hpp>
#include <articulus/algorithm/detail/core/aba_vjp_mimic.hpp>
#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

#include <algorithm>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void aba_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            const T* tau, const T* a_bar, const T* external_forces, T* qddot, T* tau_bar, T* q_bar,
            T* v_bar, const SpatialMotion<Pack<T, Width>>& root_acceleration)
        {
            auto& jvp_storage = workspace.jvp_storage();
            auto& vjp_storage = workspace.vjp_storage();
            const int bodies = model.num_bodies();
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
                        context.acceleration_bar_input = a_bar;
                        context.jvp_storage = &jvp_storage;
                        context.tau_output = tau_bar;
                        context.dtau_output = tau_bar;
                        context.ddq_output = tau_bar;
                        context.vjp_storage = &vjp_storage;
                        for (int body = 0; body < bodies; ++body) {
                            context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                            context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                            context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                        }
                        context.tau_bar_input = tau_bar;
                        context.q_bar_output = q_bar;
                        context.v_bar_output = v_bar;
                        context.a_bar_output
                            = vjp_storage.discard
                                  .data(); // discarded; see aba_vjp_reverse_clustered.
                        articulus::detail::algorithm_core::aba_vjp_reverse_clustered(context);
                        context.poison(tau_bar);
                        context.poison(q_bar);
                        context.poison(v_bar);
                    });
            } else {
                workspace.parallel_for(
                    workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                        DynamicsContext<T, Width> context { model, workspace, v, nullptr,
                            packed_robot, external_forces, nullptr, tau, qddot };
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::aba(context, root_acceleration);

                        context.a_input = qddot;
                        context.acceleration_bar_input = a_bar;
                        context.jvp_storage = &jvp_storage;
                        context.slot = worker;
                        context.tau_output = tau_bar;
                        context.dtau_output = tau_bar;
                        context.ddq_output = tau_bar;
                        context.vjp_storage = &vjp_storage;
                        for (int body = 0; body < bodies; ++body) {
                            context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                            context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                            context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                        }
                        context.tau_bar_input = tau_bar;
                        context.q_bar_output = q_bar;
                        context.v_bar_output = v_bar;
                        context.a_bar_output
                            = vjp_storage.discard.data(); // discarded; see aba_vjp_reverse.
                        articulus::detail::algorithm_core::aba_vjp_reverse(context);
                        context.poison(tau_bar);
                        context.poison(q_bar);
                        context.poison(v_bar);
                    });
            }
        }

    } // namespace detail

    template <bool Validate, class T, int Width>
    void aba_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, const T* external_forces, T* qddot, T* tau_bar, T* q_bar,
        T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            const auto n = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, n * model.nq(), "q input");
            articulus::detail::require_buffer(v, n * model.nv(), "v input");
            articulus::detail::require_buffer(tau, n * model.nv(), "tau input");
            articulus::detail::require_buffer(a_bar, n * model.nv(), "a_bar input");
            articulus::detail::require_buffer(qddot, n * model.nv(), "qddot output");
            articulus::detail::require_buffer(tau_bar, n * model.nv(), "tau_bar output");
            articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
            articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
        }
#else
        (void)Validate;
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);

        const std::size_t n = static_cast<std::size_t>(workspace.batch_size()) * model.nv();
        std::fill(q_bar, q_bar + n, T(0));
        std::fill(v_bar, v_bar + n, T(0));

        using P = Pack<T, Width>;
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        const SpatialMotion<P> root_acceleration { { }, { -gravity_x, -gravity_y, -gravity_z } };
        if (model.num_mimic_joints() > 0) {
            detail::aba_vjp_pass<true>(model, workspace, v, tau, a_bar, external_forces, qddot,
                tau_bar, q_bar, v_bar, root_acceleration);
        } else {
            detail::aba_vjp_pass<false>(model, workspace, v, tau, a_bar, external_forces, qddot,
                tau_bar, q_bar, v_bar, root_acceleration);
        }
    }

    // clang-format off
    /**
     * @brief Compute @f$\ddot q@f$ and the cotangents @f$(\bar\tau,\bar q,\bar v)@f$ of a given
     * @f$\bar a@f$ for every robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `tau`/`qddot`.
     * @param tau Applied generalized forces, same layout.
     * @param a_bar Cotangent on `qddot`, same layout.
     * @param external_forces Optional body-local wrenches, same layout as `aba`'s; `nullptr`
     *        for none.
     * @param qddot Output generalized acceleration (same as `aba`).
     * @param tau_bar Output cotangent on `tau`, same layout.
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), same layout.
     * @param v_bar Output cotangent on `v`, same layout.
     *
     * @see articulus::aba_vjp, aba, aba_jvp, rnea_vjp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, const T* external_forces, T* qddot, T* tau_bar, T* q_bar,
        T* v_bar)
    {
        aba_vjp_impl<true>(
            model, workspace, q, v, tau, a_bar, external_forces, qddot, tau_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, T* qddot, T* tau_bar, T* q_bar, T* v_bar)
    {
        aba_vjp(model, workspace, q, v, tau, a_bar, static_cast<const T*>(nullptr), qddot, tau_bar,
            q_bar, v_bar);
    }

} // namespace articulus::simd
