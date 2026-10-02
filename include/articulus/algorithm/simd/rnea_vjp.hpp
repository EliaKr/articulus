#pragma once

// clang-format off
/**
 * @file rnea_vjp.hpp
 * @brief Packed CPU SIMD reverse-mode (vector-Jacobian product) companion to RNEA.
 *
 * @details
 * The scalar `articulus::rnea_vjp` evaluated on `Width` independent robots per pack: given a
 * cotangent `tau_bar` on `rnea`'s own output, computes `(q_bar, v_bar, a_bar)` in one extra
 * tree pass over `rnea` itself, never assembling `dtau_dq`/`dtau_dv`/`M`. Only the value type
 * differs from the scalar backend; the recursion
 * (`articulus::detail::algorithm_core::rnea_vjp`) is the exact same shared code, including its
 * mimic support.
 *
 * @see articulus::rnea_vjp
 */
// clang-format on

#include <articulus/algorithm/detail/core/rnea_vjp.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

#include <algorithm>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void rnea_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            const T* a, const T* tau_bar, const T* external_forces, T* tau, T* q_bar, T* v_bar,
            T* a_bar, const SpatialMotion<Pack<T, Width>>& root_acceleration)
        {
            auto& vjp_storage = workspace.vjp_storage();
            const int bodies = model.num_bodies();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    DynamicsContext<T, Width, HasMimic> context { model, workspace, v, a,
                        packed_robot, external_forces, tau };
                    context.slot = worker;
                    context.vjp_storage = &vjp_storage;
                    for (int body = 0; body < bodies; ++body) {
                        context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                    }
                    context.tau_bar_input = tau_bar;
                    context.q_bar_output = q_bar;
                    context.v_bar_output = v_bar;
                    context.a_bar_output = a_bar;
                    articulus::detail::algorithm_core::rnea_vjp(context, root_acceleration);
                });
        }

    } // namespace detail

    template <bool Validate, class T, int Width>
    void rnea_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* tau_bar, const T* external_forces, T* tau, T* q_bar,
        T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            const auto n = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, n * model.nq(), "q input");
            articulus::detail::require_buffer(v, n * model.nv(), "v input");
            articulus::detail::require_buffer(a, n * model.nv(), "a input");
            articulus::detail::require_buffer(tau_bar, n * model.nv(), "tau_bar input");
            articulus::detail::require_buffer(tau, n * model.nv(), "tau output");
            articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
            articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
            articulus::detail::require_buffer(a_bar, n * model.nv(), "a_bar output");
        }
#else
        (void)Validate;
#endif
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);

        const std::size_t n = static_cast<std::size_t>(workspace.batch_size()) * model.nv();
        std::fill(q_bar, q_bar + n, T(0));
        std::fill(v_bar, v_bar + n, T(0));
        std::fill(a_bar, a_bar + n, T(0));

        using P = Pack<T, Width>;
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        const SpatialMotion<P> root_acceleration { { }, { -gravity_x, -gravity_y, -gravity_z } };
        if (model.num_mimic_joints() > 0) {
            detail::rnea_vjp_pass<true>(model, workspace, v, a, tau_bar, external_forces, tau,
                q_bar, v_bar, a_bar, root_acceleration);
        } else {
            detail::rnea_vjp_pass<false>(model, workspace, v, a, tau_bar, external_forces, tau,
                q_bar, v_bar, a_bar, root_acceleration);
        }
    }

    // clang-format off
    /**
     * @brief Compute @f$\tau@f$ and the cotangents @f$(\bar q,\bar v,\bar a)@f$ of a given
     * @f$\bar\tau@f$ for every robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `a`/`tau`.
     * @param a Accelerations, same layout.
     * @param tau_bar Cotangent on `tau`, same layout.
     * @param external_forces Optional body-local wrenches, same layout as `rnea`'s; `nullptr`
     *        for none.
     * @param tau Output generalized forces (same as `rnea`).
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), same layout.
     * @param v_bar Output cotangent on `v`, same layout.
     * @param a_bar Output cotangent on `a`, same layout.
     *
     * @see articulus::rnea_vjp, rnea, rnea_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, const T* external_forces, T* tau, T* q_bar, T* v_bar,
        T* a_bar)
    {
        rnea_vjp_impl<true>(
            model, workspace, q, v, a, tau_bar, external_forces, tau, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
        rnea_vjp(model, workspace, q, v, a, tau_bar, static_cast<const T*>(nullptr), tau, q_bar,
            v_bar, a_bar);
    }

} // namespace articulus::simd
