#pragma once

// clang-format off
/**
 * @file rnea_jvp.hpp
 * @brief Packed CPU SIMD forward-mode (Jacobian-vector product) companion to RNEA.
 *
 * @details
 * The scalar `articulus::rnea_jvp` evaluated on `Width` independent robots per pack: given a
 * tangent direction `(dq, dv, da)`, computes `dtau` in one extra tree pass over `rnea` itself,
 * never assembling `dtau_dq`/`dtau_dv`. Only the value type differs from the scalar backend;
 * the recursion (`articulus::detail::algorithm_core::rnea_jvp`) is the exact same shared code.
 *
 * @see articulus::rnea_jvp
 */
// clang-format on

#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void rnea_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
            const T* external_force_tangents, T* tau, T* dtau,
            const SpatialMotion<Pack<T, Width>>& root_acceleration)
        {
            auto& jvp_storage = workspace.jvp_storage();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    DynamicsContext<T, Width, HasMimic> context { model, workspace, v, a,
                        packed_robot, external_forces, tau };
                    context.dq_input = dq;
                    context.dv_input = dv;
                    context.da_input = da;
                    context.external_force_tangents = external_force_tangents;
                    context.dtau_output = dtau;
                    context.jvp_storage = &jvp_storage;
                    context.slot = worker;
                    articulus::detail::algorithm_core::rnea_jvp(context, root_acceleration);
                });
        }

    } // namespace detail

    template <bool Validate, class T, int Width>
    void rnea_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
        const T* external_force_tangents, T* tau, T* dtau)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            const auto n = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, n * model.nq(), "q input");
            articulus::detail::require_buffer(v, n * model.nv(), "v input");
            articulus::detail::require_buffer(a, n * model.nv(), "a input");
            articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
            articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
            articulus::detail::require_buffer(da, n * model.nv(), "da input");
            articulus::detail::require_buffer(tau, n * model.nv(), "tau output");
            articulus::detail::require_buffer(dtau, n * model.nv(), "dtau output");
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
        const SpatialMotion<P> root_acceleration { { }, { -gravity_x, -gravity_y, -gravity_z } };
        if (model.num_mimic_joints() > 0) {
            detail::rnea_jvp_pass<true>(model, workspace, v, a, dq, dv, da, external_forces,
                external_force_tangents, tau, dtau, root_acceleration);
        } else {
            detail::rnea_jvp_pass<false>(model, workspace, v, a, dq, dv, da, external_forces,
                external_force_tangents, tau, dtau, root_acceleration);
        }
    }

    // clang-format off
    /**
     * @brief Compute @f$\tau@f$ and its directional derivative @f$\delta\tau@f$ for every robot
     * in the batch.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `a`/`tau`.
     * @param a Accelerations, same layout.
     * @param dq Tangent direction for `q` (same tangent layout as `v`).
     * @param dv Tangent direction for `v`.
     * @param da Tangent direction for `a`.
     * @param external_forces Optional body-local wrenches, same layout as `rnea`'s; `nullptr`
     *        for none.
     * @param external_force_tangents Optional tangent direction for `external_forces`, same
     *        layout; `nullptr` for none (a fixed, not perturbed, external wrench).
     * @param tau Output generalized forces (same as `rnea`).
     * @param dtau Output directional derivative, same layout.
     *
     * @see articulus::rnea_jvp, rnea
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
        const T* external_force_tangents, T* tau, T* dtau)
    {
        rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, T* tau, T* dtau)
    {
        rnea_jvp(model, workspace, q, v, a, dq, dv, da, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), tau, dtau);
    }

} // namespace articulus::simd
