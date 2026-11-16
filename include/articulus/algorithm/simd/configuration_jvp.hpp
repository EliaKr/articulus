#pragma once

// clang-format off
/**
 * @file configuration_jvp.hpp
 * @brief CPU SIMD batch forward-mode (Jacobian-vector product) companions to `integrate`,
 * `difference` and `interpolate`.
 *
 * @details
 * The scalar `articulus::integrate_jvp`, `difference_jvp` and `interpolate_jvp` on every robot
 * of the workspace's batch, through the same per-joint maps
 * (`articulus::detail::algorithm_core`), so the backends agree to rounding. Arrays are
 * coordinate-major, `q[coordinate * batch + robot]`, or robot-major in `simd::robot_major`;
 * tangents of a configuration are in the tangent layout of `v`. `dt`, `alpha` and `dalpha` are
 * shared by the batch, like the values'. Tangent inputs may be null (zero) and the value outputs
 * (`q_next`, `v`, `q`) null (only the tangent is computed then), and outputs may alias the matching inputs.
 *
 * @see articulus::integrate_jvp, articulus::difference_jvp, articulus::interpolate_jvp
 */
// clang-format on

#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <ArrayLayout Layout, class T, int Width>
        void integrate_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, const T* dq, const T* dv, T* q_next, T* dq_next)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(dt, "integration timestep");
            validate_model_workspace(model, workspace);
            if (q_next != nullptr) {
                require_robot_arrays(workspace, q, model.nq(), "q input");
            }
            require_robot_arrays(workspace, v, model.nv(), "v input");
            require_robot_arrays(workspace, dq_next, model.nv(), "dq output");
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            for_each_configuration_pack<Layout>(workspace, [&](auto& rows, int lanes) {
                const T* pack_q = rows.input(q, nq);
                const T* pack_v = rows.input(v, nv);
                const T* pack_dq = rows.input(dq, nv);
                const T* pack_dv = rows.input(dv, nv);
                T* pack_next = rows.output(q_next, nq);
                T* pack_tangent = rows.output(dq_next, nv);
                for (int lane = 0; lane < lanes; ++lane) {
                    articulus::detail::algorithm_core::integrate_jvp_strided(view,
                        rows.row(pack_q, lane, nq), rows.row(pack_v, lane, nv), dt,
                        rows.row(pack_dq, lane, nv), rows.row(pack_dv, lane, nv),
                        rows.row(pack_next, lane, nq), rows.row(pack_tangent, lane, nv),
                        rows.stride);
                }
                rows.store(pack_next, q_next, nq);
                rows.store(pack_tangent, dq_next, nv);
            });
            workspace.invalidate_body_state();
        }

        template <ArrayLayout Layout, class T, int Width>
        void difference_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q_from, const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_model_workspace(model, workspace);
            require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
            require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
            require_robot_arrays(workspace, dv, model.nv(), "dv output");
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            for_each_configuration_pack<Layout>(workspace, [&](auto& rows, int lanes) {
                const T* pack_from = rows.input(q_from, nq);
                const T* pack_to = rows.input(q_to, nq);
                const T* pack_dfrom = rows.input(dq_from, nv);
                const T* pack_dto = rows.input(dq_to, nv);
                T* pack_v = rows.output(v, nv);
                T* pack_tangent = rows.output(dv, nv);
                for (int lane = 0; lane < lanes; ++lane) {
                    articulus::detail::algorithm_core::difference_jvp_strided(view,
                        rows.row(pack_from, lane, nq), rows.row(pack_to, lane, nq),
                        rows.row(pack_dfrom, lane, nv), rows.row(pack_dto, lane, nv),
                        rows.row(pack_v, lane, nv), rows.row(pack_tangent, lane, nv), rows.stride);
                }
                rows.store(pack_v, v, nv);
                rows.store(pack_tangent, dv, nv);
            });
        }

        template <ArrayLayout Layout, class T, int Width>
        void interpolate_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q_from, const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha,
            T* q, T* dq)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(alpha, "interpolation parameter");
            articulus::detail::require_finite(dalpha, "interpolation parameter tangent");
            validate_model_workspace(model, workspace);
            require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
            require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
            require_robot_arrays(workspace, dq, model.nv(), "dq output");
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            for_each_configuration_pack<Layout>(workspace, [&](auto& rows, int lanes) {
                const T* pack_from = rows.input(q_from, nq);
                const T* pack_to = rows.input(q_to, nq);
                const T* pack_dfrom = rows.input(dq_from, nv);
                const T* pack_dto = rows.input(dq_to, nv);
                T* pack_q = rows.output(q, nq);
                T* pack_tangent = rows.output(dq, nv);
                for (int lane = 0; lane < lanes; ++lane) {
                    articulus::detail::algorithm_core::interpolate_jvp_strided(view,
                        rows.row(pack_from, lane, nq), rows.row(pack_to, lane, nq), alpha,
                        rows.row(pack_dfrom, lane, nv), rows.row(pack_dto, lane, nv), dalpha,
                        rows.row(pack_q, lane, nq), rows.row(pack_tangent, lane, nv), rows.stride);
                }
                rows.store(pack_q, q, nq);
                rows.store(pack_tangent, dq, nv);
            });
            workspace.invalidate_body_state();
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief `integrate(q, v, dt)` and its tangent for every robot.
     *
     * @param model Articulated model.
     * @param workspace Workspace paired with `model`.
     * @param q Configurations, `q[coordinate * batch + robot]`.
     * @param v Tangent velocities, same layout.
     * @param dt Time step shared by the batch.
     * @param dq Tangent directions for `q` (tangent layout of `v`).
     * @param dv Tangent directions for `v`.
     * @param q_next Output configurations (may alias `q`).
     * @param dq_next Output tangents of `q_next`, tangent layout.
     *
     * @see articulus::integrate_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void integrate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T dt, const T* dq, const T* dv, T* q_next, T* dq_next)
    {
        detail::integrate_jvp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, v, dt, dq, dv, q_next, dq_next);
    }

    // clang-format off
    /**
     * @brief `difference(q_from, q_to)` and its tangent for every robot (coordinate-major).
     * @see articulus::difference_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void difference_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv)
    {
        detail::difference_jvp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q_from, q_to, dq_from, dq_to, v, dv);
    }

    // clang-format off
    /**
     * @brief `interpolate(q_from, q_to, alpha)` and its tangent for every robot
     * (coordinate-major); `alpha` and `dalpha` are shared by the batch.
     * @see articulus::interpolate_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void interpolate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq)
    {
        detail::interpolate_jvp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q_from, q_to, alpha, dq_from, dq_to, dalpha, q, dq);
    }

    // `simd::robot_major` runs the same maps on robot-major arrays, `q[robot * nq + coordinate]`
    // and `v[robot * nv + coordinate]`, inputs and outputs alike.
    namespace robot_major
    {

        template <class T, int Width>
        void integrate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, const T* dq, const T* dv, T* q_next, T* dq_next)
        {
            detail::integrate_jvp_impl<ArrayLayout::robot_major>(
                model, workspace, q, v, dt, dq, dv, q_next, dq_next);
        }

        template <class T, int Width>
        void difference_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
            const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv)
        {
            detail::difference_jvp_impl<ArrayLayout::robot_major>(
                model, workspace, q_from, q_to, dq_from, dq_to, v, dv);
        }

        template <class T, int Width>
        void interpolate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
            const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq)
        {
            detail::interpolate_jvp_impl<ArrayLayout::robot_major>(
                model, workspace, q_from, q_to, alpha, dq_from, dq_to, dalpha, q, dq);
        }

    } // namespace robot_major

} // namespace articulus::simd
