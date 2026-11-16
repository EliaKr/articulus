#pragma once

// clang-format off
/**
 * @file configuration_vjp.hpp
 * @brief CPU SIMD batch reverse-mode (vector-Jacobian product) companions to `integrate`,
 * `difference` and `interpolate`.
 *
 * @details
 * The scalar `articulus::integrate_vjp`, `difference_vjp` and `interpolate_vjp` on every robot
 * of the workspace's batch, through the same per-joint maps, in the coordinate-major layout or
 * (`simd::robot_major`) the robot-major one; cotangents of a configuration are in the tangent
 * layout of `v`, and the cotangent inputs may be null (zero). `interpolate_vjp`'s `alpha_bar` holds one cotangent per robot,
 * `alpha_bar[robot]`, in both layouts (the batch's shared `alpha` has their sum).
 *
 * @see articulus::integrate_vjp, articulus::difference_vjp, articulus::interpolate_vjp
 */
// clang-format on

#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <ArrayLayout Layout, class T, int Width>
        void integrate_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, const T* q_next_bar, T* q_bar, T* v_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(dt, "integration timestep");
            validate_model_workspace(model, workspace);
            require_robot_arrays(workspace, q, model.nq(), "q input");
            require_robot_arrays(workspace, v, model.nv(), "v input");
            require_robot_arrays(workspace, q_bar, model.nv(), "q_bar output");
            require_robot_arrays(workspace, v_bar, model.nv(), "v_bar output");
#else
            (void)q;
#endif
            const ModelView<T> view = model.view();
            const int nv = model.nv();
            for_each_configuration_pack<Layout>(workspace, [&](auto& rows, int lanes) {
                const T* pack_v = rows.input(v, nv);
                const T* pack_bar = rows.input(q_next_bar, nv);
                T* pack_q_bar = rows.output(q_bar, nv);
                T* pack_v_bar = rows.output(v_bar, nv);
                for (int lane = 0; lane < lanes; ++lane) {
                    articulus::detail::algorithm_core::integrate_vjp_strided(view,
                        rows.row(pack_v, lane, nv), dt, rows.row(pack_bar, lane, nv),
                        rows.row(pack_q_bar, lane, nv), rows.row(pack_v_bar, lane, nv),
                        rows.stride);
                }
                rows.store(pack_q_bar, q_bar, nv);
                rows.store(pack_v_bar, v_bar, nv);
            });
        }

        template <ArrayLayout Layout, class T, int Width>
        void difference_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q_from, const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_model_workspace(model, workspace);
            require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
            require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
            require_robot_arrays(workspace, q_from_bar, model.nv(), "q_from_bar output");
            require_robot_arrays(workspace, q_to_bar, model.nv(), "q_to_bar output");
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            for_each_configuration_pack<Layout>(workspace, [&](auto& rows, int lanes) {
                const T* pack_from = rows.input(q_from, nq);
                const T* pack_to = rows.input(q_to, nq);
                const T* pack_bar = rows.input(v_bar, nv);
                T* pack_from_bar = rows.output(q_from_bar, nv);
                T* pack_to_bar = rows.output(q_to_bar, nv);
                for (int lane = 0; lane < lanes; ++lane) {
                    articulus::detail::algorithm_core::difference_vjp_strided(view,
                        rows.row(pack_from, lane, nq), rows.row(pack_to, lane, nq),
                        rows.row(pack_bar, lane, nv), rows.row(pack_from_bar, lane, nv),
                        rows.row(pack_to_bar, lane, nv), rows.stride);
                }
                rows.store(pack_from_bar, q_from_bar, nv);
                rows.store(pack_to_bar, q_to_bar, nv);
            });
        }

        template <ArrayLayout Layout, class T, int Width>
        void interpolate_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q_from, const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar,
            T* alpha_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(alpha, "interpolation parameter");
            validate_model_workspace(model, workspace);
            require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
            require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
            require_robot_arrays(workspace, q_from_bar, model.nv(), "q_from_bar output");
            require_robot_arrays(workspace, q_to_bar, model.nv(), "q_to_bar output");
            require_robot_arrays(workspace, alpha_bar, 1, "alpha_bar output");
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            for_each_configuration_pack<Layout>(workspace, [&](auto& rows, int lanes) {
                const T* pack_from = rows.input(q_from, nq);
                const T* pack_to = rows.input(q_to, nq);
                const T* pack_bar = rows.input(q_bar, nv);
                T* pack_from_bar = rows.output(q_from_bar, nv);
                T* pack_to_bar = rows.output(q_to_bar, nv);
                for (int lane = 0; lane < lanes; ++lane) {
                    articulus::detail::algorithm_core::interpolate_vjp_strided(view,
                        rows.row(pack_from, lane, nq), rows.row(pack_to, lane, nq), alpha,
                        rows.row(pack_bar, lane, nv), rows.row(pack_from_bar, lane, nv),
                        rows.row(pack_to_bar, lane, nv),
                        alpha_bar != nullptr ? alpha_bar + rows.block.base + lane : nullptr,
                        rows.stride);
                }
                rows.store(pack_from_bar, q_from_bar, nv);
                rows.store(pack_to_bar, q_to_bar, nv);
            });
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Cotangents of `integrate(q, v, dt)`'s inputs for every robot (coordinate-major).
     *
     * @param model Articulated model.
     * @param workspace Workspace paired with `model`.
     * @param q Configurations, `q[coordinate * batch + robot]` (do not enter the cotangents).
     * @param v Tangent velocities, same layout.
     * @param dt Time step shared by the batch.
     * @param q_next_bar Cotangents of `q_next` (tangent layout of `v`).
     * @param q_bar Output cotangents of `q`, tangent layout.
     * @param v_bar Output cotangents of `v`.
     *
     * @see articulus::integrate_vjp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void integrate_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T dt, const T* q_next_bar, T* q_bar, T* v_bar)
    {
        detail::integrate_vjp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q, v, dt, q_next_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @brief Cotangents of `difference(q_from, q_to)`'s inputs for every robot (coordinate-major).
     * @see articulus::difference_vjp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void difference_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar)
    {
        detail::difference_vjp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q_from, q_to, v_bar, q_from_bar, q_to_bar);
    }

    // clang-format off
    /**
     * @brief Cotangents of `interpolate(q_from, q_to, alpha)`'s inputs for every robot
     * (coordinate-major); `alpha_bar[robot]` is each robot's cotangent of the shared `alpha`.
     * @see articulus::interpolate_vjp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void interpolate_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T* alpha_bar)
    {
        detail::interpolate_vjp_impl<ArrayLayout::coordinate_major>(
            model, workspace, q_from, q_to, alpha, q_bar, q_from_bar, q_to_bar, alpha_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void integrate_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, const T* q_next_bar, T* q_bar, T* v_bar)
        {
            detail::integrate_vjp_impl<ArrayLayout::robot_major>(
                model, workspace, q, v, dt, q_next_bar, q_bar, v_bar);
        }

        template <class T, int Width>
        void difference_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
            const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar)
        {
            detail::difference_vjp_impl<ArrayLayout::robot_major>(
                model, workspace, q_from, q_to, v_bar, q_from_bar, q_to_bar);
        }

        template <class T, int Width>
        void interpolate_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
            const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T* alpha_bar)
        {
            detail::interpolate_vjp_impl<ArrayLayout::robot_major>(
                model, workspace, q_from, q_to, alpha, q_bar, q_from_bar, q_to_bar, alpha_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
