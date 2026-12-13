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
 * robot-major, `q[robot * nq + coordinate]`; tangents of a configuration are in the tangent
 * layout of `v`. `dt`, `alpha` and `dalpha` are shared by the batch, like the values'. Tangent
 * inputs may be null (zero) and the value outputs (`q_next`, `v`, `q`) null (only the tangent is
 * computed then), and outputs may alias the matching inputs.
 *
 * @see articulus::integrate_jvp, articulus::difference_jvp, articulus::interpolate_jvp
 */
// clang-format on

#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <class T, int Width>
        void integrate_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, const T* dq, const T* dv, T* q_next, T* dq_next,
            int tangent_group = 1)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(dt, "integration timestep");
            validate_model_workspace(model, workspace);
            if (q_next != nullptr) {
                require_robot_arrays(workspace, q, model.nq(), "q input");
            }
            require_robot_arrays(workspace, v, model.nv(), "v input");
            if (tangent_group <= 1) {
                require_robot_arrays(workspace, dq_next, model.nv(), "dq output");
            }
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            if (tangent_group <= 1) {
                for_each_configuration_robot(workspace, [&](int robot) {
                    articulus::detail::algorithm_core::integrate_jvp(view, robot_row(q, robot, nq),
                        robot_row(v, robot, nv), dt, robot_row(dq, robot, nv),
                        robot_row(dv, robot, nv), robot_row(q_next, robot, nq),
                        robot_row(dq_next, robot, nv));
                });
            } else {
                const int robots = workspace.batch_size();
                const int tasks = robots * tangent_group;
                workspace.parallel_for(tasks, [&](int task, int) {
                    const int robot = task / tangent_group;
                    const int j = task % tangent_group;
                    const int row = robot * tangent_group + j;
                    articulus::detail::algorithm_core::integrate_jvp(view, robot_row(q, robot, nq),
                        robot_row(v, robot, nv), dt, robot_row(dq, row, nv), robot_row(dv, row, nv),
                        j == 0 ? robot_row(q_next, robot, nq) : nullptr,
                        robot_row(dq_next, row, nv));
                });
            }
            workspace.invalidate_body_state();
        }

        template <class T, int Width>
        void difference_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q_from, const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv,
            int tangent_group = 1)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_model_workspace(model, workspace);
            require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
            require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
            if (tangent_group <= 1) {
                require_robot_arrays(workspace, dv, model.nv(), "dv output");
            }
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            if (tangent_group <= 1) {
                for_each_configuration_robot(workspace, [&](int robot) {
                    articulus::detail::algorithm_core::difference_jvp(view,
                        robot_row(q_from, robot, nq), robot_row(q_to, robot, nq),
                        robot_row(dq_from, robot, nv), robot_row(dq_to, robot, nv),
                        robot_row(v, robot, nv), robot_row(dv, robot, nv));
                });
            } else {
                const int robots = workspace.batch_size();
                const int tasks = robots * tangent_group;
                workspace.parallel_for(tasks, [&](int task, int) {
                    const int robot = task / tangent_group;
                    const int j = task % tangent_group;
                    const int row = robot * tangent_group + j;
                    articulus::detail::algorithm_core::difference_jvp(view,
                        robot_row(q_from, robot, nq), robot_row(q_to, robot, nq),
                        robot_row(dq_from, row, nv), robot_row(dq_to, row, nv),
                        j == 0 ? robot_row(v, robot, nv) : nullptr, robot_row(dv, row, nv));
                });
            }
        }

        template <class T, int Width>
        void interpolate_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q_from, const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha,
            T* q, T* dq, int tangent_group = 1)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            articulus::detail::require_finite(alpha, "interpolation parameter");
            articulus::detail::require_finite(dalpha, "interpolation parameter tangent");
            validate_model_workspace(model, workspace);
            require_robot_arrays(workspace, q_from, model.nq(), "q_from input");
            require_robot_arrays(workspace, q_to, model.nq(), "q_to input");
            if (tangent_group <= 1) {
                require_robot_arrays(workspace, dq, model.nv(), "dq output");
            }
#endif
            const ModelView<T> view = model.view();
            const int nq = model.nq();
            const int nv = model.nv();
            if (tangent_group <= 1) {
                for_each_configuration_robot(workspace, [&](int robot) {
                    articulus::detail::algorithm_core::interpolate_jvp(view,
                        robot_row(q_from, robot, nq), robot_row(q_to, robot, nq), alpha,
                        robot_row(dq_from, robot, nv), robot_row(dq_to, robot, nv), dalpha,
                        robot_row(q, robot, nq), robot_row(dq, robot, nv));
                });
            } else {
                const int robots = workspace.batch_size();
                const int tasks = robots * tangent_group;
                workspace.parallel_for(tasks, [&](int task, int) {
                    const int robot = task / tangent_group;
                    const int j = task % tangent_group;
                    const int row = robot * tangent_group + j;
                    articulus::detail::algorithm_core::interpolate_jvp(view,
                        robot_row(q_from, robot, nq), robot_row(q_to, robot, nq), alpha,
                        robot_row(dq_from, row, nv), robot_row(dq_to, row, nv), dalpha,
                        j == 0 ? robot_row(q, robot, nq) : nullptr, robot_row(dq, row, nv));
                });
            }
            workspace.invalidate_body_state();
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief `integrate(q, v, dt)` and its tangent for every robot.
     *
     * @param model Articulated model.
     * @param workspace Workspace paired with `model`.
     * @param q Configurations, `q[robot * nq + coordinate]`.
     * @param v Tangent velocities, same layout.
     * @param dt Time step shared by the batch.
     * @param dq Tangent directions for `q` (tangent layout of `v`).
     * @param dv Tangent directions for `v`.
     * @param q_next Output configurations (may alias `q`).
     * @param dq_next Output tangents of `q_next`, tangent layout.
     * @param tangent_group Tangents per robot, @f$k@f$: `dq`, `dv` and `dq_next` then hold
     * `batch * k` rows, tangent `j` of robot `r` at row `r * k + j`.
     *
     * @see articulus::integrate_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void integrate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T dt, const T* dq, const T* dv, T* q_next, T* dq_next, int tangent_group = 1)
    {
        detail::integrate_jvp_impl(
            model, workspace, q, v, dt, dq, dv, q_next, dq_next, tangent_group);
    }

    // clang-format off
    /**
     * @brief `difference(q_from, q_to)` and its tangent for every robot.
     * @see articulus::difference_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void difference_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv, int tangent_group = 1)
    {
        detail::difference_jvp_impl(
            model, workspace, q_from, q_to, dq_from, dq_to, v, dv, tangent_group);
    }

    // clang-format off
    /**
     * @brief `interpolate(q_from, q_to, alpha)` and its tangent for every robot
     * `alpha` and `dalpha` are shared by the batch.
     * @see articulus::interpolate_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void interpolate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq,
        int tangent_group = 1)
    {
        detail::interpolate_jvp_impl(
            model, workspace, q_from, q_to, alpha, dq_from, dq_to, dalpha, q, dq, tangent_group);
    }

    // clang-format off
    /** @brief Multi-tangent `integrate_jvp` for `tangents.count` directions per robot. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void integrate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, T dt, const TangentGroup<T>& tangents, T* q_next, T* dq_next)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD integrate_jvp");
        detail::integrate_jvp_impl(
            model, workspace, q, v, dt, tangents.dq, tangents.dv, q_next, dq_next, tangents.count);
    }

    // clang-format off
    /** @brief Multi-tangent `difference_jvp` for `tangents.count` directions per robot. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void difference_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, const TangentGroup<T>& tangents, T* v, T* dv)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD difference_jvp");
        detail::difference_jvp_impl(model, workspace, q_from, q_to, tangents.dq_from,
            tangents.dq_to, v, dv, tangents.count);
    }

    // clang-format off
    /** @brief Multi-tangent `interpolate_jvp` for `tangents.count` directions per robot. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void interpolate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q_from,
        const T* q_to, T alpha, const TangentGroup<T>& tangents, T* q, T* dq)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD interpolate_jvp");
        detail::interpolate_jvp_impl(model, workspace, q_from, q_to, alpha, tangents.dq_from,
            tangents.dq_to, tangents.dalpha, q, dq, tangents.count);
    }

} // namespace articulus::simd
