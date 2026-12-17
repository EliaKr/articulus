#pragma once

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/config.hpp>
#include <articulus/spatial/motion.hpp>
#include <articulus/spatial/reference.hpp>
#include <articulus/spatial/transform.hpp>

// Time derivatives of the body and frame Jacobians. A backend context supplies what
// core/jacobian.hpp needs (joint columns, mimic hooks, output stores) plus
//   velocity(i)   the cached body-local spatial velocity of body i
//   has_jacobian_rates(), joint_jacobian_rate(i, k)   the optional cache of the world-origin
//                 column rates ds/dt of every joint (see compute_joint_jacobian_rates)
namespace articulus::detail::algorithm_core
{

    // World-origin (Plucker) column `column` of body `body`'s joint.
    template <class Context>
    ARTICULUS_HD typename Context::motion_type world_column(Context& context, int body, int column)
    {
        return context.has_jacobians() ? context.joint_jacobian(body, column)
                                       : world_joint_motion(context, body, column);
    }

    // World-origin spatial velocity of a body from its cached local velocity.
    template <class Context>
    ARTICULUS_HD typename Context::motion_type world_body_velocity(Context& context, int body)
    {
        using value_type = typename Context::value_type;
        return SpatialTransform<value_type>::from_pose(context.pose(body).inverse())
            .apply_motion(context.velocity(body));
    }

    // The rate ds/dt = V_j x s of a world-origin joint column: read from the cache when the
    // context holds one, otherwise computed from the world velocity `velocity` of the joint's body.
    template <class Context>
    ARTICULUS_HD typename Context::motion_type world_column_rate(Context& context, int body,
        int column, const typename Context::motion_type& s,
        const typename Context::motion_type& velocity)
    {
        return context.has_jacobian_rates() ? context.joint_jacobian_rate(body, column)
                                            : cross_motion(velocity, s);
    }

    // Compute and cache the rate ds/dt of every joint column (the counterpart of
    // compute_joint_jacobians). Needs the joint Jacobian cache and the body velocities.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void compute_joint_jacobian_rates(Context& context, const Exec& exec = { })
    {
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const auto velocity = world_body_velocity(context, body);
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.joint_jacobian_rate(body, column)
                    = cross_motion(velocity, context.joint_jacobian(body, column));
            }
            if constexpr (context_supports_mimic<Context>::value) {
                if (context.body_is_mimic(body)) {
                    context.joint_jacobian_rate(body, 0)
                        = cross_motion(velocity, context.joint_jacobian(body, 0));
                }
            }
        });
        exec.sync();
    }

    // Time derivative of a body or frame Jacobian, in the same reference convention as
    // compute_target_jacobian, so that  dV/dt = J a + dJ v  for the velocity V expressed there.
    //
    // With s the world-origin column of a joint on the support path and V_j the world-origin
    // velocity of that joint's body, d s/dt = V_j x s. The reference conventions then differ by:
    //   World:              dJ = ds/dt
    //   LocalWorldAligned:  J = (w, v0 + w x p_T),  so
    //                       dJ = (dw, dv0 + dw x p_T + w x dp_T),  dp_T = v0_T + w_T x p_T
    //   Local:              J = X s with X the world-to-target transform, dX/dt s = -V_T x (X s),
    //   so
    //                       dJ = X (ds/dt) - V_T^{local} x J
    // (V_T is the target body's world-origin velocity; a frame moves with its body.)
    template <class Context>
    ARTICULUS_HD void compute_target_jacobian_derivative(Context& context, int target_body,
        int target_frame, typename Context::scalar_type* output, ReferenceFrame reference,
        int column_offset = 0)
    {
        using value_type = typename Context::value_type;

        clear_jacobian(context, output, column_offset);

        const int body = target_frame >= 0 ? context.frame_parent(target_frame) : target_body;
        const auto body_pose = context.pose(body);
        const auto body_from_world = SpatialTransform<value_type>::from_pose(body_pose);
        const auto target_from_world = target_frame >= 0
            ? SpatialTransform<value_type>::compose(
                  context.frame_transform(target_frame), body_from_world)
            : body_from_world;
        const auto target_pose = target_frame >= 0
            ? body_pose * context.frame_transform(target_frame).to_pose()
            : body_pose;

        const auto target_velocity = world_body_velocity(context, body);
        const auto target_velocity_local = target_from_world.apply_motion(target_velocity);
        const auto point = target_pose.translation;
        const auto point_velocity = target_velocity.linear + target_velocity.angular.cross(point);

        auto column_rate = [&](int current, int column, const auto& current_velocity) {
            const auto s = world_column(context, current, column);
            const auto rate = world_column_rate(context, current, column, s, current_velocity);
            using motion_type = typename Context::motion_type;
            if (reference == ReferenceFrame::World) {
                return rate;
            }
            if (reference == ReferenceFrame::LocalWorldAligned) {
                return motion_type { rate.angular,
                    rate.linear + rate.angular.cross(point) + s.angular.cross(point_velocity) };
            }
            const auto local = target_from_world.apply_motion(s);
            return target_from_world.apply_motion(rate)
                - cross_motion(target_velocity_local, local);
        };

        for (int current = body; current >= 0; current = context.parent(current)) {
            const int dimension = context.joint_dimension(current);
            bool mimic = false;
            if constexpr (context_supports_mimic<Context>::value) {
                mimic = context.body_is_mimic(current);
            }
            if (dimension == 0 && !mimic) {
                continue;
            }
            // The world velocity of the joint's body is only needed when the rates are not cached.
            typename Context::motion_type velocity { };
            if (!context.has_jacobian_rates()) {
                velocity = world_body_velocity(context, current);
            }
            for (int column = 0; column < dimension; ++column) {
                context.add_jacobian(output,
                    column_offset + context.velocity_index(current) + column,
                    column_rate(current, column, velocity));
            }
            if constexpr (context_supports_mimic<Context>::value) {
                if (mimic) {
                    context.add_jacobian(output,
                        column_offset + context.mimic_source_velocity_index(current),
                        column_rate(current, 0, velocity) * context.mimic_multiplier(current));
                }
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void compute_bodies_jacobian_derivative(Context& context, const int* bodies,
        int body_count, typename Context::scalar_type* output, ReferenceFrame reference)
    {
        const int nv = context.velocity_dimension();
        for (int index = 0; index < body_count; ++index) {
            compute_target_jacobian_derivative(
                context, bodies[index], -1, output, reference, index * nv);
        }
    }

    template <class Context>
    ARTICULUS_HD void compute_frames_jacobian_derivative(Context& context, const int* frames,
        int frame_count, typename Context::scalar_type* output, ReferenceFrame reference)
    {
        const int nv = context.velocity_dimension();
        for (int index = 0; index < frame_count; ++index) {
            compute_target_jacobian_derivative(
                context, -1, frames[index], output, reference, index * nv);
        }
    }

    // Dense spatial velocity derivatives dV/dq and dV/dv of a body or frame in `reference`, in
    // the same 6 x nv column-major layout as the Jacobian (angular rows first). Either output may
    // be null.
    //
    // dV/dv is the target Jacobian J in `reference`. Under a right-trivialized configuration
    // perturbation dq_k on joint k (world column s_k, parent body world velocity V_{p(k)}):
    //   World:              (dV/dq)_k = s_k x (V_T - V_{p(k)})
    //   Local:              (dV/dq)_k = X_{T<-W} (V_{p(k)} x s_k)
    //   LocalWorldAligned:  with dV_W = s_k x (V_T - V_{p(k)}) and dp_T = s_k.lin + s_k.ang x p_T,
    //                       (dV/dq)_k = (dV_W.ang, dV_W.lin + dV_W.ang x p_T + V_T.ang x dp_T)
    // A mimic joint adds its column, scaled by the multiplier, to its source's column.
    template <class Context>
    ARTICULUS_HD void compute_target_velocity_derivatives(Context& context, int target_body,
        int target_frame, typename Context::scalar_type* dv_dq,
        typename Context::scalar_type* dv_dv, ReferenceFrame reference)
    {
        using value_type = typename Context::value_type;
        using motion_type = typename Context::motion_type;

        if (dv_dq != nullptr) {
            clear_jacobian(context, dv_dq);
        }
        if (dv_dv != nullptr) {
            clear_jacobian(context, dv_dv);
        }
        if (dv_dq == nullptr && dv_dv == nullptr) {
            return;
        }

        const int body = target_frame >= 0 ? context.frame_parent(target_frame) : target_body;
        const auto body_pose = context.pose(body);
        const auto body_from_world = SpatialTransform<value_type>::from_pose(body_pose);
        const auto target_from_world = target_frame >= 0
            ? SpatialTransform<value_type>::compose(
                  context.frame_transform(target_frame), body_from_world)
            : body_from_world;
        const auto target_pose = target_frame >= 0
            ? body_pose * context.frame_transform(target_frame).to_pose()
            : body_pose;
        const auto target_velocity = (dv_dq != nullptr && reference != ReferenceFrame::Local)
            ? world_body_velocity(context, body)
            : motion_type { };
        const auto point = target_pose.translation;

        const auto dv_column = [&](const motion_type& s) -> motion_type {
            if (reference == ReferenceFrame::World) {
                return s;
            }
            if (reference == ReferenceFrame::LocalWorldAligned) {
                return motion_type { s.angular, s.linear + s.angular.cross(point) };
            }
            return target_from_world.apply_motion(s);
        };

        const auto dq_column
            = [&](const motion_type& s, const motion_type& parent_velocity) -> motion_type {
            if (reference == ReferenceFrame::Local) {
                return target_from_world.apply_motion(cross_motion(parent_velocity, s));
            }
            const motion_type relative { target_velocity.angular - parent_velocity.angular,
                target_velocity.linear - parent_velocity.linear };
            const motion_type dv_world = cross_motion(s, relative);
            if (reference == ReferenceFrame::World) {
                return dv_world;
            }
            const auto dp = s.linear + s.angular.cross(point);
            return motion_type { dv_world.angular,
                dv_world.linear + dv_world.angular.cross(point)
                    + target_velocity.angular.cross(dp) };
        };

        for (int current = body; current >= 0; current = context.parent(current)) {
            const int dimension = context.joint_dimension(current);
            bool mimic = false;
            if constexpr (context_supports_mimic<Context>::value) {
                mimic = context.body_is_mimic(current);
            }
            if (dimension == 0 && !mimic) {
                continue;
            }
            const int parent = context.parent(current);
            const motion_type parent_velocity = (dv_dq != nullptr && parent >= 0)
                ? world_body_velocity(context, parent)
                : motion_type { };
            for (int column = 0; column < dimension; ++column) {
                const auto s = world_column(context, current, column);
                const int coordinate = context.velocity_index(current) + column;
                if (dv_dq != nullptr) {
                    context.add_jacobian(dv_dq, coordinate, dq_column(s, parent_velocity));
                }
                if (dv_dv != nullptr) {
                    context.add_jacobian(dv_dv, coordinate, dv_column(s));
                }
            }
            if constexpr (context_supports_mimic<Context>::value) {
                if (mimic) {
                    const auto s = world_column(context, current, 0);
                    const int coordinate = context.mimic_source_velocity_index(current);
                    const auto weight = context.mimic_multiplier(current);
                    if (dv_dq != nullptr) {
                        context.add_jacobian(
                            dv_dq, coordinate, dq_column(s, parent_velocity) * weight);
                    }
                    if (dv_dv != nullptr) {
                        context.add_jacobian(dv_dv, coordinate, dv_column(s) * weight);
                    }
                }
            }
        }
    }

} // namespace articulus::detail::algorithm_core
