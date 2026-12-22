#pragma once

#include <articulus/algorithm/detail/core/jacobian_time_derivative.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/config.hpp>
#include <articulus/math/vec3.hpp>
#include <articulus/spatial/motion.hpp>
#include <articulus/spatial/reference.hpp>
#include <articulus/spatial/transform.hpp>

// Center of mass and its Jacobian, and their time derivatives.
//
// Everything is expressed in the world frame unless stated otherwise. The universe (body 0) is
// fixed and never contributes mass. A backend context supplies:
//   value_type                   scalar (T, or a SIMD pack) of the arithmetic
//   body_count(), parent(i)      tree, parents before children
//   mass(i), center(i)           link mass and COM in the body frame
//   pose(i)                      body-to-world pose
//   velocity(i), acceleration(i) cached body-local spatial motions (only where used)
//                                (velocity(i) as in core/jacobian_time_derivative.hpp)
//   subtree_mass(i), subtree_moment(i), subtree_moment_rate(i)   per-body scratch
//   clear_com_jacobian(out), add_com_column(out, k, Vec3)   3 x nv output
// plus the Jacobian hooks of JacobianContext (joint columns, mimic hooks, output stores).
namespace articulus::detail::algorithm_core
{

    // World velocity of the COM point of body `i` (body-local motion `v`, COM `c`).
    template <class Context>
    ARTICULUS_HD Vec3<typename Context::value_type> com_point_velocity(Context& context, int body)
    {
        const auto velocity = context.velocity(body);
        return context.pose(body).rotation.act(
            velocity.linear + velocity.angular.cross(context.center(body)));
    }

    // Total mass, COM position and (optionally) COM velocity and classical acceleration.
    //
    // The COM point of a body has, in body axes,
    //   v_p = v + w x c,        a_p = A + w x v + alpha x c + w x (w x c)
    // where (w, v) is the body's spatial velocity, (alpha, A) its spatial acceleration and c the
    // COM in the body frame; the world values rotate these by the body orientation.
    template <class Context, bool WithVelocity, bool WithAcceleration>
    ARTICULUS_HD void center_of_mass_state(Context& context,
        Vec3<typename Context::value_type>& com, Vec3<typename Context::value_type>* com_velocity,
        Vec3<typename Context::value_type>* com_acceleration)
    {
        using value_type = typename Context::value_type;
        using vec3 = Vec3<value_type>;

        value_type total(0);
        vec3 moment { value_type(0), value_type(0), value_type(0) };
        vec3 velocity_moment = moment;
        vec3 acceleration_moment = moment;

        for (int body = 1; body < context.body_count(); ++body) {
            const value_type mass = context.mass(body);
            const auto center = context.center(body);
            const auto pose = context.pose(body);
            total = total + mass;
            moment += (pose.translation + pose.rotation.act(center)) * mass;
            if constexpr (WithVelocity) {
                const auto motion = context.velocity(body);
                const vec3 point_velocity = motion.linear + motion.angular.cross(center);
                velocity_moment += pose.rotation.act(point_velocity) * mass;
                if constexpr (WithAcceleration) {
                    const auto acceleration = context.acceleration(body);
                    const vec3 point_acceleration = acceleration.linear
                        + motion.angular.cross(motion.linear) + acceleration.angular.cross(center)
                        + motion.angular.cross(motion.angular.cross(center));
                    acceleration_moment += pose.rotation.act(point_acceleration) * mass;
                }
            }
        }

        const value_type inverse
            = safe_inverse_mass<value_type, typename Context::scalar_type>(total);
        com = moment * inverse;
        if constexpr (WithVelocity) {
            *com_velocity = velocity_moment * inverse;
            if constexpr (WithAcceleration) {
                *com_acceleration = acceleration_moment * inverse;
            }
        }
    }

    // Subtree mass m_j and mass-weighted COM moment  sum_{i in subtree(j)} m_i p_i  (world), and
    // with `WithVelocity` the moment rate  sum m_i dp_i/dt. Returns the total mass.
    template <bool WithVelocity, class Context, class Exec = SerialExec>
    ARTICULUS_HD typename Context::value_type subtree_moments(
        Context& context, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;
        const int count = context.body_count();
        exec.par_for(count, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            if (body == 0) {
                context.subtree_mass(0) = value_type(0);
                context.subtree_moment(0) = Vec3<value_type> { };
                if constexpr (WithVelocity) {
                    context.subtree_moment_rate(0) = Vec3<value_type> { };
                }
                return;
            }
            const value_type mass = context.mass(body);
            const auto pose = context.pose(body);
            context.subtree_mass(body) = mass;
            context.subtree_moment(body)
                = (pose.translation + pose.rotation.act(context.center(body))) * mass;
            if constexpr (WithVelocity) {
                context.subtree_moment_rate(body) = com_point_velocity(context, body) * mass;
            }
        });
        exec.sync();
        exec.dag_bwd_colored(
            context, [](int) { },
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int parent = context.parent(body);
                if (parent >= 0) {
                    context.subtree_mass(parent)
                        = context.subtree_mass(parent) + context.subtree_mass(body);
                    context.subtree_moment(parent) += context.subtree_moment(body);
                    if constexpr (WithVelocity) {
                        context.subtree_moment_rate(parent) += context.subtree_moment_rate(body);
                    }
                }
            });
        return count > 0 ? context.subtree_mass(0) : value_type(0);
    }

    // COM Jacobian, 3 x nv column-major (`output[3 * k + r]`). A joint column s = (w, v0) (world
    // origin) moves every body of the joint's subtree, so the COM moves with
    //   dcom/dq_k = (1/M) sum_{i in subtree} m_i (v0 + w x p_i) = (m_sub v0 + w x moment_sub) / M .
    // A mimic joint adds its own column, scaled by the multiplier, to its source's column.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void compute_com_jacobian(
        Context& context, typename Context::scalar_type* output, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;

        const value_type inverse = safe_inverse_mass<value_type, typename Context::scalar_type>(
            subtree_moments<false>(context, exec));
        if (exec.is_leader()) {
            context.clear_com_jacobian(output);
        }
        exec.sync();
        const int count = context.body_count();
        exec.par_for(count > 1 ? count - 1 : 0, [&](int idx) ARTICULUS_HOST_LAMBDA_INLINE {
            const int body = idx + 1;
            const int dimension = context.joint_dimension(body);
            const value_type mass = context.subtree_mass(body) * inverse;
            const auto moment = context.subtree_moment(body) * inverse;
            for (int column = 0; column < dimension; ++column) {
                const auto s = world_column(context, body, column);
                context.add_com_column(output, context.velocity_index(body) + column,
                    s.linear * mass + s.angular.cross(moment));
            }
            if constexpr (Exec::is_serial && context_supports_mimic<Context>::value) {
                if (context.body_is_mimic(body)) {
                    const auto s = world_column(context, body, 0);
                    context.add_com_column(output, context.mimic_source_velocity_index(body),
                        (s.linear * mass + s.angular.cross(moment))
                            * context.mimic_multiplier(body));
                }
            }
        });
        exec.sync();
        if constexpr (!Exec::is_serial && context_supports_mimic<Context>::value) {
            if (exec.is_leader()) {
                for (int body = 1; body < count; ++body) {
                    if (context.body_is_mimic(body)) {
                        const value_type mass = context.subtree_mass(body) * inverse;
                        const auto moment = context.subtree_moment(body) * inverse;
                        const auto s = world_column(context, body, 0);
                        context.add_com_column(output, context.mimic_source_velocity_index(body),
                            (s.linear * mass + s.angular.cross(moment))
                                * context.mimic_multiplier(body));
                    }
                }
            }
            exec.sync();
        }
    }

    // Time derivative of the COM Jacobian. A world column moves as d s/dt = V_j x s with V_j the
    // world-origin velocity of its body, so
    //   d/dt (m_sub v0 + w x moment) = m_sub dv0 + dw x moment + w x moment_rate .
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void compute_com_jacobian_derivative(
        Context& context, typename Context::scalar_type* output, const Exec& exec = { })
    {
        using value_type = typename Context::value_type;

        const value_type inverse = safe_inverse_mass<value_type, typename Context::scalar_type>(
            subtree_moments<true>(context, exec));
        if (exec.is_leader()) {
            context.clear_com_jacobian(output);
        }
        exec.sync();
        const int count = context.body_count();
        exec.par_for(count > 1 ? count - 1 : 0, [&](int idx) ARTICULUS_HOST_LAMBDA_INLINE {
            const int body = idx + 1;
            const int dimension = context.joint_dimension(body);
            bool mimic = false;
            if constexpr (Exec::is_serial && context_supports_mimic<Context>::value) {
                mimic = context.body_is_mimic(body);
            }
            if (dimension == 0 && !mimic) {
                return;
            }
            const value_type mass = context.subtree_mass(body) * inverse;
            const auto moment = context.subtree_moment(body) * inverse;
            const auto moment_rate = context.subtree_moment_rate(body) * inverse;
            typename Context::motion_type velocity { };
            if (!context.has_jacobian_rates()) {
                velocity = world_body_velocity(context, body);
            }
            for (int column = 0; column < dimension; ++column) {
                const auto s = world_column(context, body, column);
                const auto rate = world_column_rate(context, body, column, s, velocity);
                context.add_com_column(output, context.velocity_index(body) + column,
                    rate.linear * mass + rate.angular.cross(moment) + s.angular.cross(moment_rate));
            }
            if constexpr (Exec::is_serial && context_supports_mimic<Context>::value) {
                if (mimic) {
                    const auto s = world_column(context, body, 0);
                    const auto rate = world_column_rate(context, body, 0, s, velocity);
                    context.add_com_column(output, context.mimic_source_velocity_index(body),
                        (rate.linear * mass + rate.angular.cross(moment)
                            + s.angular.cross(moment_rate))
                            * context.mimic_multiplier(body));
                }
            }
        });
        exec.sync();
        if constexpr (!Exec::is_serial && context_supports_mimic<Context>::value) {
            if (exec.is_leader()) {
                for (int body = 1; body < count; ++body) {
                    if (context.body_is_mimic(body)) {
                        const value_type mass = context.subtree_mass(body) * inverse;
                        const auto moment = context.subtree_moment(body) * inverse;
                        const auto moment_rate = context.subtree_moment_rate(body) * inverse;
                        typename Context::motion_type velocity { };
                        if (!context.has_jacobian_rates()) {
                            velocity = world_body_velocity(context, body);
                        }
                        const auto s = world_column(context, body, 0);
                        const auto rate = world_column_rate(context, body, 0, s, velocity);
                        context.add_com_column(output, context.mimic_source_velocity_index(body),
                            (rate.linear * mass + rate.angular.cross(moment)
                                + s.angular.cross(moment_rate))
                                * context.mimic_multiplier(body));
                    }
                }
            }
            exec.sync();
        }
    }

    // The center of mass, and optionally its tangent along dq, of one pass. A body's first moment
    // reaches its parent through the parent's pose of it, and its tangent moment needs the twist,
    // which follows the velocity recursion with v = dq. Stores a subtree's mass in
    // force(body).torque.x, its first moment in force(body).force, and its tangent moment in
    // tangent_velocity(body).linear. Requires context.xup() for every body. The universe (body 0)
    // never contributes mass.
    template <class Context>
    ARTICULUS_HD void center_of_mass_primal(Context& context, typename Context::scalar_type* com,
        typename Context::scalar_type* com_tangent)
    {
        using value_type = typename Context::value_type;
        if (com_tangent != nullptr) {
            for (int body = 0; body < context.body_count(); ++body) {
                const int parent = context.parent(body);
                SpatialMotion<value_type> twist = context.joint_motion_tangent(body);
                if (parent >= 0) {
                    const auto& above = context.tangent_force(parent);
                    twist += context.xup(body).apply_motion(
                        SpatialMotion<value_type> { above.torque, above.force });
                }
                context.tangent_force(body)
                    = SpatialForce<value_type> { twist.angular, twist.linear };
            }
        }
        context.force(0) = SpatialForce<value_type> { };
        if (com_tangent != nullptr) {
            context.tangent_velocity(0).linear = Vec3<value_type> { };
        }
        for (int body = 1; body < context.body_count(); ++body) {
            const auto& inertia = context.inertia(body);
            context.force(body).torque.x = inertia.mass;
            context.force(body).force = inertia.center * inertia.mass;
            if (com_tangent != nullptr) {
                const auto& twist = context.tangent_force(body);
                context.tangent_velocity(body).linear = (twist.force * inertia.mass)
                    + twist.torque.cross(inertia.center * inertia.mass);
            }
        }
        for (int body = context.body_count() - 1; body > 0; --body) {
            const int parent = context.parent(body);
            const auto pose = context.xup(body).to_pose();
            const value_type mass = context.force(body).torque.x;
            const auto moment = pose.rotation.act(context.force(body).force);
            context.force(parent).torque.x = context.force(parent).torque.x + mass;
            context.force(parent).force
                = context.force(parent).force + moment + pose.translation * mass;
            if (com_tangent != nullptr) {
                context.tangent_velocity(parent).linear = context.tangent_velocity(parent).linear
                    + pose.rotation.act(context.tangent_velocity(body).linear);
            }
        }
        const value_type inverse = safe_inverse_mass<value_type, typename Context::scalar_type>(
            context.force(0).torque.x);
        const auto root = context.xup(0).to_pose();
        const auto result = root.rotation.act(context.force(0).force) * inverse
            + root.translation * (context.force(0).torque.x * inverse);
        context.store_vector(com, result);
        if (com_tangent != nullptr) {
            context.store_vector(
                com_tangent, root.rotation.act(context.tangent_velocity(0).linear) * inverse);
        }
    }

    // Fused primal pass for center_of_mass(q[, v[, a]]) JVP: computes total mass, COM position,
    // and optionally COM velocity and classical acceleration, while keeping body velocities,
    // accelerations, and subtree linear momenta/forces in scratch for center_of_mass_jvp_tangent.
    // Returns 1 / total_mass. Requires context.xup() for every body.
    template <bool WithVelocity, bool WithAcceleration, class Context>
    ARTICULUS_HD typename Context::value_type center_of_mass_jvp_primal(Context& context,
        Vec3<typename Context::value_type>& com, Vec3<typename Context::value_type>* com_velocity,
        Vec3<typename Context::value_type>* com_acceleration)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        using vec3 = Vec3<value_type>;

        const int count = context.body_count();
        context.articulated_bias(0) = SpatialForce<value_type> { };
        if constexpr (WithVelocity) {
            context.velocity(0) = motion { };
            context.force(0) = SpatialForce<value_type> { };
        }
        if constexpr (WithAcceleration) {
            context.acceleration(0) = motion { };
        }

        for (int body = 1; body < count; ++body) {
            const auto& inertia = context.inertia(body);
            context.articulated_bias(body).torque.x = inertia.mass;
            context.articulated_bias(body).force = inertia.center * inertia.mass;
            if constexpr (WithVelocity) {
                const int parent = context.parent(body);
                const auto& X = context.xup(body);
                const motion vj = context.joint_velocity(body);
                const motion vel
                    = (parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { }) + vj;
                context.velocity(body) = vel;
                const vec3 p = (vel.linear + vel.angular.cross(inertia.center)) * inertia.mass;
                context.force(body).torque = p;
                if constexpr (WithAcceleration) {
                    const motion aj = context.joint_acceleration(body);
                    const motion acc
                        = (parent >= 0 ? X.apply_motion(context.acceleration(parent)) : motion { })
                        + cross_motion(vel, vj) + aj;
                    context.acceleration(body) = acc;
                    context.force(body).force
                        = (acc.linear + acc.angular.cross(inertia.center)) * inertia.mass
                        + vel.angular.cross(p);
                } else {
                    context.force(body).force = vec3 { };
                }
            }
        }

        for (int body = count - 1; body > 0; --body) {
            const int parent = context.parent(body);
            const auto pose = context.xup(body).to_pose();
            const value_type mass = context.articulated_bias(body).torque.x;
            context.articulated_bias(parent).torque.x
                = context.articulated_bias(parent).torque.x + mass;
            context.articulated_bias(parent).force
                += pose.rotation.act(context.articulated_bias(body).force)
                + pose.translation * mass;
            if constexpr (WithVelocity) {
                context.force(parent).torque += pose.rotation.act(context.force(body).torque);
                if constexpr (WithAcceleration) {
                    context.force(parent).force += pose.rotation.act(context.force(body).force);
                }
            }
        }

        const value_type inverse = safe_inverse_mass<value_type, typename Context::scalar_type>(
            context.articulated_bias(0).torque.x);
        const auto root = context.xup(0).to_pose();
        com = root.rotation.act(context.articulated_bias(0).force) * inverse + root.translation;
        if constexpr (WithVelocity) {
            *com_velocity = root.rotation.act(context.force(0).torque) * inverse;
            if constexpr (WithAcceleration) {
                *com_acceleration = root.rotation.act(context.force(0).force) * inverse;
            }
        }
        return inverse;
    }

    // Fused tangent pass for center_of_mass(q[, v[, a]]) JVP. Reads primal Xup, velocity,
    // acceleration, and subtree linear momenta/forces (in force().torque / force().force) without
    // modifying them, so it can be called repeatedly for a group of tangents sharing the same
    // primal state.
    template <bool WithVelocity, bool WithAcceleration, class Context>
    ARTICULUS_HD void center_of_mass_jvp_tangent(Context& context,
        const typename Context::value_type& inverse_mass, Vec3<typename Context::value_type>& dcom,
        Vec3<typename Context::value_type>* dcom_velocity,
        Vec3<typename Context::value_type>* dcom_acceleration)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        using vec3 = Vec3<value_type>;

        const int count = context.body_count();
        context.c(0) = motion { };
        context.articulated_bias(0).force = vec3 { };
        if constexpr (WithVelocity) {
            context.tangent_velocity(0) = motion { };
            context.tangent_force(0) = SpatialForce<value_type> { };
        }
        if constexpr (WithAcceleration) {
            context.tangent_acceleration(0) = motion { };
        }

        for (int body = 1; body < count; ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto& inertia = context.inertia(body);
            const motion s = context.joint_motion_tangent(body);
            const motion w = (parent >= 0 ? X.apply_motion(context.c(parent)) : motion { }) + s;
            context.c(body) = w;
            context.articulated_bias(body).force
                = (w.linear + w.angular.cross(inertia.center)) * inertia.mass;
            if constexpr (WithVelocity) {
                const motion vp_in_b
                    = parent >= 0 ? X.apply_motion(context.velocity(parent)) : motion { };
                const motion dvj = context.joint_velocity_tangent(body);
                const motion dvel
                    = (parent >= 0 ? X.apply_motion(context.tangent_velocity(parent)) : motion { })
                    - cross_motion(s, vp_in_b) + dvj;
                context.tangent_velocity(body) = dvel;
                const vec3 dp = (dvel.linear + dvel.angular.cross(inertia.center)) * inertia.mass;
                context.tangent_force(body).torque = dp;
                if constexpr (WithAcceleration) {
                    const motion ap_in_b
                        = parent >= 0 ? X.apply_motion(context.acceleration(parent)) : motion { };
                    const motion vj = context.joint_velocity(body);
                    const motion daj = context.joint_acceleration_tangent(body);
                    const motion vel = context.velocity(body);
                    const motion dacc
                        = (parent >= 0 ? X.apply_motion(context.tangent_acceleration(parent))
                                       : motion { })
                        - cross_motion(s, ap_in_b) + cross_motion(dvel, vj) + cross_motion(vel, dvj)
                        + daj;
                    context.tangent_acceleration(body) = dacc;
                    const vec3 p = (vel.linear + vel.angular.cross(inertia.center)) * inertia.mass;
                    context.tangent_force(body).force
                        = (dacc.linear + dacc.angular.cross(inertia.center)) * inertia.mass
                        + dvel.angular.cross(p) + vel.angular.cross(dp);
                } else {
                    context.tangent_force(body).force = vec3 { };
                }
            }
        }

        for (int body = count - 1; body > 0; --body) {
            const int parent = context.parent(body);
            const auto pose = context.xup(body).to_pose();
            context.articulated_bias(parent).force
                += pose.rotation.act(context.articulated_bias(body).force);
            if constexpr (WithVelocity) {
                const vec3 s_ang = context.joint_motion_tangent(body).angular;
                context.tangent_force(parent).torque += pose.rotation.act(
                    context.tangent_force(body).torque + s_ang.cross(context.force(body).torque));
                if constexpr (WithAcceleration) {
                    context.tangent_force(parent).force += pose.rotation.act(
                        context.tangent_force(body).force + s_ang.cross(context.force(body).force));
                }
            }
        }

        const auto root = context.xup(0).to_pose();
        dcom = root.rotation.act(context.articulated_bias(0).force) * inverse_mass;
        if constexpr (WithVelocity) {
            *dcom_velocity = root.rotation.act(context.tangent_force(0).torque) * inverse_mass;
            if constexpr (WithAcceleration) {
                *dcom_acceleration
                    = root.rotation.act(context.tangent_force(0).force) * inverse_mass;
            }
        }
    }

    // The center-of-mass Jacobian with its tangent and cotangent, in the world frame. With m_b and
    // h_b the mass and the first moment of the subtree of b about b's origin in b's axes, and M the
    // total mass, a column (w_k, v_k) = S_k of b's joint is
    //
    //   J_k = R_b a_k / M,  a_k = m_b v_k + w_k x h_b
    //
    // S_k and m_b are constant in b, and only the joints strictly below b change h_b in b's axes,
    // while every joint from the root to b turns those axes:
    //
    //   dJ_k = R_b (w x a_k + w_k x dh_b) / M,  dh_b = sum over children c of R_c (dh_c + d_c)
    //
    // with w b's angular tangent in its axes and d_c = m_c t_c + o_c x h_c for c's joint motion
    // (o_c, t_c) = S_c dq_c. This is the time derivative of the Jacobian at v = dq. Its adjoint,
    // for a world cotangent W_k on each column and e_k = R_b w_k the column's world axis, is
    //
    //   q_bar_j = e_j . A_j + J_j . B_j
    //   A_j = sum of J_k x W_k over the joints k from j's body down its subtree
    //   B_j = sum of W_k x e_k over the joints k strictly above j's body
    //
    // so one pass from the root and one back cost O(N_b + n_v), with no second-order tensor. A
    // mimic joint's column adds to its source's with the multiplier. Arrays are written through
    // add_frame_vector and load_frame_vector with the coordinate as the index. force(body) holds
    // the mass in torque.x and the moment in force, minv_world_transform(body) the body's transform
    // from the world, and acceleration(body) w and dh_b, or B and A, in angular and linear.

    // A body's transform from the world, and its own mass and moment; returns its mass, which is
    // zero for the universe (body 0).
    template <class Context>
    ARTICULUS_HD typename Context::value_type com_jacobian_seed(Context& context, int body)
    {
        using value_type = typename Context::value_type;
        const int parent = context.parent(body);
        context.minv_world_transform(body) = parent >= 0
            ? SpatialTransform<value_type>::compose(
                  context.xup(body), context.minv_world_transform(parent))
            : SpatialTransform<value_type>(context.xup(body));
        if (parent < 0) {
            context.force(body) = SpatialForce<value_type> { };
            return value_type { };
        }
        const auto& inertia = context.inertia(body);
        context.force(body).torque.x = inertia.mass;
        context.force(body).force = inertia.center * inertia.mass;
        return inertia.mass;
    }

    template <class Context>
    ARTICULUS_HD void center_of_mass_jacobian_columns(Context& context,
        typename Context::scalar_type* jacobian, typename Context::scalar_type* jacobian_tangent)
    {
        using value_type = typename Context::value_type;
        value_type total { };
        for (int body = 0; body < context.body_count(); ++body) {
            total += com_jacobian_seed(context, body);
            if (jacobian_tangent != nullptr) {
                const int parent = context.parent(body);
                auto angular = context.joint_motion_tangent(body).angular;
                if (parent >= 0) {
                    angular += context.xup(body).E * context.acceleration(parent).angular;
                }
                context.acceleration(body) = SpatialMotion<value_type> { angular, { } };
            }
        }
        const value_type inverse
            = safe_inverse_mass<value_type, typename Context::scalar_type>(total);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const value_type mass = context.force(body).torque.x;
            const auto moment = context.force(body).force;
            const auto to_world = context.minv_world_transform(body).E.transpose();
            const value_type scale = context.jacobian_weight(body) * inverse;
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const int coordinate = context.jacobian_coordinate(body, column);
                const auto S = context.joint_subspace(body, column);
                const auto a = S.linear * mass + S.angular.cross(moment);
                if (jacobian != nullptr) {
                    context.add_frame_vector(jacobian, coordinate, (to_world * a) * scale);
                }
                if (jacobian_tangent != nullptr) {
                    const auto& motion = context.acceleration(body);
                    context.add_frame_vector(jacobian_tangent, coordinate,
                        (to_world * (motion.angular.cross(a) + S.angular.cross(motion.linear)))
                            * scale);
                }
            }
            const int parent = context.parent(body);
            if (parent >= 0) {
                const auto pose = context.xup(body).to_pose();
                if (jacobian_tangent != nullptr) {
                    const auto own = context.joint_motion_tangent(body);
                    context.acceleration(parent).linear
                        += pose.rotation.act(context.acceleration(body).linear + own.linear * mass
                            + own.angular.cross(moment));
                }
                context.force(parent).torque.x = context.force(parent).torque.x + mass;
                context.force(parent).force += pose.rotation.act(moment) + pose.translation * mass;
            }
        }
    }

} // namespace articulus::detail::algorithm_core
