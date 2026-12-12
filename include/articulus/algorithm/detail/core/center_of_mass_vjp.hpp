#pragma once

#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/detail/core/centroidal.hpp>

// The cotangents of core/center_of_mass.hpp.
namespace articulus::detail::algorithm_core
{

    // q_bar = J_com(q)^T com_bar for a world-frame cotangent on the center of mass: the torques of
    // a uniform acceleration com_bar / total_mass applied at the root, which is what the mass of
    // each body feels through its own Jacobian. Velocities and accelerations do not enter. The
    // q_bar output must be zero-initialized.
    template <class Context>
    ARTICULUS_HD void center_of_mass_vjp(
        Context& context, const typename Context::scalar_type* com_bar)
    {
        using value_type = typename Context::value_type;
        value_type total_mass { };
        for (int body = 1; body < context.body_count(); ++body) {
            total_mass += context.inertia(body).mass;
        }
        const value_type inverse
            = safe_inverse_mass<value_type, typename Context::scalar_type>(total_mass);
        const SpatialMotion<value_type> root { { },
            { context.load_vector_entry(com_bar, 0) * inverse,
                context.load_vector_entry(com_bar, 1) * inverse,
                context.load_vector_entry(com_bar, 2) * inverse } };
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.acceleration(body)
                = context.xup(body).apply_motion(parent >= 0 ? context.acceleration(parent) : root);
            context.force(body) = context.inertia(body).mul(context.acceleration(body));
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int vjp_dimension = context.vjp_dimension(body);
            for (int column = 0; column < vjp_dimension; ++column) {
                context.accumulate_q_bar(body, column,
                    motion_force_dot(context.joint_subspace(body, column), context.force(body)));
            }
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.force(parent)
                    += context.xup(body).apply_force_to_parent(context.force(body));
            }
        }
    }

    // Fused cotangent of (com[, com_velocity[, com_acceleration]]) in (q[, v[, a]]):
    //   com_bar -> q_bar += J_com(q)^T com_bar
    //   vel_bar -> (q_bar, v_bar) += d(v_com)/d(q, v)^T vel_bar         (when WithVelocity)
    //   acc_bar -> (q_bar, v_bar, a_bar) += d(a_com)/d(q, v, a)^T acc_bar (when WithAcceleration)
    // Any cotangent pointer may be nullptr (skipping that contribution). Output buffers
    // (q_bar, v_bar, a_bar) must be zero-initialized.
    template <bool WithVelocity, bool WithAcceleration, class Context>
    ARTICULUS_HD void center_of_mass_motion_vjp(Context& context,
        const typename Context::scalar_type* com_bar, const typename Context::scalar_type* vel_bar,
        const typename Context::scalar_type* acc_bar)
    {
        using value_type = typename Context::value_type;
        value_type total_mass { };
        for (int body = 1; body < context.body_count(); ++body) {
            total_mass += context.inertia(body).mass;
        }
        const value_type inverse
            = safe_inverse_mass<value_type, typename Context::scalar_type>(total_mass);

        if constexpr (WithAcceleration) {
            if (acc_bar != nullptr) {
                const Vec3<value_type> scaled { context.load_vector_entry(acc_bar, 0) * inverse,
                    context.load_vector_entry(acc_bar, 1) * inverse,
                    context.load_vector_entry(acc_bar, 2) * inverse };
                world_momentum_rate(context);
                const auto twist = translation_twist(scaled);
                for (int body = 0; body < context.body_count(); ++body) {
                    const int parent = context.parent(body);
                    context.velocity_cotangent(body) = SpatialForce<value_type> { };
                    context.acceleration_cotangent(body) = SpatialForce<value_type> { };
                    const auto pushed = context.xup(body).apply_motion(
                        parent >= 0 ? context.force_cotangent(parent) : twist);
                    if (parent >= 0) {
                        add_transport_cotangent(
                            context, body, pushed, context.force(body), context.q_bar_output);
                    }
                    context.force_cotangent(body) = pushed;
                }
                reverse_initialize_rnea_forces(context);
                reverse_forward_accelerations(context);
                reverse_forward_velocities(context);
            }
        }
        if constexpr (WithVelocity) {
            if (vel_bar != nullptr) {
                const Vec3<value_type> scaled { context.load_vector_entry(vel_bar, 0) * inverse,
                    context.load_vector_entry(vel_bar, 1) * inverse,
                    context.load_vector_entry(vel_bar, 2) * inverse };
                add_world_momentum_cotangent(context, context.v_input, translation_twist(scaled),
                    context.q_bar_output, context.v_bar_output);
            }
        }
        if (com_bar != nullptr) {
            const Vec3<value_type> scaled { context.load_vector_entry(com_bar, 0) * inverse,
                context.load_vector_entry(com_bar, 1) * inverse,
                context.load_vector_entry(com_bar, 2) * inverse };
            add_world_translation_transpose(context, scaled, context.q_bar_output);
        }
    }

    // q_bar must be zero-initialized.
    template <class Context>
    ARTICULUS_HD void center_of_mass_jacobian_vjp(
        Context& context, const typename Context::scalar_type* jacobian_bar)
    {
        using value_type = typename Context::value_type;
        value_type total { };
        for (int body = 0; body < context.body_count(); ++body) {
            total += com_jacobian_seed(context, body);
            const int parent = context.parent(body);
            Vec3<value_type> gathered { };
            if (parent >= 0) {
                gathered = context.acceleration(parent).angular;
            }
            const auto to_world = context.minv_world_transform(body).E.transpose();
            const value_type weight = context.jacobian_weight(body);
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                gathered += (context.load_frame_vector(
                                 jacobian_bar, context.jacobian_coordinate(body, column))
                    * weight)
                                .cross(to_world * context.joint_subspace(body, column).angular);
            }
            context.acceleration(body) = SpatialMotion<value_type> { gathered, { } };
        }
        const value_type inverse
            = safe_inverse_mass<value_type, typename Context::scalar_type>(total);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const value_type mass = context.force(body).torque.x;
            const auto moment = context.force(body).force;
            const auto& to_body = context.minv_world_transform(body).E;
            const auto to_world = to_body.transpose();
            const int parent = context.parent(body);
            Vec3<value_type> above { };
            if (parent >= 0) {
                above = context.acceleration(parent).angular;
            }
            auto below = context.acceleration(body).linear;
            const value_type weight = context.jacobian_weight(body);
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto S = context.joint_subspace(body, column);
                const auto J = (to_world * (S.linear * mass + S.angular.cross(moment))) * inverse;
                context.accumulate_q_bar(body, column, J.dot(above));
                below += J.cross(context.load_frame_vector(
                                     jacobian_bar, context.jacobian_coordinate(body, column))
                    * weight);
            }
            const auto below_in_body = to_body * below;
            for (int column = 0; column < dimension; ++column) {
                context.accumulate_q_bar(
                    body, column, context.joint_subspace(body, column).angular.dot(below_in_body));
            }
            if (parent >= 0) {
                const auto pose = context.xup(body).to_pose();
                context.acceleration(parent).linear += below;
                context.force(parent).torque.x = context.force(parent).torque.x + mass;
                context.force(parent).force += pose.rotation.act(moment) + pose.translation * mass;
            }
        }
    }

} // namespace articulus::detail::algorithm_core
