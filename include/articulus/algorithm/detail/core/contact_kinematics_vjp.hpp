#pragma once

#include <articulus/algorithm/detail/core/contact_kinematics.hpp>
#include <articulus/algorithm/detail/core/contacts_vjp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

// The cotangents of J_c^T lambda and of the contact accelerations (core/contact_kinematics.hpp).
// The adjoint of J_c^T lambda broadcasts Fbar_i = S_i ybar_i + X_i Fbar_p from the root, whose
// transfer adds -S_c . ((X_c Fbar_p) x* F_c) to q_bar, and Fbar_b is the cotangent of each body's
// contact wrench. The accelerations' adjoints seed the cotangents of the bodies' velocities and
// accelerations, which rnea_vjp's reverse passes take to q_bar, v_bar and a_bar.
namespace articulus::detail::algorithm_core
{

    // y += J_c^T lambda; q_bar += and contact_force_cotangents = the gradients of y_bar . y.
    template <class Context>
    ARTICULUS_HD void contact_jacobian_transpose_matvec_vjp(Context& context,
        const typename Context::scalar_type* y_bar, typename Context::scalar_type* y)
    {
        using value_type = typename Context::value_type;
        contact_jacobian_transpose_matvec(context, y);
        // contact_wrench() now holds the subtree sums F_i.
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            SpatialMotion<value_type> F_bar = input_motion(context, body, y_bar);
            if (parent >= 0) {
                const auto pushed = context.xup(body).apply_motion(context.contact_motion(parent));
                if (context.q_bar_output != nullptr || wants_placement_cotangents_hook(context)) {
                    add_transport_cotangent(
                        context, body, pushed, context.contact_wrench(body), context.q_bar_output);
                }
                F_bar += pushed;
            }
            context.contact_motion(body) = F_bar;
        }
        finish_contact_cotangents(context);
    }

    // The cotangents of the bodies' velocities and accelerations, and in contact_tangent() of
    // their pose tangents, of r_bar . r, after contact_acceleration().
    template <class Context>
    ARTICULUS_HD void seed_contact_acceleration_cotangents(
        Context& context, const typename Context::scalar_type* r_bar)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        using force = SpatialForce<value_type>;
        const auto& set = *context.contact_set;
        for (int body = 0; body < context.body_count(); ++body) {
            context.contact_tangent(body) = force { };
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            const auto V = X.apply_motion(context.velocity(body));
            const auto A = X.apply_motion(context.acceleration(body));
            const Vec3<value_type> c = A.linear + V.angular.cross(V.linear);
            const motion given = load_contact_motion(context, r_bar, contact);
            const ReferenceFrame coordinates = set.coordinates(contact);
            force A_bar { }, V_bar { }, t_bar { };
            Vec3<value_type> c_bar { };
            if (coordinates == ReferenceFrame::Local) {
                if (set.is_point(contact)) {
                    c_bar = given.linear;
                } else {
                    A_bar = as_force(given);
                }
            } else {
                const auto W = contact_frame_from_world(context, contact);
                if (set.is_point(contact) || coordinates == ReferenceFrame::LocalWorldAligned) {
                    c_bar = W.E * given.linear;
                    t_bar.torque = c.cross(c_bar);
                    if (!set.is_point(contact)) {
                        const Vec3<value_type> angular_bar = W.E * given.angular;
                        A_bar.torque = angular_bar;
                        t_bar.torque += A.angular.cross(angular_bar);
                    }
                } else {
                    const force moved = force_to_child(W, as_force(given));
                    A_bar = moved;
                    t_bar = cross_force(A, moved);
                }
            }
            // c = A_lin + w x v.
            A_bar.force += c_bar;
            V_bar.torque += V.linear.cross(c_bar);
            V_bar.force += c_bar.cross(V.angular);
            context.acceleration_cotangent(body) += X.apply_force_to_parent(A_bar);
            context.velocity_cotangent(body) += X.apply_force_to_parent(V_bar);
            context.contact_tangent(body) += X.apply_force_to_parent(t_bar);
        }
    }

    // q_bar, v_bar, a_bar from the seeded cotangents; the pose cotangents are reduced when `pose`.
    template <class Context>
    ARTICULUS_HD void finish_contact_acceleration_vjp(Context& context, bool pose)
    {
        reverse_forward_accelerations(context);
        reverse_forward_velocities(context);
        if (pose && (context.q_bar_output != nullptr || wants_placement_cotangents_hook(context))) {
            reduce_contact_pose_cotangents(context);
        }
    }

    // r, and q_bar, v_bar, a_bar += the gradients of r_bar . r. Uses rnea_vjp's cotangent arrays,
    // which must start at zero, and contact_tangent() as scratch.
    template <class Context>
    ARTICULUS_HD void contact_acceleration_vjp(Context& context,
        const typename Context::scalar_type* r_bar, typename Context::scalar_type* r)
    {
        contact_acceleration(context, r);
        seed_contact_acceleration_cotangents(context, r_bar);
        finish_contact_acceleration_vjp(context, context.contact_set->has_world_coordinates());
    }

} // namespace articulus::detail::algorithm_core
