#pragma once

#include <articulus/algorithm/detail/core/contact_kinematics.hpp>
#include <articulus/algorithm/detail/core/contacts_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>

// The tangents of J_c^T lambda and of the contact accelerations (core/contact_kinematics.hpp).
// Along dq the transfer of J_c^T lambda changes by X_c^T (s_c x* F_c), and the forces given in
// world coordinates turn as in core/contacts_jvp.hpp. The accelerations' tangents carry the frame's
// tangent twist t_f through E and the transform.
namespace articulus::detail::algorithm_core
{

    // y += J_c^T lambda and dy += its tangent along the context's dq and contact_force_tangents.
    template <class Context>
    ARTICULUS_HD void contact_jacobian_transpose_matvec_jvp(
        Context& context, typename Context::scalar_type* y, typename Context::scalar_type* dy)
    {
        prepare_contact_wrenches(context);
        prepare_contact_tangents(context);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const auto& F = context.contact_wrench(body);
            const auto& dF = context.contact_tangent(body);
            add_column_products(context, body, F, y);
            add_column_products(context, body, dF, dy);
            const int parent = context.parent(body);
            if (parent >= 0) {
                const auto& X = context.xup(body);
                context.contact_wrench(parent) += X.apply_force_to_parent(F);
                context.contact_tangent(parent) += X.apply_force_to_parent(
                    dF + cross_force(transport_motion_tangent(context, body), F));
            }
        }
    }

    // Non-mutating primal/tangent split of contact_jacobian_transpose_matvec_jvp.
    template <class Context>
    ARTICULUS_HD void contact_jacobian_transpose_matvec_primal(
        Context& context, typename Context::scalar_type* y)
    {
        prepare_contact_wrenches(context);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const auto& F = context.contact_wrench(body);
            add_column_products(context, body, F, y);
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.contact_wrench(parent) += context.xup(body).apply_force_to_parent(F);
            }
        }
    }

    template <class Context>
    ARTICULUS_HD void contact_jacobian_transpose_matvec_tangent(
        Context& context, typename Context::scalar_type* dy)
    {
        prepare_contact_tangents(context);
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const auto& F = context.contact_wrench(body);
            const auto& dF = context.contact_tangent(body);
            add_column_products(context, body, dF, dy);
            const int parent = context.parent(body);
            if (parent >= 0) {
                const auto& X = context.xup(body);
                context.contact_tangent(parent) += X.apply_force_to_parent(
                    dF + cross_force(transport_motion_tangent(context, body), F));
            }
        }
    }

    // dr along the context's dq, dv and da, assuming velocity(), gravity-free acceleration(),
    // tangent_velocity() and gravity-free tangent_acceleration() are already populated (and, with
    // world coordinates, contact_world_transforms).
    template <class Context>
    ARTICULUS_HD void contact_acceleration_tangent_from_state(
        Context& context, typename Context::scalar_type* dr)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_pose_tangents(context);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            const auto V = X.apply_motion(context.velocity(body));
            const auto A = X.apply_motion(context.acceleration(body));
            const auto dV = X.apply_motion(context.tangent_velocity(body));
            const auto dA = X.apply_motion(context.tangent_acceleration(body));
            const Vec3<value_type> c = A.linear + V.angular.cross(V.linear);
            const Vec3<value_type> dc
                = dA.linear + dV.angular.cross(V.linear) + V.angular.cross(dV.linear);
            const ReferenceFrame coordinates = set.coordinates(contact);
            SpatialMotion<value_type> value { };
            if (coordinates == ReferenceFrame::Local) {
                value = set.is_point(contact) ? SpatialMotion<value_type> { { }, dc } : dA;
            } else {
                const auto W = contact_frame_from_world(context, contact);
                const auto t = X.apply_motion(context.contact_motion(body));
                const auto Et = W.E.transpose();
                if (set.is_point(contact)) {
                    value = { { }, Et * (dc + t.angular.cross(c)) };
                } else if (coordinates == ReferenceFrame::LocalWorldAligned) {
                    value = { Et * (dA.angular + t.angular.cross(A.angular)),
                        Et * (dc + t.angular.cross(c)) };
                } else {
                    value = W.apply_motion_to_parent(dA + cross_motion(t, A));
                }
            }
            store_contact_motion(context, dr, contact, value);
        }
    }

    // Variant where context.acceleration(body) still includes the transported linear gravity
    // stored in context.tangent_force(body).force (so primal acceleration() and c() stay
    // immutable across multiple tangents), while context.tangent_acceleration(body) is already
    // gravity-free.
    template <class Context>
    ARTICULUS_HD void contact_acceleration_tangent_from_gravity_state(
        Context& context, typename Context::scalar_type* dr)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_pose_tangents(context);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            auto body_acc = context.acceleration(body);
            body_acc.linear -= context.tangent_force(body).force;
            const auto V = X.apply_motion(context.velocity(body));
            const auto A = X.apply_motion(body_acc);
            const auto dV = X.apply_motion(context.tangent_velocity(body));
            const auto dA = X.apply_motion(context.tangent_acceleration(body));
            const Vec3<value_type> c = A.linear + V.angular.cross(V.linear);
            const Vec3<value_type> dc
                = dA.linear + dV.angular.cross(V.linear) + V.angular.cross(dV.linear);
            const ReferenceFrame coordinates = set.coordinates(contact);
            SpatialMotion<value_type> value { };
            if (coordinates == ReferenceFrame::Local) {
                value = set.is_point(contact) ? SpatialMotion<value_type> { { }, dc } : dA;
            } else {
                const auto W = contact_frame_from_world(context, contact);
                const auto t = X.apply_motion(context.contact_motion(body));
                const auto Et = W.E.transpose();
                if (set.is_point(contact)) {
                    value = { { }, Et * (dc + t.angular.cross(c)) };
                } else if (coordinates == ReferenceFrame::LocalWorldAligned) {
                    value = { Et * (dA.angular + t.angular.cross(A.angular)),
                        Et * (dc + t.angular.cross(c)) };
                } else {
                    value = W.apply_motion_to_parent(dA + cross_motion(t, A));
                }
            }
            store_contact_motion(context, dr, contact, value);
        }
    }

    // dr along the context's dq, dv and da, after the gravity-free primal passes (and, with world
    // coordinates, contact_world_transforms).
    template <class Context>
    ARTICULUS_HD void contact_acceleration_tangent(
        Context& context, typename Context::scalar_type* dr)
    {
        forward_velocities_jvp(context);
        forward_accelerations_jvp(context);
        contact_acceleration_tangent_from_state(context, dr);
    }

    // r and dr along the context's dq, dv and da.
    template <class Context>
    ARTICULUS_HD void contact_acceleration_jvp(
        Context& context, typename Context::scalar_type* r, typename Context::scalar_type* dr)
    {
        using value_type = typename Context::value_type;
        forward_velocities(context);
        forward_accelerations(context, SpatialMotion<value_type> { });
        contact_accelerations(context, r);
        contact_acceleration_tangent(context, dr);
    }

} // namespace articulus::detail::algorithm_core
