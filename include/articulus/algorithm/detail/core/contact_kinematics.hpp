#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>

// The contact Jacobian's transpose product and the contact accelerations.
//
// J_c^T lambda is the reduction of the contacts' body wrenches, y_k = S_k . F_b(k) with
// F_i = f_i + sum_c X_c^T F_c.
//
// The accelerations r = J_c a + dJ_c v are, with V and A the frame's local velocity and
// gravity-free spatial acceleration and E its world-to-frame rotation:
//
//   point, Local:   c = A_lin + w x v      point, world axes:   E^T c
//   wrench, Local:  A                      LocalWorldAligned:   (E^T A_ang, E^T c)
//   World:          A moved to the world origin
//
// the classical acceleration of a point contact, and the time derivative of a wrench contact's
// twist in its coordinates.
namespace articulus::detail::algorithm_core
{

    // y += J_c^T lambda. contact_wrench() is consumed.
    template <class Context>
    ARTICULUS_HD void contact_jacobian_transpose_matvec(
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

    // Jc += the stacked contact Jacobian, through the context's add_contact_jacobian_entry. Row r
    // of Jc is (J_c^T e_r)^T: the reduction of the body wrench of a unit force along r.
    template <class Context>
    ARTICULUS_HD void contact_jacobian(Context& context, typename Context::scalar_type* Jc)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_world_transforms(context);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            for (int row = 0; row < set.dimension(contact); ++row) {
                SpatialForce<value_type> given { };
                if (set.is_point(contact)) {
                    given.force[row] = value_type(1);
                } else if (row < 3) {
                    given.torque[row] = value_type(1);
                } else {
                    given.force[row - 3] = value_type(1);
                }
                SpatialForce<value_type> F
                    = X.apply_force_to_parent(contact_frame_wrench(context, contact, given));
                for (int body = set.body[contact]; body >= 0; body = context.parent(body)) {
                    for (int column = 0; column < context.vjp_dimension(body); ++column) {
                        context.add_contact_jacobian_entry(Jc, set.offset[contact] + row, body,
                            column, motion_force_dot(context.joint_subspace(body, column), F));
                    }
                    F = context.xup(body).apply_force_to_parent(F);
                }
            }
        }
    }

    // The frame's velocity, acceleration, and with world coordinates its transform from the world.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> contact_classical(
        const SpatialMotion<typename Context::value_type>& velocity,
        const SpatialMotion<typename Context::value_type>& acceleration)
    {
        return { Vec3<typename Context::value_type> { },
            acceleration.linear + velocity.angular.cross(velocity.linear) };
    }

    template <class Context>
    ARTICULUS_HD void store_contact_motion(Context& context, typename Context::scalar_type* output,
        int contact, const SpatialMotion<typename Context::value_type>& value)
    {
        const auto& set = *context.contact_set;
        const int offset = set.offset[contact];
        if (set.is_point(contact)) {
            for (int entry = 0; entry < 3; ++entry) {
                context.store_contact_value(output, offset + entry, value.linear[entry]);
            }
            return;
        }
        for (int entry = 0; entry < 3; ++entry) {
            context.store_contact_value(output, offset + entry, value.angular[entry]);
            context.store_contact_value(output, offset + 3 + entry, value.linear[entry]);
        }
    }

    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> load_contact_motion(
        Context& context, const typename Context::scalar_type* input, int contact)
    {
        const auto wrench = contact_values(context, input, contact);
        return { wrench.torque, wrench.force };
    }

    // The contact acceleration from the frame's V and A.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> contact_acceleration_value(
        Context& context, int contact, const SpatialMotion<typename Context::value_type>& V,
        const SpatialMotion<typename Context::value_type>& A)
    {
        const auto& set = *context.contact_set;
        const auto c = contact_classical<Context>(V, A).linear;
        const ReferenceFrame coordinates = set.coordinates(contact);
        if (set.is_point(contact)) {
            if (coordinates == ReferenceFrame::Local) {
                return { { }, c };
            }
            const auto Et = contact_frame_from_world(context, contact).E.transpose();
            return { { }, Et * c };
        }
        switch (coordinates) {
        case ReferenceFrame::Local:
            return A;
        case ReferenceFrame::LocalWorldAligned: {
            const auto Et = contact_frame_from_world(context, contact).E.transpose();
            return { Et * A.angular, Et * c };
        }
        default:
            return contact_frame_from_world(context, contact).apply_motion_to_parent(A);
        }
    }

    // r of every contact from velocity() and acceleration() (gravity-free) of the bodies.
    template <class Context>
    ARTICULUS_HD void contact_accelerations(Context& context, typename Context::scalar_type* r)
    {
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_world_transforms(context);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            const auto V = X.apply_motion(context.velocity(body));
            const auto A = X.apply_motion(context.acceleration(body));
            store_contact_motion(
                context, r, contact, contact_acceleration_value(context, contact, V, A));
        }
    }

    template <class Context>
    ARTICULUS_HD void contact_acceleration(Context& context, typename Context::scalar_type* r)
    {
        using value_type = typename Context::value_type;
        forward_velocities(context);
        forward_accelerations(context, SpatialMotion<value_type> { });
        contact_accelerations(context, r);
    }

} // namespace articulus::detail::algorithm_core
