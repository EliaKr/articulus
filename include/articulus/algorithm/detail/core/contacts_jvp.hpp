#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>
#include <articulus/algorithm/detail/core/parameter_hooks.hpp>

// The tangents of the contact wrenches (core/contacts.hpp). A force given in world coordinates is
// fixed in the world, so as its body turns with the twist t_b = J_b dq of its own frame it changes
// relative to it, with t_f = X_f t_b the frame's:
//
//   LocalWorldAligned:  d lambda_f = -(w_f, 0) x* lambda_f      World:  d lambda_f = -t_f x*
//   lambda_f
namespace articulus::detail::algorithm_core
{

    // contact_motion() = each body's tangent twist along dq.
    template <class Context> ARTICULUS_HD void contact_pose_tangents(Context& context)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.contact_motion(body)
                = (parent >= 0 ? context.xup(body).apply_motion(context.contact_motion(parent))
                               : SpatialMotion<value_type> { })
                + transport_motion_tangent(context, body);
        }
    }

    // contact_tangent() of every body along the context's dq and contact_force_tangents.
    // contact_motion() holds each body's tangent twist t_b.
    template <class Context> ARTICULUS_HD void prepare_contact_tangents(Context& context)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            context.contact_tangent(body) = SpatialForce<value_type> { };
        }
        const auto& set = *context.contact_set;
        const bool turning = context.contact_forces != nullptr && set.has_world_coordinates();
        if (turning) {
            contact_world_transforms(context);
            contact_pose_tangents(context);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            SpatialForce<value_type> tangent { };
            if (context.contact_force_tangents != nullptr) {
                tangent = contact_frame_wrench(context, contact,
                    contact_values(context, context.contact_force_tangents, contact));
            }
            const ReferenceFrame coordinates = set.coordinates(contact);
            if (turning && coordinates != ReferenceFrame::Local) {
                const auto wrench = contact_frame_wrench(
                    context, contact, contact_values(context, context.contact_forces, contact));
                SpatialMotion<value_type> twist
                    = X.apply_motion(context.contact_motion(set.body[contact]));
                if (coordinates == ReferenceFrame::LocalWorldAligned) {
                    twist.linear = Vec3<value_type> { };
                }
                tangent = force_difference(tangent, cross_force(twist, wrench));
            }
            context.contact_tangent(set.body[contact]) += X.apply_force_to_parent(tangent);
        }
    }

    template <class Context> ARTICULUS_HD void contact_tangents_hook(Context& context)
    {
        if constexpr (context_has_contacts<Context>::value) {
            if (context.contact_set != nullptr) {
                prepare_contact_tangents(context);
            }
        }
    }

} // namespace articulus::detail::algorithm_core
