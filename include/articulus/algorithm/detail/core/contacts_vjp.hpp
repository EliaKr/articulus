#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>
#include <articulus/algorithm/detail/core/parameter_hooks.hpp>

// The cotangents of the contact forces (core/contacts.hpp). lambda_bar comes from the cotangent of
// the body wrench, m_b = -force_cotangent(b) (f_i = ... - f_ext), through lambda_bar_f = X_f m_b
// and the adjoint of the coordinates. The rotation of the forces given in world coordinates
// (core/contacts_jvp.hpp) adds t_f . g_f with g_f = lambda_bar_f x* lambda_f (its torque alone for
// LocalWorldAligned), reduced to q_bar as J_b^T X_f^T g_f.
namespace articulus::detail::algorithm_core
{

    // q_bar += J_b^T w_b for the per-body force cotangents w_b in contact_tangent(), consumed.
    template <class Context> ARTICULUS_HD void reduce_contact_pose_cotangents(Context& context)
    {
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const auto& w = context.contact_tangent(body);
            if (context.q_bar_output != nullptr) {
                add_column_products(context, body, w, context.q_bar_output);
            }
            accumulate_placement_cotangent_hook(context, body, w);
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.contact_tangent(parent) += context.xup(body).apply_force_to_parent(w);
            }
        }
    }

    // contact_force_cotangents and q_bar from contact_motion() = the cotangent of each body's
    // external wrench, as reverse_initialize_rnea_forces left it. contact_tangent() is scratch.
    template <class Context> ARTICULUS_HD void finish_contact_cotangents(Context& context)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        const bool turning = context.contact_forces != nullptr && set.has_world_coordinates()
            && (context.q_bar_output != nullptr || wants_placement_cotangents_hook(context));
        if (set.has_world_coordinates()) {
            contact_world_transforms(context);
        }
        for (int body = 0; body < context.body_count(); ++body) {
            context.contact_tangent(body) = SpatialForce<value_type> { };
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const auto frame_bar = X.apply_motion(context.contact_motion(set.body[contact]));
            const ReferenceFrame coordinates = set.coordinates(contact);
            SpatialMotion<value_type> given_bar = frame_bar;
            if (coordinates == ReferenceFrame::LocalWorldAligned) {
                const Mat3<value_type> Et
                    = contact_frame_from_world(context, contact).E.transpose();
                given_bar = { Et * frame_bar.angular, Et * frame_bar.linear };
            } else if (coordinates == ReferenceFrame::World) {
                given_bar
                    = contact_frame_from_world(context, contact).apply_motion_to_parent(frame_bar);
            }
            if (context.contact_force_cotangents != nullptr) {
                const int offset = set.offset[contact];
                if (set.is_point(contact)) {
                    for (int entry = 0; entry < 3; ++entry) {
                        context.store_contact_value(context.contact_force_cotangents,
                            offset + entry, given_bar.linear[entry]);
                    }
                } else {
                    for (int entry = 0; entry < 3; ++entry) {
                        context.store_contact_value(context.contact_force_cotangents,
                            offset + entry, given_bar.angular[entry]);
                        context.store_contact_value(context.contact_force_cotangents,
                            offset + 3 + entry, given_bar.linear[entry]);
                    }
                }
            }
            if (turning && coordinates != ReferenceFrame::Local) {
                const auto wrench = contact_frame_wrench(
                    context, contact, contact_values(context, context.contact_forces, contact));
                SpatialForce<value_type> g = cross_force(frame_bar, wrench);
                if (coordinates == ReferenceFrame::LocalWorldAligned) {
                    g.force = Vec3<value_type> { };
                }
                context.contact_tangent(set.body[contact]) += X.apply_force_to_parent(g);
            }
        }
        if (turning) {
            reduce_contact_pose_cotangents(context);
        }
    }

    template <class Context>
    ARTICULUS_HD void contact_cotangent_hook(
        Context& context, int body, const SpatialMotion<typename Context::value_type>& force_bar)
    {
        if constexpr (context_has_contacts<Context>::value) {
            if (context.contact_set != nullptr) {
                context.contact_motion(body) = -force_bar;
            }
        }
    }

    template <class Context> ARTICULUS_HD void contact_cotangents_hook(Context& context)
    {
        if constexpr (context_has_contacts<Context>::value) {
            if (context.contact_set != nullptr) {
                finish_contact_cotangents(context);
            }
        }
    }

    // lambda_bar of ABA is that of RNEA negated, as its q_bar and v_bar are: d a / d lambda =
    // -M^-1 d tau / d lambda.
    template <class Context> ARTICULUS_HD void negate_contact_cotangents(Context& context)
    {
        if constexpr (context_has_contacts<Context>::value) {
            if (context.contact_set == nullptr || context.contact_force_cotangents == nullptr) {
                return;
            }
            for (int entry = 0; entry < context.contact_set->force_dimension; ++entry) {
                context.store_contact_value(context.contact_force_cotangents, entry,
                    -context.contact_value(context.contact_force_cotangents, entry));
            }
        }
    }

} // namespace articulus::detail::algorithm_core
