#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>

// The dense derivatives of the contact wrenches: the rotation of the forces given in world
// coordinates (core/contacts_jvp.hpp) adds d tau_j / d q_k += J_f,j . (J_f,k x* lambda_f), J_f the
// frame's local Jacobian (its angular rows alone for LocalWorldAligned).
namespace articulus::detail::algorithm_core
{
    // d tau / d q += the rotation of the world-fixed contact forces, in the world-frame scratch of
    // rnea_derivatives (world_subspace(), ancestor columns, minv_world_transform()).
    template <class Context> ARTICULUS_HD void add_contact_rotation_derivatives(Context& context)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        if (context.contact_forces == nullptr || !set.has_world_coordinates()) {
            return;
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const ReferenceFrame coordinates = set.coordinates(contact);
            if (coordinates == ReferenceFrame::Local) {
                continue;
            }
            const int body = set.body[contact];
            const auto X = contact_frame_from_world(context, contact);
            const auto wrench = contact_frame_wrench(
                context, contact, contact_values(context, context.contact_forces, contact));
            const int begin = context.ancestor_column_begin(body);
            const int end = context.ancestor_column_end(body);
            for (int column = begin; column < end; ++column) {
                const int k = context.ancestor_column(column);
                SpatialMotion<value_type> J_k = X.apply_motion(context.world_subspace(k));
                if (coordinates == ReferenceFrame::LocalWorldAligned) {
                    J_k.linear = Vec3<value_type> { };
                }
                const auto turned = cross_force(J_k, wrench);
                for (int row = begin; row < end; ++row) {
                    const int j = context.ancestor_column(row);
                    context.add_dtau_dq_entry(
                        j, k, motion_force_dot(X.apply_motion(context.world_subspace(j)), turned));
                }
            }
        }
    }

    template <class Context> ARTICULUS_HD void contact_derivatives_hook(Context& context)
    {
        if constexpr (context_has_contacts<Context>::value) {
            if (context.contact_set != nullptr) {
                add_contact_rotation_derivatives(context);
            }
        }
    }

} // namespace articulus::detail::algorithm_core
