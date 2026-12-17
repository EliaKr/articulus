#pragma once

#include <articulus/algorithm/detail/core/product_support.hpp>
#include <articulus/model/contacts.hpp>

#include <type_traits>
#include <utility>

// Contacts as external wrenches. Each contact's force lambda is first written as a wrench in its
// frame's axes about the frame origin,
//
//   Local:              lambda_f = lambda
//   LocalWorldAligned:  lambda_f = (E n, E f)              E = the frame's world-to-frame rotation
//   World:              lambda_f = (E (n - r x f), E f)    r = the frame origin in the world
//
// (a point force is (0, f)), then moved to its body, f_b += X_f^T lambda_f, and the body wrenches
// enter the dynamics as external forces. A Local force is fixed in its body, as external forces
// are; the others are fixed in the world and turn relative to it (core/contacts_jvp.hpp).
//
// The context carries the set and the forces (contact_set, contact_forces, ...), the per-body
// scratch contact_wrench(), contact_tangent() and contact_motion(), and minv_world_transform().
namespace articulus::detail::algorithm_core
{

    // A child-frame wrench from a parent-frame one: the inverse of apply_force_to_parent.
    template <class T>
    ARTICULUS_HD SpatialForce<T> force_to_child(
        const SpatialTransform<T>& X, const SpatialForce<T>& parent_force)
    {
        return { X.E * (parent_force.torque - X.r.cross(parent_force.force)),
            X.E * parent_force.force };
    }

    // The frame's transform from its body, in the context's value type.
    template <class Context>
    ARTICULUS_HD SpatialTransform<typename Context::value_type> contact_placement(
        Context& context, int contact)
    {
        const auto& X = context.contact_set->placement[contact];
        using value_type = typename Context::value_type;
        SpatialTransform<value_type> result;
        for (int i = 0; i < 9; ++i) {
            result.E.v[i] = value_type(X.E.v[i]);
        }
        result.r = { value_type(X.r.x), value_type(X.r.y), value_type(X.r.z) };
        return result;
    }

    // The frame's transform from the world.
    template <class Context>
    ARTICULUS_HD SpatialTransform<typename Context::value_type> contact_frame_from_world(
        Context& context, int contact)
    {
        const auto& set = *context.contact_set;
        return SpatialTransform<typename Context::value_type>::compose(
            contact_placement(context, contact), context.minv_world_transform(set.body[contact]));
    }

    // The contact's values as given: (0, f) for a point.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> contact_values(
        Context& context, const typename Context::scalar_type* forces, int contact)
    {
        const auto& set = *context.contact_set;
        const int offset = set.offset[contact];
        const auto value = [&](int entry) { return context.contact_value(forces, offset + entry); };
        if (set.is_point(contact)) {
            return { { }, { value(0), value(1), value(2) } };
        }
        return { { value(0), value(1), value(2) }, { value(3), value(4), value(5) } };
    }

    // lambda_f from the given values.
    template <class Context>
    ARTICULUS_HD SpatialForce<typename Context::value_type> contact_frame_wrench(
        Context& context, int contact, const SpatialForce<typename Context::value_type>& given)
    {
        switch (context.contact_set->coordinates(contact)) {
        case ReferenceFrame::Local:
            return given;
        case ReferenceFrame::LocalWorldAligned: {
            const auto X = contact_frame_from_world(context, contact);
            return { X.E * given.torque, X.E * given.force };
        }
        default:
            return force_to_child(contact_frame_from_world(context, contact), given);
        }
    }

    // minv_world_transform() of every body, from the joint transforms.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void contact_world_transforms(Context& context, const Exec& exec = { })
    {
        exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int parent = context.parent(body);
            context.minv_world_transform(body) = parent < 0
                ? context.xup(body)
                : SpatialTransform<typename Context::value_type>::compose(
                      context.xup(body), context.minv_world_transform(parent));
        });
    }

    // contact_wrench() of every body, the sum of its contacts' wrenches.
    template <class Context> ARTICULUS_HD void prepare_contact_wrenches(Context& context)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            context.contact_wrench(body) = SpatialForce<value_type> { };
        }
        if (context.contact_forces == nullptr) {
            return;
        }
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_world_transforms(context);
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto frame_wrench = contact_frame_wrench(
                context, contact, contact_values(context, context.contact_forces, contact));
            context.contact_wrench(set.body[contact])
                += contact_placement(context, contact).apply_force_to_parent(frame_wrench);
        }
    }

    // Contexts that carry contacts (a `contact_set` member).
    template <class Context, class = void> struct context_has_contacts : std::false_type
    {
    };

    template <class Context>
    struct context_has_contacts<Context,
        std::void_t<decltype(std::declval<const Context&>().contact_set)>> : std::true_type
    {
    };

    // The hooks the dynamics call: no-ops for a context without contacts, or with none attached.
    template <class Context> ARTICULUS_HD bool contacts_attached(const Context& context)
    {
        if constexpr (context_has_contacts<Context>::value) {
            return context.contact_set != nullptr;
        } else {
            return false;
        }
    }

    template <class Context> ARTICULUS_HD void contact_wrenches_hook(Context& context)
    {
        if constexpr (context_has_contacts<Context>::value) {
            if (context.contact_set != nullptr) {
                prepare_contact_wrenches(context);
            }
        }
    }

} // namespace articulus::detail::algorithm_core
