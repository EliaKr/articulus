#pragma once

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus::simd::detail
{

    // The set's arrays for the cores, or an empty view without contacts.
    template <class T> ContactSetView<T> contact_view(const ContactForces<T>* contacts)
    {
        return contacts != nullptr && contacts->set != nullptr ? contacts->set->view()
                                                               : ContactSetView<T> { };
    }

    // The set belongs to the model, and each force array holds the whole batch.
    template <class T, int Width>
    void validate_contacts(const Model<T>& model, const Workspace<T, Width>& workspace,
        const ContactForces<T>* contacts)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (contacts == nullptr || contacts->set == nullptr) {
            return;
        }
        if (contacts->set->num_bodies() != model.num_bodies()) {
            throw std::invalid_argument("ContactSet was built for another model");
        }
        const std::size_t size = static_cast<std::size_t>(workspace.batch_size())
            * static_cast<std::size_t>(contacts->set->force_dimension());
        articulus::detail::require_buffer(contacts->forces, size, "contact forces");
#else
        (void)model;
        (void)workspace;
        (void)contacts;
#endif
    }

    // Points one pack's context at the set and the batch's force arrays, in the call's layout.
    template <ArrayLayout Layout, class Context, class T>
    void attach_contacts(
        Context& context, const ContactForces<T>* contacts, const ContactSetView<T>& view)
    {
        if (contacts == nullptr || contacts->set == nullptr) {
            return;
        }
        context.contact_set = &view;
        context.contact_forces = contacts->forces;
        context.contact_force_tangents = contacts->tangents;
        context.contact_force_cotangents = contacts->cotangents;
        context.contact_robot_major = Layout == ArrayLayout::robot_major;
    }

} // namespace articulus::simd::detail
