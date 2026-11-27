#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>
#include <articulus/algorithm/workspace.hpp>
#include <articulus/detail/validation.hpp>
#include <articulus/model/contacts.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus
{

    // clang-format off
    /**
     * @brief The optional contact input of the dynamics: a set and its forces @f$\lambda@f$, and for the JVPs
     * their tangent, for the VJPs their cotangent.
     *
     * The forces are those the environment applies, so RNEA computes @f$\tau=Ma+h-J_c^{\mathsf T}\lambda@f$ and ABA
     * solves @f$Ma=\tau-h+J_c^{\mathsf T}\lambda@f$. `forces`, `tangents` and `cotangents` each hold
     * `set->force_dimension()` values in the set's order; `cotangents` is overwritten. Contacts add to any body
     * wrenches passed as `external_forces`.
     */
    // clang-format on
    template <class T> struct ContactForces
    {
        const ContactSet<T>* set { nullptr };
        const T* forces { nullptr };
        const T* tangents { nullptr };
        T* cotangents { nullptr };
    };

    namespace detail
    {

        // The view the context points at, alive for the call.
        template <class T> struct AttachedContacts
        {
            ContactSetView<T> view { };
        };

        template <class T>
        void validate_contacts(const ModelView<T>& model, const ContactForces<T>& contacts)
        {
            if (contacts.set == nullptr) {
                throw std::invalid_argument("ContactForces has no contact set");
            }
            if (contacts.set->num_bodies() != model.njoints) {
                throw std::invalid_argument("ContactSet was built for another model");
            }
            const std::size_t dimension = static_cast<std::size_t>(contacts.set->force_dimension());
            require_buffer(contacts.forces, dimension, "contact forces");
        }

        // Points the context at the set, its forces and the workspace's contact scratch.
        template <class Context, class T>
        void attach_contacts(Context& context, Workspace<T>& workspace,
            const ContactForces<T>* contacts, AttachedContacts<T>& attached)
        {
            if (contacts == nullptr || contacts->set == nullptr) {
                return;
            }
            attached.view = contacts->set->view();
            context.contact_set = &attached.view;
            context.contact_forces = contacts->forces;
            context.contact_force_tangents = contacts->tangents;
            context.contact_force_cotangents = contacts->cotangents;
            context.contact_wrench_data = workspace.contact_wrench.data();
            context.contact_tangent_data = workspace.contact_tangent.data();
            context.contact_motion_data = workspace.contact_motion.data();
            if (context.minv_world_transform_data == nullptr) {
                context.minv_world_transform_data = workspace.minv_world_transform_data();
            }
        }

    } // namespace detail

} // namespace articulus
