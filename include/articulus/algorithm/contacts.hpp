#pragma once

// clang-format off
/**
 * @file contacts.hpp
 * @brief The contact Jacobian, its transpose product @f$J_c^{\mathsf T}\lambda@f$, and the contact accelerations
 * @f$J_ca+\dot J_cv@f$; their tangents and cotangents are in `contacts_jvp.hpp` and `contacts_vjp.hpp`.
 *
 * @details
 * The rows of @f$J_c@f$ are those of each contact's frame Jacobian in the contact's coordinates (a point contact
 * keeps the three rows of its point's velocity), in the set's order, so @f$J_c^{\mathsf T}\lambda@f$ is the
 * generalized force of the contact forces and @f$J_cv@f$ their velocities. The contact acceleration is the
 * classical acceleration of a point contact, and the time derivative of a wrench contact's twist, both gravity-free:
 * the residual that the inverse-dynamics formulations set to zero together with
 * @f$Ma+h=\tau+J_c^{\mathsf T}\lambda@f$. It is @f$J_ca+\dot J_cv@f$, except for a point contact in `Local` axes,
 * whose classical acceleration adds @f$\omega\times(J_cv)@f$, which vanishes when the contact is at rest. The dynamics themselves take contacts through `ContactForces`
 * (`rnea`, `aba`, their derivatives, `nonlinear_effects`).
 *
 * @guide{math,Section "Contacts"}
 */
// clang-format on

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics.hpp>
#include <articulus/algorithm/detail/dynamics_products.hpp>

#include <algorithm>
#include <cstddef>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void require_contact_set(const ModelView<T>& model, const ContactSet<T>& set)
        {
            if (set.num_bodies() != model.njoints) {
                throw std::invalid_argument("ContactSet was built for another model");
            }
            for (const Contact& contact : set.contacts()) {
                if (contact.frame < 0 || contact.frame >= model.nframes) {
                    throw std::invalid_argument("ContactSet frame index is out of range for model");
                }
            }
        }

        // `run(context)` with the set attached at q.
        template <class T, class Run>
        void contact_run(const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>* jvp,
            VjpWorkspace<T>* vjp, const ContactForces<T>& contacts, const T* q, Run&& run)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            if (jvp != nullptr) {
                validate_jvp_workspace(model, *jvp);
            }
            if (vjp != nullptr) {
                validate_vjp_workspace(model, *vjp);
            }
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            if (contacts.set == nullptr) {
                throw std::invalid_argument("ContactForces has no contact set");
            }
            require_contact_set(model, *contacts.set);
#endif
            workspace.invalidate_body_state();
            compute_dynamics_kinematics(model, q, workspace);
            const auto go = [&](auto mimic) {
                auto context = dynamics_product_context<decltype(mimic)::value>(
                    model, workspace, jvp, vjp, nullptr);
                AttachedContacts<T> attached;
                attach_contacts(context, workspace, &contacts, attached);
                run(context);
            };
            if (model.nmimic > 0) {
                go(std::true_type { });
            } else {
                go(std::false_type { });
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief The stacked contact Jacobian, `force_dimension() x nv`, column-major as the frame Jacobians:
     * `Jc[column * force_dimension() + row]`.
     * @complexity One walk to the root per row.
     */
    // clang-format on
    template <class T>
    void contact_jacobian(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, T* Jc)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(
            Jc, static_cast<std::size_t>(set.force_dimension()) * model.nv, "Jc output");
#endif
        detail::contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr),
            static_cast<VjpWorkspace<T>*>(nullptr), ContactForces<T> { &set }, q,
            [&](auto& context) {
                std::fill(
                    Jc, Jc + static_cast<std::size_t>(set.force_dimension()) * model.nv, T(0));
                articulus::detail::algorithm_core::contact_jacobian(context, Jc);
            });
    }

    /** @overload */
    template <class T>
    void contact_jacobian(
        const Model<T>& model, Workspace<T>& workspace, const ContactSet<T>& set, const T* q, T* Jc)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_jacobian(model.view(), workspace, set, q, Jc);
    }

    // clang-format off
    /**
     * @brief @f$y=J_c(q)^{\mathsf T}\lambda@f$ for the forces in `contacts`, without forming @f$J_c@f$.
     * @complexity @f$O(N_b)@f$, one pass.
     */
    // clang-format on
    template <class T>
    void contact_jacobian_transpose_matvec(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, T* y)
    {
        detail::require_coordinate_arrays(model, y);
        detail::contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr),
            static_cast<VjpWorkspace<T>*>(nullptr), contacts, q, [&](auto& context) {
                std::fill(y, y + model.nv, T(0));
                detail::algorithm_core::contact_jacobian_transpose_matvec(context, y);
            });
    }

    /** @overload */
    template <class T>
    void contact_jacobian_transpose_matvec(const Model<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, T* y)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_jacobian_transpose_matvec(model.view(), workspace, contacts, q, y);
    }

    // clang-format off
    /**
     * @brief The contact accelerations, `force_dimension()` values in the set's order: the classical acceleration
     * of each point contact, and the time derivative of each wrench contact's twist, in the contact's coordinates,
     * without gravity. This is @f$J_ca+\dot J_cv@f$ but for a point contact in `Local` axes (see the file notes).
     */
    // clang-format on
    template <class T>
    void contact_acceleration(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, T* r)
    {
        detail::require_coordinate_arrays(model, v, a);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(r, static_cast<std::size_t>(set.force_dimension()), "r output");
#endif
        detail::contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr),
            static_cast<VjpWorkspace<T>*>(nullptr), ContactForces<T> { &set }, q,
            [&](auto& context) {
                context.v_input = v;
                context.a_input = a;
                detail::algorithm_core::contact_acceleration(context, r);
            });
    }

    /** @overload */
    template <class T>
    void contact_acceleration(const Model<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, T* r)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_acceleration(model.view(), workspace, set, q, v, a, r);
    }

} // namespace articulus
