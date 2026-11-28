#pragma once

// clang-format off
/**
 * @file contacts_jvp.hpp
 * @brief Tangents of @f$J_c^{\mathsf T}\lambda@f$ and of the contact accelerations along @f$(\delta q,\delta v,\delta a)@f$ and @f$\delta\lambda@f$.
 *
 * @guide{math,Section "Contacts"}
 */
// clang-format on

#include <articulus/algorithm/contacts.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics_jvp.hpp>

#include <algorithm>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$y=J_c^{\mathsf T}\lambda@f$ and its tangent along @f$\delta q@f$ and `contacts.tangents`.
     */
    // clang-format on
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* dq, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, dq, y, dy);
        std::fill(y, y + model.nv, T(0));
        std::fill(dy, dy + model.nv, T(0));
        detail::contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr),
            static_cast<VjpWorkspace<T>*>(nullptr), contacts, q, [&](auto& context) {
                context.dq_input = dq;
                detail::algorithm_core::contact_jacobian_transpose_matvec_jvp(context, y, dy);
            });
    }

    /** @overload */
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* dq, T* y, T* dy)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_jacobian_transpose_matvec_jvp(model.view(), workspace, contacts, q, dq, y, dy);
    }

    // clang-format off
    /** @brief @f$r@f$ and its tangent @f$\delta r@f$ along @f$(\delta q,\delta v,\delta a)@f$. */
    // clang-format on
    template <class T>
    void contact_acceleration_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* a,
        const T* dq, const T* dv, const T* da, T* r, T* dr)
    {
        detail::require_coordinate_arrays(model, v, a, dq, dv, da);
        detail::contact_run(model, workspace, &jvp, static_cast<VjpWorkspace<T>*>(nullptr),
            ContactForces<T> { &set }, q, [&](auto& context) {
                context.v_input = v;
                context.a_input = a;
                context.dq_input = dq;
                context.dv_input = dv;
                context.da_input = da;
                detail::algorithm_core::contact_acceleration_jvp(context, r, dr);
            });
    }

    /** @overload */
    template <class T>
    void contact_acceleration_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* a,
        const T* dq, const T* dv, const T* da, T* r, T* dr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_acceleration_jvp(model.view(), workspace, jvp, set, q, v, a, dq, dv, da, r, dr);
    }

} // namespace articulus
