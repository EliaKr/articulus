#pragma once

// clang-format off
/**
 * @file contacts_vjp.hpp
 * @brief Cotangents of @f$J_c^{\mathsf T}\lambda@f$ and of the contact accelerations.
 *
 * @guide{math,Section "Contacts"}
 */
// clang-format on

#include <articulus/algorithm/contacts.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics_vjp.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>

#include <algorithm>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void contact_jacobian_transpose_matvec_vjp_impl(const ModelView<T>& model,
            Workspace<T>& workspace, const ContactForces<T>& contacts, const T* q, const T* y_bar,
            T* y, T* q_bar, ParameterCotangents<T>* param_cotangents, bool zero_parameters)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_coordinate_arrays(model, y_bar, y);
            if (q_bar != nullptr) {
                require_buffer(q_bar, static_cast<std::size_t>(model.nv), "q_bar");
            }
            if (param_cotangents != nullptr) {
                validate_parameter_cotangents(model, *param_cotangents, false);
            }
#endif
            std::fill(y, y + model.nv, T(0));
            if (q_bar != nullptr) {
                std::fill(q_bar, q_bar + model.nv, T(0));
            }
            if (param_cotangents != nullptr && zero_parameters) {
                zero_parameter_cotangents(*param_cotangents, model.njoints, model.nv);
            }
            contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr),
                static_cast<VjpWorkspace<T>*>(nullptr), contacts, q, [&](auto& context) {
                    context.q_bar_output = q_bar;
                    context.param_cotangents = param_cotangents;
                    algorithm_core::contact_jacobian_transpose_matvec_vjp(context, y_bar, y);
                });
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief @f$y=J_c^{\mathsf T}\lambda@f$ and the gradients of @f$\bar y^{\mathsf T} y@f$: @f$\bar q@f$ (overwritten),
     * and @f$\bar\lambda=J_c\bar y@f$ into `contacts.cotangents`.
     */
    // clang-format on
    template <class T>
    void contact_jacobian_transpose_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* y_bar, T* y, T* q_bar)
    {
        detail::require_coordinate_arrays(model, y_bar, y, q_bar);
        detail::contact_jacobian_transpose_matvec_vjp_impl(model, workspace, contacts, q, y_bar, y,
            q_bar, static_cast<ParameterCotangents<T>*>(nullptr), true);
    }

    /** @overload */
    template <class T>
    void contact_jacobian_transpose_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* y_bar, T* y, T* q_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_jacobian_transpose_matvec_vjp(
            model.view(), workspace, contacts, q, y_bar, y, q_bar);
    }

    /** @brief With optional placement parameter cotangents. @overload */
    template <class T>
    void contact_jacobian_transpose_matvec_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* y_bar, T* y, T* q_bar,
        ParameterCotangents<T>& param_cotangents)
    {
        detail::contact_jacobian_transpose_matvec_vjp_impl(
            model, workspace, contacts, q, y_bar, y, q_bar, &param_cotangents, true);
    }

    /** @overload */
    template <class T>
    void contact_jacobian_transpose_matvec_vjp(const Model<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* y_bar, T* y, T* q_bar,
        ParameterCotangents<T>& param_cotangents)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_jacobian_transpose_matvec_vjp(
            model.view(), workspace, contacts, q, y_bar, y, q_bar, param_cotangents);
    }

    // clang-format off
    /**
     * @brief @f$r@f$ and the gradients @f$(\bar q,\bar v,\bar a)@f$ (overwritten) of @f$\bar r^{\mathsf T} r@f$.
     */
    // clang-format on
    template <class T>
    void contact_acceleration_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* a,
        const T* r_bar, T* r, T* q_bar, T* v_bar, T* a_bar)
    {
        detail::require_coordinate_arrays(model, v, a, q_bar, v_bar, a_bar);
        std::fill(q_bar, q_bar + model.nv, T(0));
        std::fill(v_bar, v_bar + model.nv, T(0));
        std::fill(a_bar, a_bar + model.nv, T(0));
        vjp.zero();
        detail::contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr), &vjp,
            ContactForces<T> { &set }, q, [&](auto& context) {
                context.v_input = v;
                context.a_input = a;
                context.q_bar_output = q_bar;
                context.v_bar_output = v_bar;
                context.a_bar_output = a_bar;
                detail::algorithm_core::contact_acceleration_vjp(context, r_bar, r);
            });
    }

    /** @overload */
    template <class T>
    void contact_acceleration_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* a,
        const T* r_bar, T* r, T* q_bar, T* v_bar, T* a_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_acceleration_vjp(
            model.view(), workspace, vjp, set, q, v, a, r_bar, r, q_bar, v_bar, a_bar);
    }

} // namespace articulus
