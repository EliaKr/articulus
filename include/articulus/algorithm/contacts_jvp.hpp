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
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/tangent_group.hpp>

#include <algorithm>

namespace articulus
{

    namespace detail
    {

        template <class T>
        void contact_jacobian_transpose_matvec_jvp_impl(const ModelView<T>& model,
            Workspace<T>& workspace, const ContactForces<T>& contacts, const T* q, const T* dq,
            const ParameterTangents<T>* param_tangents, T* y, T* dy)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require_coordinate_arrays(model, y, dy);
            if (dq != nullptr) {
                require_buffer(dq, static_cast<std::size_t>(model.nv), "dq");
            }
            if (param_tangents != nullptr) {
                validate_parameter_tangents(model, *param_tangents, false);
            }
#endif
            std::fill(y, y + model.nv, T(0));
            std::fill(dy, dy + model.nv, T(0));
            contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr),
                static_cast<VjpWorkspace<T>*>(nullptr), contacts, q, [&](auto& context) {
                    context.dq_input = dq;
                    context.param_tangents = param_tangents;
                    algorithm_core::contact_jacobian_transpose_matvec_jvp(context, y, dy);
                });
        }

    } // namespace detail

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
        detail::contact_jacobian_transpose_matvec_jvp_impl(model, workspace, contacts, q, dq,
            static_cast<const ParameterTangents<T>*>(nullptr), y, dy);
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

    /** @brief With optional placement/parameter tangents. @overload */
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* dq,
        const ParameterTangents<T>& param_tangents, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, dq, y, dy);
        detail::contact_jacobian_transpose_matvec_jvp_impl(
            model, workspace, contacts, q, dq, &param_tangents, y, dy);
    }

    /** @overload */
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const T* dq,
        const ParameterTangents<T>& param_tangents, T* y, T* dy)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_jacobian_transpose_matvec_jvp(
            model.view(), workspace, contacts, q, dq, param_tangents, y, dy);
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

    /** @brief Multi-tangent JVP of `contact_jacobian_transpose_matvec`. */
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const TangentGroup<T>& tangents, T* y, T* dy)
    {
        if (tangents.count <= 0) {
            return;
        }
        const int nv = model.nv;
        const int m = contacts.set != nullptr ? contacts.set->force_dimension() : 0;
        std::fill(y, y + nv, T(0));
        std::fill(dy, dy + static_cast<std::size_t>(tangents.count) * nv, T(0));
        detail::contact_run(model, workspace, static_cast<JvpWorkspace<T>*>(nullptr),
            static_cast<VjpWorkspace<T>*>(nullptr), contacts, q, [&](auto& context) {
                detail::algorithm_core::contact_jacobian_transpose_matvec_primal(context, y);
                const bool has_params = !tangents.parameters.empty();
                for (int j = 0; j < tangents.count; ++j) {
                    context.dq_input = tangents.dq_at(j, nv);
                    context.contact_force_tangents = contacts.tangents != nullptr
                        ? contacts.tangents + static_cast<std::size_t>(j) * m
                        : nullptr;
                    const ParameterTangents<T> param_slice = has_params
                        ? tangents.parameters_at(j, model.njoints, nv)
                        : ParameterTangents<T> { };
                    context.param_tangents = has_params ? &param_slice : nullptr;
                    detail::algorithm_core::contact_jacobian_transpose_matvec_tangent(
                        context, dy + static_cast<std::size_t>(j) * nv);
                }
            });
    }

    /** @overload */
    template <class T>
    void contact_jacobian_transpose_matvec_jvp(const Model<T>& model, Workspace<T>& workspace,
        const ContactForces<T>& contacts, const T* q, const TangentGroup<T>& tangents, T* y, T* dy)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_jacobian_transpose_matvec_jvp(
            model.view(), workspace, contacts, q, tangents, y, dy);
    }

    /** @brief Multi-tangent JVP of `contact_acceleration`. */
    template <class T>
    void contact_acceleration_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* a,
        const TangentGroup<T>& tangents, T* r, T* dr)
    {
        if (tangents.count <= 0) {
            return;
        }
        const int nv = model.nv;
        const int m = set.force_dimension();
        detail::contact_run(model, workspace, &jvp, static_cast<VjpWorkspace<T>*>(nullptr),
            ContactForces<T> { &set }, q, [&](auto& context) {
                context.v_input = v;
                context.a_input = a;
                detail::algorithm_core::forward_velocities(context);
                detail::algorithm_core::forward_accelerations(context, SpatialMotion<T> { });
                detail::algorithm_core::contact_accelerations(context, r);
                for (int j = 0; j < tangents.count; ++j) {
                    context.dq_input = tangents.dq_at(j, nv);
                    context.dv_input = tangents.dv_at(j, nv);
                    context.da_input = tangents.da_at(j, nv);
                    detail::algorithm_core::contact_acceleration_tangent(
                        context, dr + static_cast<std::size_t>(j) * m);
                }
            });
    }

    /** @overload */
    template <class T>
    void contact_acceleration_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* a,
        const TangentGroup<T>& tangents, T* r, T* dr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        contact_acceleration_jvp(model.view(), workspace, jvp, set, q, v, a, tangents, r, dr);
    }

} // namespace articulus
