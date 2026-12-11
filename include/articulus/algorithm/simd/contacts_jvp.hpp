#pragma once

// clang-format off
/**
 * @file contacts_jvp.hpp
 * @brief Packed CPU SIMD tangents of @f$J_c^{\mathsf T}\lambda@f$ and of the contact accelerations; see
 * `algorithm/contacts_jvp.hpp`, with the layouts of `simd/contacts.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/contact_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/contacts.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <class T, int Width>
        void contact_jacobian_transpose_matvec_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
            const T* dq, T* y, T* dy, int tangent_group = 1)
        {
            const int nv = model.nv();
            if (tangent_group <= 1) {
                contact_run(model, workspace, q, contacts, [&](auto& context, auto& block) {
                    context.dq_input = block.input(dq, nv);
                    T* pack_y = block.output(nv);
                    T* pack_dy = block.output(nv);
                    articulus::detail::algorithm_core::contact_jacobian_transpose_matvec_jvp(
                        context, pack_y, pack_dy);
                    block.store(pack_y, y, nv);
                    block.store(pack_dy, dy, nv);
                });
                return;
            }
            const int m = contacts.set != nullptr ? contacts.set->force_dimension() : 0;
            const int robots = workspace.batch_size();
            std::vector<T> df_tmp(
                contacts.tangents != nullptr ? static_cast<std::size_t>(robots) * m : 0);
            ContactForces<T> primal_contacts = contacts;
            primal_contacts.tangents = nullptr;
            contact_run(model, workspace, q, primal_contacts, [&](auto& context, auto& block) {
                T* pack_y = block.output(nv);
                articulus::detail::algorithm_core::contact_jacobian_transpose_matvec_primal(
                    context, pack_y);
                block.store(pack_y, y, nv);
                T* pack_dq = block.output_uninitialized(nv);
                T* pack_dy = block.output_uninitialized(nv);
                context.dq_input = pack_dq;
                const int base = block.base;
                const int lanes = block.lanes();
                for (int j = 0; j < tangent_group; ++j) {
                    block.gather_group(dq, nv, tangent_group, j, pack_dq);
                    block.zero(pack_dy, nv);
                    if (contacts.tangents != nullptr) {
                        for (int lane = 0; lane < lanes; ++lane) {
                            const int robot = base + lane;
                            const T* src = contacts.tangents
                                + (static_cast<std::size_t>(robot) * tangent_group + j) * m;
                            T* dst = df_tmp.data() + static_cast<std::size_t>(robot) * m;
                            std::copy_n(src, m, dst);
                        }
                        context.contact_force_tangents = df_tmp.data();
                    } else {
                        context.contact_force_tangents = nullptr;
                    }
                    articulus::detail::algorithm_core::contact_jacobian_transpose_matvec_tangent(
                        context, pack_dy);
                    block.scatter_group(pack_dy, dy, nv, tangent_group, j);
                }
            });
        }

        template <class T, int Width>
        void contact_acceleration_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* dq, const T* dv,
            const T* da, T* r, T* dr, int tangent_group = 1)
        {
            const int nv = model.nv();
            auto& jvp_storage = workspace.jvp_storage();
            if (tangent_group <= 1) {
                contact_run(model, workspace, q, ContactForces<T> { &set },
                    [&](auto& context, auto& block) {
                        context.v_input = block.input(v, nv);
                        context.a_input = block.input(a, nv);
                        context.dq_input = block.input(dq, nv);
                        context.dv_input = block.input(dv, nv);
                        context.da_input = block.input(da, nv);
                        context.jvp_storage = &jvp_storage;
                        articulus::detail::algorithm_core::contact_acceleration_jvp(context, r, dr);
                    });
                return;
            }
            const int m = set.force_dimension();
            const int robots = workspace.batch_size();
            std::vector<T> dr_tmp(static_cast<std::size_t>(robots) * m);
            contact_run(
                model, workspace, q, ContactForces<T> { &set }, [&](auto& context, auto& block) {
                    context.v_input = block.input(v, nv);
                    context.a_input = block.input(a, nv);
                    context.jvp_storage = &jvp_storage;
                    using value_type = typename std::decay_t<decltype(context)>::value_type;
                    articulus::detail::algorithm_core::forward_velocities(context);
                    articulus::detail::algorithm_core::forward_accelerations(
                        context, SpatialMotion<value_type> { });
                    articulus::detail::algorithm_core::contact_accelerations(context, r);
                    T* pack_dq = block.output_uninitialized(nv);
                    T* pack_dv = block.output_uninitialized(nv);
                    T* pack_da = block.output_uninitialized(nv);
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    const int base = block.base;
                    const int lanes = block.lanes();
                    for (int j = 0; j < tangent_group; ++j) {
                        block.gather_group(dq, nv, tangent_group, j, pack_dq);
                        block.gather_group(dv, nv, tangent_group, j, pack_dv);
                        block.gather_group(da, nv, tangent_group, j, pack_da);
                        articulus::detail::algorithm_core::contact_acceleration_tangent(
                            context, dr_tmp.data());
                        for (int lane = 0; lane < lanes; ++lane) {
                            const int robot = base + lane;
                            const T* src = dr_tmp.data() + static_cast<std::size_t>(robot) * m;
                            T* dst = dr + (static_cast<std::size_t>(robot) * tangent_group + j) * m;
                            std::copy_n(src, m, dst);
                        }
                    }
                });
        }

    } // namespace detail

    // clang-format off
    /** @brief @f$y=J_c^{\mathsf T}\lambda@f$ and its tangent along @f$\delta q@f$ and `contacts.tangents`. */
    // clang-format on
    template <class T, int Width>
    void contact_jacobian_transpose_matvec_jvp(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q, const T* dq,
        T* y, T* dy, int tangent_group = 1)
    {
        detail::contact_jacobian_transpose_matvec_jvp(
            model, workspace, contacts, q, dq, y, dy, tangent_group);
    }

    // clang-format off
    /** @brief The contact accelerations and their tangent along @f$(\delta q,\delta v,\delta a)@f$. */
    // clang-format on
    template <class T, int Width>
    void contact_acceleration_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* dq, const T* dv,
        const T* da, T* r, T* dr, int tangent_group = 1)
    {
        detail::contact_acceleration_jvp(
            model, workspace, set, q, v, a, dq, dv, da, r, dr, tangent_group);
    }

    // clang-format off
    /** @brief Multi-tangent `contact_jacobian_transpose_matvec_jvp` using `TangentGroup<T>`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void contact_jacobian_transpose_matvec_jvp(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
        const TangentGroup<T>& tangents, T* y, T* dy)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "SIMD contact_jacobian_transpose_matvec_jvp");
        ContactForces<T> effective_contacts = contacts;
        if (effective_contacts.tangents == nullptr && tangents.d_contact_forces != nullptr) {
            effective_contacts.tangents = tangents.d_contact_forces;
        }
        detail::contact_jacobian_transpose_matvec_jvp(
            model, workspace, effective_contacts, q, tangents.dq, y, dy, tangents.count);
    }

    // clang-format off
    /** @brief Multi-tangent `contact_acceleration_jvp` using `TangentGroup<T>`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void contact_acceleration_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a,
        const TangentGroup<T>& tangents, T* r, T* dr)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD contact_acceleration_jvp");
        detail::contact_acceleration_jvp(model, workspace, set, q, v, a, tangents.dq, tangents.dv,
            tangents.da, r, dr, tangents.count);
    }

} // namespace articulus::simd
