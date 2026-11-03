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

namespace articulus::simd
{

    namespace detail
    {

        template <ArrayLayout Layout, class T, int Width>
        void contact_jacobian_transpose_matvec_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
            const T* dq, T* y, T* dy)
        {
            const int nv = model.nv();
            contact_run<Layout>(model, workspace, q, contacts, [&](auto& context, auto& block) {
                context.dq_input = block.input(dq, nv);
                T* pack_y = block.output(nv);
                T* pack_dy = block.output(nv);
                articulus::detail::algorithm_core::contact_jacobian_transpose_matvec_jvp(
                    context, pack_y, pack_dy);
                block.store(pack_y, y, nv);
                block.store(pack_dy, dy, nv);
            });
        }

        template <ArrayLayout Layout, class T, int Width>
        void contact_acceleration_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* dq, const T* dv,
            const T* da, T* r, T* dr)
        {
            const int nv = model.nv();
            auto& jvp_storage = workspace.jvp_storage();
            contact_run<Layout>(
                model, workspace, q, ContactForces<T> { &set }, [&](auto& context, auto& block) {
                    context.v_input = block.input(v, nv);
                    context.a_input = block.input(a, nv);
                    context.dq_input = block.input(dq, nv);
                    context.dv_input = block.input(dv, nv);
                    context.da_input = block.input(da, nv);
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::contact_acceleration_jvp(context, r, dr);
                });
        }

    } // namespace detail

    // clang-format off
    /** @brief @f$y=J_c^{\mathsf T}\lambda@f$ and its tangent along @f$\delta q@f$ and `contacts.tangents`. */
    // clang-format on
    template <class T, int Width>
    void contact_jacobian_transpose_matvec_jvp(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q, const T* dq,
        T* y, T* dy)
    {
        detail::contact_jacobian_transpose_matvec_jvp<ArrayLayout::coordinate_major>(
            model, workspace, contacts, q, dq, y, dy);
    }

    // clang-format off
    /** @brief The contact accelerations and their tangent along @f$(\delta q,\delta v,\delta a)@f$. */
    // clang-format on
    template <class T, int Width>
    void contact_acceleration_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* dq, const T* dv,
        const T* da, T* r, T* dr)
    {
        detail::contact_acceleration_jvp<ArrayLayout::coordinate_major>(
            model, workspace, set, q, v, a, dq, dv, da, r, dr);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void contact_jacobian_transpose_matvec_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
            const T* dq, T* y, T* dy)
        {
            detail::contact_jacobian_transpose_matvec_jvp<ArrayLayout::robot_major>(
                model, workspace, contacts, q, dq, y, dy);
        }

        template <class T, int Width>
        void contact_acceleration_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* dq, const T* dv,
            const T* da, T* r, T* dr)
        {
            detail::contact_acceleration_jvp<ArrayLayout::robot_major>(
                model, workspace, set, q, v, a, dq, dv, da, r, dr);
        }

    } // namespace robot_major

} // namespace articulus::simd
