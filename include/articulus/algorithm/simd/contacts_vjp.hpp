#pragma once

// clang-format off
/**
 * @file contacts_vjp.hpp
 * @brief Packed CPU SIMD cotangents of @f$J_c^{\mathsf T}\lambda@f$ and of the contact accelerations; see
 * `algorithm/contacts_vjp.hpp`, with the layouts of `simd/contacts.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/contact_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/contacts.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <ArrayLayout Layout, class T, int Width>
        void contact_jacobian_transpose_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
            const T* y_bar, T* y, T* q_bar)
        {
            const int nv = model.nv();
            contact_run<Layout>(model, workspace, q, contacts, [&](auto& context, auto& block) {
                const T* pack_y_bar = block.input(y_bar, nv);
                T* pack_y = block.output(nv);
                T* pack_q_bar = block.output(nv);
                context.q_bar_output = pack_q_bar;
                articulus::detail::algorithm_core::contact_jacobian_transpose_matvec_vjp(
                    context, pack_y_bar, pack_y);
                block.store(pack_y, y, nv);
                block.store(pack_q_bar, q_bar, nv);
            });
        }

        template <ArrayLayout Layout, class T, int Width>
        void contact_acceleration_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* r_bar, T* r,
            T* q_bar, T* v_bar, T* a_bar)
        {
            using P = Pack<T, Width>;
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            auto& vjp_storage = workspace.vjp_storage();
            contact_run<Layout>(
                model, workspace, q, ContactForces<T> { &set }, [&](auto& context, auto& block) {
                    context.v_input = block.input(v, nv);
                    context.a_input = block.input(a, nv);
                    T* pack_q_bar = block.output(nv);
                    T* pack_v_bar = block.output(nv);
                    T* pack_a_bar = block.output(nv);
                    context.vjp_storage = &vjp_storage;
                    for (int body = 0; body < bodies; ++body) {
                        context.velocity_cotangent(body) = SpatialForce<P> { };
                        context.acceleration_cotangent(body) = SpatialForce<P> { };
                        context.force_cotangent(body) = SpatialMotion<P> { };
                    }
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = pack_a_bar;
                    articulus::detail::algorithm_core::contact_acceleration_vjp(context, r_bar, r);
                    block.store(pack_q_bar, q_bar, nv);
                    block.store(pack_v_bar, v_bar, nv);
                    block.store(pack_a_bar, a_bar, nv);
                });
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief @f$y=J_c^{\mathsf T}\lambda@f$, and the cotangents of @f$\bar y\cdot y@f$: @f$\bar q@f$, and
     * @f$\bar\lambda@f$ in `contacts.cotangents` when not null.
     */
    // clang-format on
    template <class T, int Width>
    void contact_jacobian_transpose_matvec_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
        const T* y_bar, T* y, T* q_bar)
    {
        detail::contact_jacobian_transpose_matvec_vjp<ArrayLayout::coordinate_major>(
            model, workspace, contacts, q, y_bar, y, q_bar);
    }

    // clang-format off
    /** @brief The contact accelerations and the cotangents of @f$\bar r\cdot r@f$ in @f$(q,v,a)@f$. */
    // clang-format on
    template <class T, int Width>
    void contact_acceleration_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* r_bar, T* r,
        T* q_bar, T* v_bar, T* a_bar)
    {
        detail::contact_acceleration_vjp<ArrayLayout::coordinate_major>(
            model, workspace, set, q, v, a, r_bar, r, q_bar, v_bar, a_bar);
    }

    namespace robot_major
    {

        template <class T, int Width>
        void contact_jacobian_transpose_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
            const T* y_bar, T* y, T* q_bar)
        {
            detail::contact_jacobian_transpose_matvec_vjp<ArrayLayout::robot_major>(
                model, workspace, contacts, q, y_bar, y, q_bar);
        }

        template <class T, int Width>
        void contact_acceleration_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* r_bar, T* r,
            T* q_bar, T* v_bar, T* a_bar)
        {
            detail::contact_acceleration_vjp<ArrayLayout::robot_major>(
                model, workspace, set, q, v, a, r_bar, r, q_bar, v_bar, a_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
