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

        template <class T, int Width>
        void contact_jacobian_transpose_matvec_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
            const T* y_bar, T* y, T* q_bar, ParameterCotangents<T>* param_cotangents = nullptr,
            bool zero_parameters = true)
        {
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            contact_run(model, workspace, q, contacts, [&](auto& context, auto& block) {
                if (param_cotangents != nullptr && zero_parameters) {
                    zero_simd_parameter_cotangents_lanes(
                        *param_cotangents, block.base, block.lanes(), bodies, nv);
                }
                const T* pack_y_bar = block.input(y_bar, nv);
                T* pack_y = block.output(nv);
                T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                context.q_bar_output = pack_q_bar;
                context.param_cotangents = param_cotangents;
                articulus::detail::algorithm_core::contact_jacobian_transpose_matvec_vjp(
                    context, pack_y_bar, pack_y);
                block.store(pack_y, y, nv);
                if (q_bar != nullptr) {
                    block.store(pack_q_bar, q_bar, nv);
                }
            });
        }

        template <class T, int Width>
        void contact_acceleration_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* r_bar, T* r,
            T* q_bar, T* v_bar, T* a_bar)
        {
            using P = Pack<T, Width>;
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            auto& vjp_storage = workspace.vjp_storage();
            contact_run(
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
     * @brief @f$y=J_c^{\mathsf T}\lambda@f$, and the cotangents of @f$\bar y^{\mathsf T} y@f$: @f$\bar q@f$, and
     * @f$\bar\lambda@f$ in `contacts.cotangents` when not null.
     */
    // clang-format on
    template <class T, int Width>
    void contact_jacobian_transpose_matvec_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
        const T* y_bar, T* y, T* q_bar)
    {
        detail::contact_jacobian_transpose_matvec_vjp(
            model, workspace, contacts, q, y_bar, y, q_bar);
    }

    /** @overload @brief With optional placement/parameter cotangents. */
    template <class T, int Width>
    void contact_jacobian_transpose_matvec_vjp(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q,
        const T* y_bar, T* y, T* q_bar, ParameterCotangents<T>& param_cotangents)
    {
        detail::contact_jacobian_transpose_matvec_vjp(
            model, workspace, contacts, q, y_bar, y, q_bar, &param_cotangents, true);
    }

    // clang-format off
    /** @brief The contact accelerations and the cotangents of @f$\bar r^{\mathsf T} r@f$ in @f$(q,v,a)@f$. */
    // clang-format on
    template <class T, int Width>
    void contact_acceleration_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, const T* r_bar, T* r,
        T* q_bar, T* v_bar, T* a_bar)
    {
        detail::contact_acceleration_vjp(
            model, workspace, set, q, v, a, r_bar, r, q_bar, v_bar, a_bar);
    }

} // namespace articulus::simd
