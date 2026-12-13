#pragma once

// clang-format off
/**
 * @file rnea_vjp.hpp
 * @brief Packed CPU SIMD reverse-mode (vector-Jacobian product) companion to RNEA.
 *
 * @details
 * The scalar `articulus::rnea_vjp` evaluated on `Width` independent robots per pack: given a
 * cotangent `tau_bar` on `rnea`'s own output, computes `(q_bar, v_bar, a_bar)` in one extra
 * tree pass over `rnea` itself, never assembling `dtau_dq`/`dtau_dv`/`M`. Only the value type
 * differs from the scalar backend; the recursion
 * (`articulus::detail::algorithm_core::rnea_vjp`) is the exact same shared code, including its
 * mimic support.
 *
 * @see articulus::rnea_vjp
 */
// clang-format on

#include <articulus/algorithm/detail/core/rnea_vjp.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

#include <algorithm>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void rnea_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* tau_bar, const T* external_forces, T* tau, T* q_bar,
            T* v_bar, T* a_bar, const ContactForces<T>* contacts = nullptr,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            auto& vjp_storage = workspace.vjp_storage();
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    if (param_cotangents != nullptr) {
                        zero_simd_parameter_cotangents_lanes(
                            *param_cotangents, block.base, block.lanes(), bodies, nv);
                    }
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    const T* pack_tau_bar = block.input(tau_bar, nv);
                    T* pack_tau = block.output_uninitialized(nv);
                    T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                    T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                    T* pack_a_bar = a_bar != nullptr ? block.output(nv) : nullptr;
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, external_forces, pack_tau };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts(context, contacts, contact_arrays);
                    context.vjp_storage = &vjp_storage;
                    for (int body = 0; body < bodies; ++body) {
                        context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                    }
                    context.tau_bar_input = pack_tau_bar;
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = pack_a_bar;
                    context.param_cotangents = param_cotangents;
                    articulus::detail::algorithm_core::rnea_vjp(
                        context, workspace.root_acceleration(packed_robot));
                    block.store(pack_tau, tau, nv);
                    if (q_bar != nullptr) {
                        block.store(pack_q_bar, q_bar, nv);
                    }
                    if (v_bar != nullptr) {
                        block.store(pack_v_bar, v_bar, nv);
                    }
                    if (a_bar != nullptr) {
                        block.store(pack_a_bar, a_bar, nv);
                    }
                });
        }

        template <bool Validate, class T, int Width>
        void rnea_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* tau_bar, const T* external_forces, T* tau, T* q_bar,
            T* v_bar, T* a_bar, const ContactForces<T>* contacts = nullptr,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(v, n * model.nv(), "v input");
                articulus::detail::require_buffer(a, n * model.nv(), "a input");
                articulus::detail::require_buffer(tau_bar, n * model.nv(), "tau_bar input");
                articulus::detail::require_buffer(tau, n * model.nv(), "tau output");
                if (param_cotangents == nullptr) {
                    articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
                    articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
                    articulus::detail::require_buffer(a_bar, n * model.nv(), "a_bar output");
                } else {
                    if (q_bar != nullptr) {
                        articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
                    }
                    if (v_bar != nullptr) {
                        articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
                    }
                    if (a_bar != nullptr) {
                        articulus::detail::require_buffer(a_bar, n * model.nv(), "a_bar output");
                    }
                    validate_simd_parameter_cotangents(model, workspace, *param_cotangents, true);
                }
            }
#else
            (void)Validate;
#endif
            validate_contacts(model, workspace, contacts);
            workspace.invalidate_body_state();

            if (model.num_mimic_joints() > 0) {
                rnea_vjp_pass<true>(model, workspace, q, v, a, tau_bar, external_forces, tau, q_bar,
                    v_bar, a_bar, contacts, param_cotangents);
            } else {
                rnea_vjp_pass<false>(model, workspace, q, v, a, tau_bar, external_forces, tau,
                    q_bar, v_bar, a_bar, contacts, param_cotangents);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\tau@f$ and the cotangents @f$(\bar q,\bar v,\bar a)@f$ of a given
     * @f$\bar\tau@f$ for every robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[env * nq + coordinate]`.
     * @param v Velocities, same layout as `a`/`tau`.
     * @param a Accelerations, same layout.
     * @param tau_bar Cotangent on `tau`, same layout.
     * @param external_forces Optional body-local wrenches, same layout as `rnea`'s; `nullptr`
     *        for none.
     * @param tau Output generalized forces (same as `rnea`).
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), same layout.
     * @param v_bar Output cotangent on `v`, same layout.
     * @param a_bar Output cotangent on `a`, same layout.
     *
     * @see articulus::rnea_vjp, rnea, rnea_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, const T* external_forces, T* tau, T* q_bar, T* v_bar,
        T* a_bar)
    {
        detail::rnea_vjp_impl<true>(
            model, workspace, q, v, a, tau_bar, external_forces, tau, q_bar, v_bar, a_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
        rnea_vjp(model, workspace, q, v, a, tau_bar, static_cast<const T*>(nullptr), tau, q_bar,
            v_bar, a_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[robot * force_dimension + entry]`, and
     * `contacts.cotangents` receiving @f$\bar\lambda@f$ in the same layout (or null). They add to
     * any `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, const T* external_forces, const ContactForces<T>& contacts,
        T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
        detail::rnea_vjp_impl<true>(model, workspace, q, v, a, tau_bar, external_forces, tau, q_bar,
            v_bar, a_bar, &contacts);
    }

    // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
    // `contacts.cotangents` receiving @f$\bar\lambda@f$ in the same layout (or null).
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, const ContactForces<T>& contacts, T* tau, T* q_bar, T* v_bar,
        T* a_bar)
    {
        detail::rnea_vjp_impl<true>(model, workspace, q, v, a, tau_bar,
            static_cast<const T*>(nullptr), tau, q_bar, v_bar, a_bar, &contacts);
    }

    // With body-local wrenches, `external_forces[(robot * num_bodies + body) * 6 + component]`,
    // and contacts as above; either may be null.
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, const T* external_forces, const ContactForces<T>* contacts,
        T* tau, T* q_bar, T* v_bar, T* a_bar)
    {
        detail::rnea_vjp_impl<true>(model, workspace, q, v, a, tau_bar, external_forces, tau, q_bar,
            v_bar, a_bar, contacts);
    }

    /** @brief With optional model parameter cotangents (`q_bar`, `v_bar`, `a_bar` may be
     * null). @overload */
    template <class T, int Width = native_width_v<T>>
    void rnea_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* tau_bar, T* tau, T* q_bar, T* v_bar, T* a_bar,
        ParameterCotangents<T>& param_cotangents, const T* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::rnea_vjp_impl<true>(model, workspace, q, v, a, tau_bar, external_forces, tau, q_bar,
            v_bar, a_bar, contacts, &param_cotangents);
    }

} // namespace articulus::simd
