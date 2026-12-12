#pragma once

// clang-format off
/**
 * @file aba_vjp.hpp
 * @brief Packed CPU SIMD reverse-mode (vector-Jacobian product) companion to ABA.
 *
 * @details
 * The scalar `articulus::aba_vjp` evaluated on `Width` independent robots per pack: given a
 * cotangent `a_bar` on `aba`'s own output `a`, computes `tau_bar = M(q)^-1 . a_bar` via a
 * matrix-free solve reusing `aba()`'s own cached articulated-inertia factorization, then
 * `q_bar`/`v_bar` as `rnea_vjp`'s own `q_bar`/`v_bar` seeded with that `tau_bar`, negated. Only
 * the value type differs from the scalar backend; the recursion is the exact same shared code,
 * including its mimic support (the constraint-embedding cluster ABA's own RHS-only
 * matrix-free solve).
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; a failed lane's whole `a`, `tau_bar`, `q_bar`,
 * and `v_bar` become NaN, other lanes are unaffected, and nothing throws.
 *
 * @see articulus::aba_vjp
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_vjp.hpp>
#include <articulus/algorithm/detail/core/aba_vjp_mimic.hpp>
#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

#include <algorithm>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void aba_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* a_bar, const T* external_forces, T* a, T* tau_bar,
            T* q_bar, T* v_bar, const ContactForces<T>* contacts = nullptr,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            auto& jvp_storage = workspace.jvp_storage();
            auto& vjp_storage = workspace.vjp_storage();
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    if (param_cotangents != nullptr) {
                        zero_simd_parameter_cotangents_lanes(
                            *param_cotangents, block.base, block.lanes(), bodies, nv);
                    }
                    const T* pack_v = block.input(v, nv);
                    const T* pack_tau = block.input(tau, nv);
                    const T* pack_a_bar = block.input(a_bar, nv);
                    T* pack_a = block.output(nv);
                    T* pack_tau_bar = block.output(nv);
                    T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                    T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                    // rnea_vjp_reverse's a_bar has no meaning here (see detail/core/aba_vjp.hpp),
                    // but must not alias tau_bar: it is read and updated.
                    T* pack_discard = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        nullptr, packed_robot, external_forces, nullptr, pack_tau, pack_a };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts(context, contacts, contact_arrays);
                    if constexpr (HasMimic) {
                        context.mimic_storage = clusters;
                    }
                    articulus::detail::algorithm_core::forward_velocities(context);
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::aba_clustered(
                            context, workspace.root_acceleration(packed_robot));
                    } else {
                        articulus::detail::algorithm_core::aba(
                            context, workspace.root_acceleration(packed_robot));
                    }

                    context.a_input = pack_a;
                    context.acceleration_bar_input = pack_a_bar;
                    context.jvp_storage = &jvp_storage;
                    context.tau_output = pack_tau_bar;
                    context.dtau_output = pack_tau_bar;
                    context.ddq_output = pack_tau_bar;
                    context.vjp_storage = &vjp_storage;
                    for (int body = 0; body < bodies; ++body) {
                        context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                    }
                    context.tau_bar_input = pack_tau_bar;
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_v_bar;
                    context.a_bar_output = pack_discard;
                    context.param_cotangents = param_cotangents;
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::aba_vjp_reverse_clustered(context);
                    } else {
                        articulus::detail::algorithm_core::aba_vjp_reverse(context);
                    }
                    context.poison(pack_tau_bar);
                    if (pack_q_bar != nullptr) {
                        context.poison(pack_q_bar);
                    }
                    if (pack_v_bar != nullptr) {
                        context.poison(pack_v_bar);
                    }
                    context.poison_parameter_cotangents();
                    block.store(pack_a, a, nv);
                    block.store(pack_tau_bar, tau_bar, nv);
                    if (q_bar != nullptr) {
                        block.store(pack_q_bar, q_bar, nv);
                    }
                    if (v_bar != nullptr) {
                        block.store(pack_v_bar, v_bar, nv);
                    }
                });
        }

        template <bool Validate, class T, int Width>
        void aba_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* a_bar, const T* external_forces, T* a, T* tau_bar,
            T* q_bar, T* v_bar, const ContactForces<T>* contacts = nullptr,
            ParameterCotangents<T>* param_cotangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(v, n * model.nv(), "v input");
                articulus::detail::require_buffer(tau, n * model.nv(), "tau input");
                articulus::detail::require_buffer(a_bar, n * model.nv(), "a_bar input");
                articulus::detail::require_buffer(a, n * model.nv(), "a output");
                articulus::detail::require_buffer(tau_bar, n * model.nv(), "tau_bar output");
                if (param_cotangents == nullptr) {
                    articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
                    articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
                } else {
                    if (q_bar != nullptr) {
                        articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
                    }
                    if (v_bar != nullptr) {
                        articulus::detail::require_buffer(v_bar, n * model.nv(), "v_bar output");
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
                aba_vjp_pass<true>(model, workspace, q, v, tau, a_bar, external_forces, a, tau_bar,
                    q_bar, v_bar, contacts, param_cotangents);
            } else {
                aba_vjp_pass<false>(model, workspace, q, v, tau, a_bar, external_forces, a, tau_bar,
                    q_bar, v_bar, contacts, param_cotangents);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\ddot q@f$ and the cotangents @f$(\bar\tau,\bar q,\bar v)@f$ of a given
     * @f$\bar a@f$ for every robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[env * nq + coordinate]`.
     * @param v Velocities, same layout as `tau`/`a`.
     * @param tau Applied generalized forces, same layout.
     * @param a_bar Cotangent on `a`, same layout.
     * @param external_forces Optional body-local wrenches, same layout as `aba`'s; `nullptr`
     *        for none.
     * @param a Output generalized acceleration (same as `aba`).
     * @param tau_bar Output cotangent on `tau`, same layout.
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), same layout.
     * @param v_bar Output cotangent on `v`, same layout.
     *
     * @see articulus::aba_vjp, aba, aba_jvp, rnea_vjp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, const T* external_forces, T* a, T* tau_bar, T* q_bar,
        T* v_bar)
    {
        detail::aba_vjp_impl<true>(
            model, workspace, q, v, tau, a_bar, external_forces, a, tau_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, T* a, T* tau_bar, T* q_bar, T* v_bar)
    {
        aba_vjp(model, workspace, q, v, tau, a_bar, static_cast<const T*>(nullptr), a, tau_bar,
            q_bar, v_bar);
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
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, const T* external_forces, const ContactForces<T>& contacts,
        T* a, T* tau_bar, T* q_bar, T* v_bar)
    {
        detail::aba_vjp_impl<true>(model, workspace, q, v, tau, a_bar, external_forces, a, tau_bar,
            q_bar, v_bar, &contacts);
    }

    // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
    // `contacts.cotangents` receiving @f$\bar\lambda@f$ in the same layout (or null).
    template <class T, int Width = native_width_v<T>>
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, const ContactForces<T>& contacts, T* a, T* tau_bar, T* q_bar,
        T* v_bar)
    {
        detail::aba_vjp_impl<true>(model, workspace, q, v, tau, a_bar,
            static_cast<const T*>(nullptr), a, tau_bar, q_bar, v_bar, &contacts);
    }

    // With body-local wrenches, `external_forces[(robot * num_bodies + body) * 6 + component]`,
    // and contacts as above; either may be null.
    template <class T, int Width = native_width_v<T>>
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, const T* external_forces, const ContactForces<T>* contacts,
        T* a, T* tau_bar, T* q_bar, T* v_bar)
    {
        detail::aba_vjp_impl<true>(model, workspace, q, v, tau, a_bar, external_forces, a, tau_bar,
            q_bar, v_bar, contacts);
    }

    /** @overload @brief With optional model parameter cotangents (`q_bar`, `v_bar` may be null). */
    template <class T, int Width = native_width_v<T>>
    void aba_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* a_bar, T* a, T* tau_bar, T* q_bar, T* v_bar,
        ParameterCotangents<T>& param_cotangents, const T* external_forces = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::aba_vjp_impl<true>(model, workspace, q, v, tau, a_bar, external_forces, a, tau_bar,
            q_bar, v_bar, contacts, &param_cotangents);
    }

} // namespace articulus::simd
