#pragma once

// clang-format off
/**
 * @file aba_jvp.hpp
 * @brief Packed CPU SIMD forward-mode (Jacobian-vector product) companion to ABA.
 *
 * @details
 * The scalar `articulus::aba_jvp` evaluated on `Width` independent robots per pack: given a
 * tangent direction @f$(\delta q,\delta v,\delta\tau)@f$, computes @f$\delta\ddot q@f$ by
 * combining one `rnea_jvp`-style tangent pass at the ABA-consistent acceleration with a
 * matrix-free application of @f$M(q)^{-1}@f$ reusing `aba()`'s own cached articulated-inertia
 * factorization -- never assembling @f$\partial\ddot q/\partial q@f$, @f$\partial\ddot
 * q/\partial v@f$, or a dense @f$M^{-1}@f$. Only the value type differs from the scalar
 * backend; the recursion is the exact same shared code, including its mimic support (the
 * constraint-embedding cluster ABA's own RHS-only matrix-free solve).
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; a failed lane's whole `a` AND `da`
 * become NaN, other lanes are unaffected, and nothing throws.
 *
 * @see articulus::aba_jvp
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void aba_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents, T* a, T* da,
            const ContactForces<T>* contacts = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_tau = block.input(tau, nv);
                    const T* pack_dq = block.input(dq, nv);
                    const T* pack_dv = block.input(dv, nv);
                    const T* pack_dtau = block.input(dtau, nv);
                    T* pack_a = block.output(nv);
                    T* pack_da = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        nullptr, packed_robot, external_forces, nullptr, pack_tau, pack_a };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts<Layout>(context, contacts, contact_arrays);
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
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = nullptr;
                    context.external_force_tangents = external_force_tangents;
                    context.jvp_storage = &jvp_storage;
                    // Scratch for the tangent pass's own RNEA force recompute
                    // (initialize_rnea_forces/propagate_rnea_forces): its tau_output is
                    // discarded, only force(body) is read back.
                    context.tau_output = pack_da;
                    context.dtau_output = pack_da;
                    context.ddq_output = pack_da;
                    context.tau_input = pack_dtau;
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::aba_jvp_tangent_clustered(context);
                    } else {
                        articulus::detail::algorithm_core::aba_jvp_tangent(context);
                    }
                    context.poison(pack_da);
                    block.store(pack_a, a, nv);
                    block.store(pack_da, da, nv);
                });
        }

        template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T,
            int Width>
        void aba_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents, T* a, T* da,
            const ContactForces<T>* contacts = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(v, n * model.nv(), "v input");
                articulus::detail::require_buffer(tau, n * model.nv(), "tau input");
                articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
                articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
                articulus::detail::require_buffer(dtau, n * model.nv(), "dtau input");
                articulus::detail::require_buffer(a, n * model.nv(), "a output");
                articulus::detail::require_buffer(da, n * model.nv(), "da output");
            }
#else
            (void)Validate;
#endif
            detail::validate_contacts(model, workspace, contacts);
            workspace.invalidate_body_state();

            if (model.num_mimic_joints() > 0) {
                aba_jvp_pass<true, Layout>(model, workspace, q, v, tau, dq, dv, dtau,
                    external_forces, external_force_tangents, a, da, contacts);
            } else {
                aba_jvp_pass<false, Layout>(model, workspace, q, v, tau, dq, dv, dtau,
                    external_forces, external_force_tangents, a, da, contacts);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\ddot q@f$ and its directional derivative @f$\delta\ddot q@f$ for every
     * robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `tau`/`a`.
     * @param tau Applied generalized forces, same layout.
     * @param dq Tangent direction for `q` (same tangent layout as `v`).
     * @param dv Tangent direction for `v`.
     * @param dtau Tangent direction for `tau`.
     * @param external_forces Optional body-local wrenches, same layout as `aba`'s; `nullptr`
     *        for none.
     * @param external_force_tangents Optional tangent direction for `external_forces`, same
     *        layout; `nullptr` for none.
     * @param a Output generalized acceleration (same as `aba`).
     * @param da Output directional derivative, same layout.
     *
     * @see articulus::aba_jvp, aba, rnea_jvp, inverse_mass_matvec
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, const T* external_forces,
        const T* external_force_tangents, T* a, T* da)
    {
        detail::aba_jvp_impl<true>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, a, da);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T* a, T* da)
    {
        aba_jvp(model, workspace, q, v, tau, dq, dv, dtau, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), a, da);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[entry * batch_size + robot]`, and `contacts.tangents`
     * in the same layout (or null). They add to any `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, const T* external_forces,
        const T* external_force_tangents, const ContactForces<T>& contacts, T* a, T* da)
    {
        detail::aba_jvp_impl<true>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, a, da, &contacts);
    }

    // `simd::robot_major` runs the same algorithm on robot-major arrays,
    // `q[robot * nq + coordinate]` and `v[robot * nv + coordinate]`, inputs and outputs alike,
    // without external forces.
    namespace robot_major
    {

        template <class T, int Width>
        void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, T* a, T* da)
        {
            simd::detail::aba_jvp_impl<true, ArrayLayout::robot_major>(model, workspace, q, v, tau,
                dq, dv, dtau, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), a,
                da);
        }

        // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
        // `contacts.tangents` in the same layout (or null).
        template <class T, int Width>
        void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, const ContactForces<T>& contacts,
            T* a, T* da)
        {
            simd::detail::aba_jvp_impl<true, ArrayLayout::robot_major>(model, workspace, q, v, tau,
                dq, dv, dtau, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), a, da,
                &contacts);
        }

        // With body-local wrenches in the batch's own layout,
        // `external_forces[(body * 6 + component) * batch + robot]` whatever the layout of the
        // other arrays, and contacts as above; `external_force_tangents` in the
        // wrenches' layout. Any of them may be null.
        template <class T, int Width>
        void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, const T* external_forces,
            const T* external_force_tangents, const ContactForces<T>* contacts, T* a, T* da)
        {
            simd::detail::aba_jvp_impl<true, ArrayLayout::robot_major>(model, workspace, q, v, tau,
                dq, dv, dtau, external_forces, external_force_tangents, a, da, contacts);
        }

    } // namespace robot_major

} // namespace articulus::simd
