#pragma once

// clang-format off
/**
 * @file rnea_jvp.hpp
 * @brief Packed CPU SIMD forward-mode (Jacobian-vector product) companion to RNEA.
 *
 * @details
 * The scalar `articulus::rnea_jvp` evaluated on `Width` independent robots per pack: given a
 * tangent direction `(dq, dv, da)`, computes `dtau` in one extra tree pass over `rnea` itself,
 * never assembling `dtau_dq`/`dtau_dv`. Only the value type differs from the scalar backend;
 * the recursion (`articulus::detail::algorithm_core::rnea_jvp`) is the exact same shared code.
 *
 * @see articulus::rnea_jvp
 */
// clang-format on

#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void rnea_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
            const T* external_force_tangents, T* tau, T* dtau,
            const ContactForces<T>* contacts = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    const T* pack_dq = block.input(dq, nv);
                    const T* pack_dv = block.input(dv, nv);
                    const T* pack_da = block.input(da, nv);
                    T* pack_tau = block.output(nv);
                    T* pack_dtau = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, external_forces, pack_tau };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts<Layout>(context, contacts, contact_arrays);
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    context.external_force_tangents = external_force_tangents;
                    context.dtau_output = pack_dtau;
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::rnea_jvp(
                        context, workspace.root_acceleration(packed_robot));
                    block.store(pack_tau, tau, nv);
                    block.store(pack_dtau, dtau, nv);
                });
        }

    } // namespace detail

    template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T, int Width>
    void rnea_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
        const T* external_force_tangents, T* tau, T* dtau,
        const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            const auto n = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, n * model.nq(), "q input");
            articulus::detail::require_buffer(v, n * model.nv(), "v input");
            articulus::detail::require_buffer(a, n * model.nv(), "a input");
            articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
            articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
            articulus::detail::require_buffer(da, n * model.nv(), "da input");
            articulus::detail::require_buffer(tau, n * model.nv(), "tau output");
            articulus::detail::require_buffer(dtau, n * model.nv(), "dtau output");
        }
#else
        (void)Validate;
#endif
        detail::validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();

        if (model.num_mimic_joints() > 0) {
            detail::rnea_jvp_pass<true, Layout>(model, workspace, q, v, a, dq, dv, da,
                external_forces, external_force_tangents, tau, dtau, contacts);
        } else {
            detail::rnea_jvp_pass<false, Layout>(model, workspace, q, v, a, dq, dv, da,
                external_forces, external_force_tangents, tau, dtau, contacts);
        }
    }

    // clang-format off
    /**
     * @brief Compute @f$\tau@f$ and its directional derivative @f$\delta\tau@f$ for every robot
     * in the batch.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `a`/`tau`.
     * @param a Accelerations, same layout.
     * @param dq Tangent direction for `q` (same tangent layout as `v`).
     * @param dv Tangent direction for `v`.
     * @param da Tangent direction for `a`.
     * @param external_forces Optional body-local wrenches, same layout as `rnea`'s; `nullptr`
     *        for none.
     * @param external_force_tangents Optional tangent direction for `external_forces`, same
     *        layout; `nullptr` for none (a fixed, not perturbed, external wrench).
     * @param tau Output generalized forces (same as `rnea`).
     * @param dtau Output directional derivative, same layout.
     *
     * @see articulus::rnea_jvp, rnea
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
        const T* external_force_tangents, T* tau, T* dtau)
    {
        rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau);
    }

    // clang-format off
    /**
     * @overload
     * @brief Convenience overload without external forces (`external_forces = nullptr`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, T* tau, T* dtau)
    {
        rnea_jvp(model, workspace, q, v, a, dq, dv, da, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), tau, dtau);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[entry * batch_size + robot]`, and `contacts.tangents`
     * in the same layout (or null). They add to any `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
        const T* external_force_tangents, const ContactForces<T>& contacts, T* tau, T* dtau)
    {
        rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau, &contacts);
    }

    // `simd::robot_major` runs the same algorithm on robot-major arrays,
    // `q[robot * nq + coordinate]` and `v[robot * nv + coordinate]`, inputs and outputs alike,
    // without external forces.
    namespace robot_major
    {

        template <class T, int Width>
        void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* a, const T* dq, const T* dv, const T* da, T* tau, T* dtau)
        {
            rnea_jvp_impl<true, ArrayLayout::robot_major>(model, workspace, q, v, a, dq, dv, da,
                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tau, dtau);
        }

        // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
        // `contacts.tangents` in the same layout (or null).
        template <class T, int Width>
        void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* a, const T* dq, const T* dv, const T* da, const ContactForces<T>& contacts,
            T* tau, T* dtau)
        {
            rnea_jvp_impl<true, ArrayLayout::robot_major>(model, workspace, q, v, a, dq, dv, da,
                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tau, dtau,
                &contacts);
        }

        // With body-local wrenches in the batch's own layout,
        // `external_forces[(body * 6 + component) * batch + robot]` whatever the layout of the
        // other arrays, and contacts as above; `external_force_tangents` in the
        // wrenches' layout. Any of them may be null.
        template <class T, int Width>
        void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
            const T* external_force_tangents, const ContactForces<T>* contacts, T* tau, T* dtau)
        {
            rnea_jvp_impl<true, ArrayLayout::robot_major>(model, workspace, q, v, a, dq, dv, da,
                external_forces, external_force_tangents, tau, dtau, contacts);
        }

    } // namespace robot_major

} // namespace articulus::simd
