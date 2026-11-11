#pragma once

// clang-format off
/**
 * @file aba.hpp
 * @brief Packed CPU SIMD articulated-body forward dynamics.
 *
 * @details
 * The scalar ABA (`articulus::aba`) evaluated on `Width` independent robots per pack.
 *
 * @failure
 * Lanes are independent arithmetic, so a robot whose joint-space inertia is not positive does
 * not stop the pass: its lane is recorded in a mask and its whole acceleration vector is
 * overwritten with NaN at the end, while every other lane finishes normally. **These checks
 * are per-call work and run only when `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on**; with it
 * off, a non-positive-definite model is a violated precondition (result unspecified). The
 * batched API never throws for a numerical failure.
 *
 * @see articulus::aba
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

namespace articulus::simd
{

    namespace detail
    {

        // Dispatch on whether the model has mimic joints, matching the `_impl<HasMimic>`
        // pattern used by rnea_pass/kinematics/jacobian: HasMimic = true runs the
        // constraint-embedding recursion of algorithm/detail/core/aba_mimic.hpp, HasMimic =
        // false the plain elimination.
        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void aba_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* external_forces, T* a,
            const ContactForces<T>* contacts = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            const int nv = model.nv();
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_tau = block.input(tau, nv);
                    T* pack_a = block.output(nv);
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
                        // Constraint-embedding ABA (algorithm/detail/core/aba_mimic.hpp).
                        articulus::detail::algorithm_core::aba_clustered(
                            context, workspace.root_acceleration(packed_robot));
                    } else {
                        articulus::detail::algorithm_core::aba(
                            context, workspace.root_acceleration(packed_robot));
                    }
                    block.store(pack_a, a, nv);
                });
        }

    } // namespace detail

    // clang-format off
    /** @brief Compute forward dynamics for every independent batch environment. */
    // clang-format on
    template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T, int Width>
    void aba_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* external_forces, T* a, const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
            articulus::detail::require_buffer(
                v, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "v input");
            articulus::detail::require_buffer(
                tau, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "tau input");
            articulus::detail::require_buffer(
                a, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "a output");
        }
#else
        (void)Validate;
#endif
        detail::validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            detail::aba_pass<true, Layout>(
                model, workspace, q, v, tau, external_forces, a, contacts);
        } else {
            detail::aba_pass<false, Layout>(
                model, workspace, q, v, tau, external_forces, a, contacts);
        }
    }

    // clang-format off
    /**
     * @brief Forward dynamics @f$a=\mathrm{ABA}(q,v,\tau)@f$ for every robot in the batch.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param v Velocities, same layout as `a`.
     * @param tau Applied generalized forces, same layout as `a`.
     * @param external_forces Optional body-local wrenches,
     * `F[(body * 6 + component) * batch_size + env]`, or `nullptr`.
     * @param a Output accelerations, `a[coordinate * batch_size + env]`.
     *
     * @math The same elimination as `articulus::aba`: per joint
     * @f$U=I^AS@f$, @f$D=S^{\mathsf T}U@f$, @f$u=\tau-S^{\mathsf T}p^A@f$, @f$\bar
     * I^A=I^A-UD^{-1}U^{\mathsf T}@f$,
     * @f$\bar p^A=p^A+\bar I^Ac+UD^{-1}u@f$ leaves-to-root, then
     * @f$a=D^{-1}(u-U^{\mathsf T}(XA_p+c))@f$ root-to-leaves.
     * @layout See `rnea`: coordinate-major/environment-fastest arrays.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* external_forces, T* a)
    {
        aba_impl<true>(model, workspace, q, v, tau, external_forces, a);
    }

    // clang-format off
    /**
     * @overload
     * @brief `aba` on raw batch arrays with an explicit `Workspace` (boundary-validated when
     * validation is enabled).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const T*>(nullptr), a);
    }

    // clang-format off
    /**
     * @overload
     * @brief `aba` on a `Batch`: reads `q`, `v`, `tau`, and the external wrenches from the batch's
     * own packed storage.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Batch<T, Width>& batch)
    {
        aba_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.tau_data(),
            batch.external_forces_data(), batch.a_data());
        batch.mark_generalized_accelerations();
    }

    // clang-format off
    /**
     * @overload
     * @brief `aba` on a `BatchView` over caller-owned state (no copy; `q`, `v`, `tau`,).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, BatchView<T, Width>& batch)
    {
        aba_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.tau_data(),
            batch.external_forces_data(), batch.a_data());
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[entry * batch_size + robot]`. They add to any
     * `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* external_forces, const ContactForces<T>& contacts, T* a)
    {
        aba_impl<true>(model, workspace, q, v, tau, external_forces, a, &contacts);
    }

    // `simd::robot_major` runs the same algorithm on robot-major arrays,
    // `q[robot * nq + coordinate]` and `v[robot * nv + coordinate]`, inputs and outputs alike,
    // without external forces.
    namespace robot_major
    {

        template <class T, int Width>
        void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, T* a)
        {
            aba_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, v, tau, static_cast<const T*>(nullptr), a);
        }

        // With contacts: `contacts.forces[robot * force_dimension + entry]`.
        template <class T, int Width>
        void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const ContactForces<T>& contacts, T* a)
        {
            aba_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, v, tau, static_cast<const T*>(nullptr), a, &contacts);
        }

        // With body-local wrenches in the batch's own layout,
        // `external_forces[(body * 6 + component) * batch + robot]` whatever the layout of the
        // other arrays, and contacts as above; either may be null.
        template <class T, int Width>
        void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* external_forces, const ContactForces<T>* contacts, T* a)
        {
            aba_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, v, tau, external_forces, a, contacts);
        }

    } // namespace robot_major

} // namespace articulus::simd
