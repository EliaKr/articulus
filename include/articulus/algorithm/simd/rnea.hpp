#pragma once

// clang-format off
/**
 * @file rnea.hpp
 * @brief Packed CPU SIMD inverse dynamics.
 *
 * Generalized arrays and external wrenches are coordinate-major/environment-fastest;
 * external wrenches are body-local and indexed as
 * `external_forces[(body * 6 + component) * batch_size + env]`.
 *
 * @details
 * The equations are exactly those of the scalar `articulus::rnea` (Newton--Euler forward pass,
 * dual-force backward pass, root acceleration @f$(0,-g)@f$); only the value type differs.
 * Results agree with the scalar backend to rounding (a few @f$\epsilon@f$ per operation).
 *
 * @see articulus::rnea
 */
// clang-format on

#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    // clang-format off
    /** @brief Compute inverse dynamics for every independent batch environment. */
    // clang-format on
    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void rnea_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* external_forces, T* tau,
            const ContactForces<T>* contacts = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    T* pack_tau = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, external_forces, pack_tau };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts<Layout>(context, contacts, contact_arrays);
                    articulus::detail::algorithm_core::rnea(
                        context, workspace.root_acceleration(packed_robot));
                    block.store(pack_tau, tau, nv);
                });
        }

    } // namespace detail

    template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T, int Width>
    void rnea_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* external_forces, T* tau, const ContactForces<T>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if constexpr (Validate) {
            detail::validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
            articulus::detail::require_buffer(
                v, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "v input");
            articulus::detail::require_buffer(
                a, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "a input");
            articulus::detail::require_buffer(
                tau, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "tau output");
        }
#else
        (void)Validate;
#endif
        detail::validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();

        if (model.num_mimic_joints() > 0) {
            detail::rnea_pass<true, Layout>(
                model, workspace, q, v, a, external_forces, tau, contacts);
        } else {
            detail::rnea_pass<false, Layout>(
                model, workspace, q, v, a, external_forces, tau, contacts);
        }
    }

    // clang-format off
    /**
     * @brief Inverse dynamics @f$\tau=\mathrm{RNEA}(q,v,a)@f$ for every robot in the batch.
     *
     * @tparam T Scalar type (`float` or `double`).
     * @tparam Width Pack width (defaults to the native SIMD width of `T`).
     * @param model Shared articulated model (one model for the whole batch).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`, length `nq * batch_size`.
     * @param v Velocities, same layout, length `nv * batch_size`.
     * @param a Accelerations, same layout.
     * @param external_forces Optional body-local wrenches,
     * `F[(body * 6 + component) * batch_size + env]`; `nullptr` for none.
     * @param tau Output generalized forces, `tau[coordinate * batch_size + env]`.
     *
     * @layout Coordinate-major, environment-fastest for every scalar array. Loading one force
     * component for a pack is one contiguous vector load.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* external_forces, T* tau)
    {
        rnea_impl<true>(model, workspace, q, v, a, external_forces, tau);
    }

    // clang-format off
    /**
     * @overload
     * @brief `rnea` on raw batch arrays with an explicit `Workspace` (boundary-validated when
     * validation is enabled).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, T* tau)
    {
        rnea(model, workspace, q, v, a, static_cast<const T*>(nullptr), tau);
    }

    // Batch and BatchView overloads: q, v, a, and the external wrenches come from the batch's
    // own packed storage (a Batch's own copy, or a BatchView's caller-owned state; no copy).
    template <class T, class BatchType> void rnea(const Model<T>& model, BatchType& batch)
    {
        rnea_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_data(), batch.tau_data());
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[entry * batch_size + robot]`. They add to any
     * `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* external_forces, const ContactForces<T>& contacts, T* tau)
    {
        rnea_impl<true>(model, workspace, q, v, a, external_forces, tau, &contacts);
    }

    // `simd::robot_major` runs the same algorithm on robot-major arrays,
    // `q[robot * nq + coordinate]` and `v[robot * nv + coordinate]`, inputs and outputs alike,
    // without external forces.
    namespace robot_major
    {

        template <class T, int Width>
        void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* a, T* tau)
        {
            rnea_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, v, a, static_cast<const T*>(nullptr), tau);
        }

        // With contacts: `contacts.forces[robot * force_dimension + entry]`.
        template <class T, int Width>
        void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* a, const ContactForces<T>& contacts, T* tau)
        {
            rnea_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, v, a, static_cast<const T*>(nullptr), tau, &contacts);
        }

        // With body-local wrenches in the batch's own layout,
        // `external_forces[(body * 6 + component) * batch + robot]` whatever the layout of the
        // other arrays, and contacts as above; either may be null.
        template <class T, int Width>
        void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* a, const T* external_forces, const ContactForces<T>* contacts, T* tau)
        {
            rnea_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, v, a, external_forces, tau, contacts);
        }

    } // namespace robot_major

} // namespace articulus::simd
