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
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void rnea_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
            const T* external_force_tangents, T* tau, T* dtau,
            const ContactForces<T>* contacts = nullptr,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    const T* pack_dq = dq != nullptr ? block.input(dq, nv) : nullptr;
                    const T* pack_dv = dv != nullptr ? block.input(dv, nv) : nullptr;
                    const T* pack_da = da != nullptr ? block.input(da, nv) : nullptr;
                    T* pack_tau = block.output_uninitialized(nv);
                    T* pack_dtau = block.output_uninitialized(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, external_forces, pack_tau };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts(context, contacts, contact_arrays);
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    context.external_force_tangents = external_force_tangents;
                    context.param_tangents = param_tangents;
                    context.dtau_output = pack_dtau;
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::rnea_jvp(
                        context, workspace.root_acceleration(packed_robot));
                    block.store(pack_tau, tau, nv);
                    block.store(pack_dtau, dtau, nv);
                });
        }

        template <bool HasMimic, class T, int Width>
        void rnea_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const TangentGroup<T>& tangents, const T* external_forces,
            T* tau, T* dtau, const ContactForces<T>* contacts = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            const int nv = model.nv();
            const int count = tangents.count;
            const int num_packs = workspace.packed_batch_size();
            const T* contact_tangents = tangents.d_contact_forces != nullptr
                ? tangents.d_contact_forces
                : (contacts != nullptr ? contacts->tangents : nullptr);

            // Small-batch optimization: when num_packs < available CPU threads, run primal once
            // per pack into pack-indexed workspace storage, then parallelize over (pack, j).
            if (contacts == nullptr && count > 1 && num_packs <= workspace.scratch_slots()
                && num_packs < workspace.tangent_group_thread_count(num_packs * count)) {
                const int tg_workers = workspace.tangent_group_thread_count(num_packs * count);
                workspace.ensure_tangent_group_workers(tg_workers);
                auto& jvp_storage = workspace.jvp_storage(tg_workers);
                workspace.parallel_for(num_packs, [&](int packed_robot, int worker) {
                    PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                        workspace.batch_size(), workspace.pack_block_end(worker) };
                    KinematicsContext<T, Width, HasMimic, false> kin { model, workspace,
                        block.input(q, model.nq()), packed_robot, worker };
                    block.attach(kin);
                    articulus::detail::algorithm_core::compute_transforms(kin);
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    T* pack_tau = block.output_uninitialized(nv);
                    DynamicsContext<T, Width, HasMimic, false> context { model, workspace, pack_v,
                        pack_a, packed_robot, external_forces, pack_tau };
                    context.slot = worker;
                    block.attach(context);
                    articulus::detail::algorithm_core::rnea(
                        context, workspace.root_acceleration(packed_robot));
                    block.store(pack_tau, tau, nv);
                });
                workspace.parallel_for_tangent_group(num_packs * count, [&](int task, int worker) {
                    const int packed_robot = task / count;
                    const int j = task % count;
                    PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                        workspace.batch_size(), workspace.pack_block_end(worker) };
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    T* pack_dq = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_dv = tangents.dv != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_da = tangents.da != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_dtau = block.output_uninitialized(nv);
                    if (pack_dq != nullptr) {
                        block.gather_group(tangents.dq, nv, count, j, pack_dq);
                    }
                    if (pack_dv != nullptr) {
                        block.gather_group(tangents.dv, nv, count, j, pack_dv);
                    }
                    if (pack_da != nullptr) {
                        block.gather_group(tangents.da, nv, count, j, pack_da);
                    }
                    DynamicsContext<T, Width, HasMimic, false> context { model, workspace, pack_v,
                        pack_a, packed_robot, external_forces, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.jvp_storage = &jvp_storage;
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    context.external_force_tangents = tangents.d_external_forces;
                    context.param_tangents
                        = !tangents.parameters.empty() ? &tangents.parameters : nullptr;
                    context.dtau_output = pack_dtau;
                    context.tangent_group_count = count;
                    context.tangent_group_index = j;
                    articulus::detail::algorithm_core::rnea_jvp_tangent(context);
                    block.scatter_group(pack_dtau, dtau, nv, count, j);
                });
                return;
            }

            auto& jvp_storage = workspace.jvp_storage();
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_a = block.input(a, nv);
                    T* pack_dq = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_dv = tangents.dv != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_da = tangents.da != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_tau = block.output_uninitialized(nv);
                    T* pack_dtau = block.output_uninitialized(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, external_forces, pack_tau };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts(context, contacts, contact_arrays);
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::rnea(
                        context, workspace.root_acceleration(packed_robot));
                    block.store(pack_tau, tau, nv);

                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    context.external_force_tangents = tangents.d_external_forces;
                    context.contact_force_tangents = contact_tangents;
                    context.param_tangents
                        = !tangents.parameters.empty() ? &tangents.parameters : nullptr;
                    context.dtau_output = pack_dtau;
                    context.tangent_group_count = count;
                    for (int j = 0; j < count; ++j) {
                        context.tangent_group_index = j;
                        if (pack_dq != nullptr) {
                            block.gather_group(tangents.dq, nv, count, j, pack_dq);
                        }
                        if (pack_dv != nullptr) {
                            block.gather_group(tangents.dv, nv, count, j, pack_dv);
                        }
                        if (pack_da != nullptr) {
                            block.gather_group(tangents.da, nv, count, j, pack_da);
                        }
                        articulus::detail::algorithm_core::rnea_jvp_tangent(context);
                        block.scatter_group(pack_dtau, dtau, nv, count, j);
                    }
                });
        }

        template <bool Validate, class T, int Width>
        void rnea_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
            const T* external_force_tangents, T* tau, T* dtau,
            const ContactForces<T>* contacts = nullptr,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(v, n * model.nv(), "v input");
                articulus::detail::require_buffer(a, n * model.nv(), "a input");
                if (param_tangents == nullptr) {
                    articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
                    articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
                    articulus::detail::require_buffer(da, n * model.nv(), "da input");
                } else {
                    if (dq != nullptr) {
                        articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
                    }
                    if (dv != nullptr) {
                        articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
                    }
                    if (da != nullptr) {
                        articulus::detail::require_buffer(da, n * model.nv(), "da input");
                    }
                    validate_simd_parameter_tangents(model, workspace, *param_tangents, true);
                }
                articulus::detail::require_buffer(tau, n * model.nv(), "tau output");
                articulus::detail::require_buffer(dtau, n * model.nv(), "dtau output");
            }
#else
            (void)Validate;
#endif
            validate_contacts(model, workspace, contacts);
            workspace.invalidate_body_state();

            if (model.num_mimic_joints() > 0) {
                rnea_jvp_pass<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
                    external_force_tangents, tau, dtau, contacts, param_tangents);
            } else {
                rnea_jvp_pass<false>(model, workspace, q, v, a, dq, dv, da, external_forces,
                    external_force_tangents, tau, dtau, contacts, param_tangents);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\tau@f$ and its directional derivative @f$\delta\tau@f$ for every robot
     * in the batch.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[env * nq + coordinate]`.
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
        detail::rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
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
     * @brief With contacts: `contacts.forces[robot * force_dimension + entry]`, and `contacts.tangents`
     * in the same layout (or null). They add to any `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
        const T* external_force_tangents, const ContactForces<T>& contacts, T* tau, T* dtau)
    {
        detail::rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau, &contacts);
    }

    // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
    // `contacts.tangents` in the same layout (or null).
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, const ContactForces<T>& contacts, T* tau,
        T* dtau)
    {
        detail::rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da,
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tau, dtau, &contacts);
    }

    // With body-local wrenches, `external_forces[(robot * num_bodies + body) * 6 + component]`,
    // and contacts as above; `external_force_tangents` in the wrenches' layout. Any of them may
    // be null.
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da, const T* external_forces,
        const T* external_force_tangents, const ContactForces<T>* contacts, T* tau, T* dtau)
    {
        detail::rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau, contacts);
    }

    // clang-format off
    /**
     * @overload
     * @brief Multi-tangent RNEA JVP: runs primal `rnea` once per robot pack in L1 scratch and
     * evaluates `tangents.count` tangent directions per robot into `dtau` `(batch * count, nv)`.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const TangentGroup<T>& tangents, const T* external_forces, T* tau, T* dtau,
        const ContactForces<T>* contacts = nullptr)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD rnea_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        const auto n = static_cast<std::size_t>(workspace.batch_size());
        articulus::detail::require_buffer(q, n * model.nq(), "q input");
        articulus::detail::require_buffer(v, n * model.nv(), "v input");
        articulus::detail::require_buffer(a, n * model.nv(), "a input");
        articulus::detail::require_buffer(tau, n * model.nv(), "tau output");
        articulus::detail::require_buffer(
            dtau, n * static_cast<std::size_t>(tangents.count) * model.nv(), "dtau output");
        if (!tangents.parameters.empty()) {
            detail::validate_simd_parameter_tangents(model, workspace, tangents.parameters, true);
        }
#endif
        detail::validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            detail::rnea_jvp_group_pass<true>(
                model, workspace, q, v, a, tangents, external_forces, tau, dtau, contacts);
        } else {
            detail::rnea_jvp_group_pass<false>(
                model, workspace, q, v, a, tangents, external_forces, tau, dtau, contacts);
        }
    }

    /** @overload */
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const TangentGroup<T>& tangents, T* tau, T* dtau)
    {
        rnea_jvp(model, workspace, q, v, a, tangents, static_cast<const T*>(nullptr), tau, dtau);
    }

    /** @overload @brief With optional model parameter tangents (`dq`, `dv`, `da` may be null). */
    template <class T, int Width = native_width_v<T>>
    void rnea_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const T* dq, const T* dv, const T* da,
        const ParameterTangents<T>& param_tangents, T* tau, T* dtau,
        const T* external_forces = nullptr, const T* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::rnea_jvp_impl<true>(model, workspace, q, v, a, dq, dv, da, external_forces,
            external_force_tangents, tau, dtau, contacts, &param_tangents);
    }

} // namespace articulus::simd
