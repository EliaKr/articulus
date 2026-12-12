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
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void aba_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents, T* a, T* da,
            const ContactForces<T>* contacts = nullptr,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_tau = block.input(tau, nv);
                    const T* pack_dq = dq != nullptr ? block.input(dq, nv) : nullptr;
                    const T* pack_dv = dv != nullptr ? block.input(dv, nv) : nullptr;
                    const T* pack_dtau = dtau != nullptr ? block.input(dtau, nv) : nullptr;
                    T* pack_a = block.output(nv);
                    T* pack_da = block.output(nv);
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
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = nullptr;
                    context.external_force_tangents = external_force_tangents;
                    context.param_tangents = param_tangents;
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

        template <bool Validate, class T, int Width>
        void aba_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const T* external_forces, const T* external_force_tangents, T* a, T* da,
            const ContactForces<T>* contacts = nullptr,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(v, n * model.nv(), "v input");
                articulus::detail::require_buffer(tau, n * model.nv(), "tau input");
                if (param_tangents == nullptr) {
                    articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
                    articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
                    articulus::detail::require_buffer(dtau, n * model.nv(), "dtau input");
                } else {
                    if (dq != nullptr) {
                        articulus::detail::require_buffer(dq, n * model.nv(), "dq input");
                    }
                    if (dv != nullptr) {
                        articulus::detail::require_buffer(dv, n * model.nv(), "dv input");
                    }
                    if (dtau != nullptr) {
                        articulus::detail::require_buffer(dtau, n * model.nv(), "dtau input");
                    }
                    detail::validate_simd_parameter_tangents(
                        model, workspace, *param_tangents, true);
                }
                articulus::detail::require_buffer(a, n * model.nv(), "a output");
                articulus::detail::require_buffer(da, n * model.nv(), "da output");
            }
#else
            (void)Validate;
#endif
            detail::validate_contacts(model, workspace, contacts);
            workspace.invalidate_body_state();

            if (model.num_mimic_joints() > 0) {
                aba_jvp_pass<true>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
                    external_force_tangents, a, da, contacts, param_tangents);
            } else {
                aba_jvp_pass<false>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
                    external_force_tangents, a, da, contacts, param_tangents);
            }
        }

        template <bool HasMimic, class T, int Width>
        void aba_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const TangentGroup<T>& tangents, const T* external_forces,
            T* a, T* da, const ContactForces<T>* contacts = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            const int nv = model.nv();
            const int count = tangents.count;
            const int num_packs = workspace.packed_batch_size();
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            const T* contact_tangents = tangents.d_contact_forces != nullptr
                ? tangents.d_contact_forces
                : (contacts != nullptr ? contacts->tangents : nullptr);

            // Small-batch optimization: parallelize over (pack, j) when num_packs < CPU threads.
            if constexpr (!HasMimic) {
                if (contacts == nullptr && count > 1 && num_packs <= workspace.scratch_slots()
                    && num_packs < workspace.tangent_group_thread_count(num_packs * count)) {
                    const int tg_workers = workspace.tangent_group_thread_count(num_packs * count);
                    workspace.ensure_tangent_group_workers(tg_workers);
                    auto& jvp_storage = workspace.jvp_storage(tg_workers);
                    const std::size_t u_stride = jvp_storage.tangent_u.size()
                        / static_cast<std::size_t>(jvp_storage.workers);
                    workspace.parallel_for(num_packs, [&](int packed_robot, int worker) {
                        PackBlock<T, Width> block { workspace.pack_block(worker),
                            packed_robot * Width, workspace.batch_size(),
                            workspace.pack_block_end(worker) };
                        KinematicsContext<T, Width, false, false> kin { model, workspace,
                            block.input(q, model.nq()), packed_robot, worker };
                        block.attach(kin);
                        articulus::detail::algorithm_core::compute_transforms(kin);
                        const T* pack_v = block.input(v, nv);
                        const T* pack_tau = block.input(tau, nv);
                        T* pack_a = block.output_uninitialized(nv);
                        T* pack_tmp = block.output_uninitialized(nv);
                        DynamicsContext<T, Width, false, false> context { model, workspace, pack_v,
                            nullptr, packed_robot, external_forces, nullptr, pack_tau, pack_a };
                        context.slot = worker;
                        block.attach(context);
                        articulus::detail::algorithm_core::forward_velocities(context);
                        articulus::detail::algorithm_core::aba(
                            context, workspace.root_acceleration(packed_robot));
                        block.store(pack_a, a, nv);
                        context.a_input = pack_a;
                        context.da_input = nullptr;
                        context.jvp_storage = &jvp_storage;
                        context.tau_output = pack_tmp;
                        articulus::detail::algorithm_core::aba_jvp_prepare_forces(context);
                        jvp_storage.aba_failed[static_cast<std::size_t>(packed_robot)]
                            = context.aba_failed;
                    });
                    workspace.parallel_for_tangent_group(
                        num_packs * count, [&](int task, int worker) {
                            const int packed_robot = task / count;
                            const int j = task % count;
                            PackBlock<T, Width> block { workspace.pack_block(worker),
                                packed_robot * Width, workspace.batch_size(),
                                workspace.pack_block_end(worker) };
                            const T* pack_v = block.input(v, nv);
                            const T* pack_a = block.input(a, nv);
                            T* pack_dq
                                = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                            T* pack_dv
                                = tangents.dv != nullptr ? block.output_uninitialized(nv) : nullptr;
                            T* pack_dtau = tangents.dtau != nullptr ? block.output_uninitialized(nv)
                                                                    : nullptr;
                            T* pack_da = block.output_uninitialized(nv);
                            if (pack_dq != nullptr) {
                                block.gather_group(tangents.dq, nv, count, j, pack_dq);
                            }
                            if (pack_dv != nullptr) {
                                block.gather_group(tangents.dv, nv, count, j, pack_dv);
                            }
                            if (pack_dtau != nullptr) {
                                block.gather_group(tangents.dtau, nv, count, j, pack_dtau);
                            }
                            DynamicsContext<T, Width, false, false> context { model, workspace,
                                pack_v, pack_a, packed_robot, external_forces, nullptr, pack_dtau,
                                nullptr };
                            context.slot = worker;
                            block.attach(context);
                            context.jvp_storage = &jvp_storage;
                            context.tangent_u_override = jvp_storage.tangent_u.data()
                                + static_cast<std::size_t>(worker) * u_stride;
                            context.dq_input = pack_dq;
                            context.dv_input = pack_dv;
                            context.da_input = nullptr;
                            context.external_force_tangents = tangents.d_external_forces;
                            context.param_tangents
                                = !tangents.parameters.empty() ? &tangents.parameters : nullptr;
                            context.dtau_output = pack_da;
                            context.ddq_output = pack_da;
                            context.tangent_group_count = count;
                            context.tangent_group_index = j;
                            articulus::detail::algorithm_core::aba_jvp_tangent_from_forces(context);
                            context.aba_failed
                                = jvp_storage.aba_failed[static_cast<std::size_t>(packed_robot)];
                            context.poison(pack_da);
                            block.scatter_group(pack_da, da, nv, count, j);
                        });
                    return;
                }
            }

            auto& jvp_storage = workspace.jvp_storage();
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    const T* pack_tau = block.input(tau, nv);
                    T* pack_dq = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_dv = tangents.dv != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_dtau
                        = tangents.dtau != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_a = block.output_uninitialized(nv);
                    T* pack_da = block.output_uninitialized(nv);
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
                    block.store(pack_a, a, nv);

                    // Prepare primal Newton-Euler forces once for all `count` tangents.
                    context.a_input = pack_a;
                    context.da_input = nullptr;
                    context.jvp_storage = &jvp_storage;
                    context.tau_output = pack_da;
                    articulus::detail::algorithm_core::aba_jvp_prepare_forces(context);

                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.tau_input = pack_dtau;
                    context.external_force_tangents = tangents.d_external_forces;
                    context.contact_force_tangents = contact_tangents;
                    context.param_tangents
                        = !tangents.parameters.empty() ? &tangents.parameters : nullptr;
                    context.dtau_output = pack_da;
                    context.ddq_output = pack_da;
                    context.tangent_group_count = count;
                    for (int j = 0; j < count; ++j) {
                        context.tangent_group_index = j;
                        if (pack_dq != nullptr) {
                            block.gather_group(tangents.dq, nv, count, j, pack_dq);
                        }
                        if (pack_dv != nullptr) {
                            block.gather_group(tangents.dv, nv, count, j, pack_dv);
                        }
                        if (pack_dtau != nullptr) {
                            block.gather_group(tangents.dtau, nv, count, j, pack_dtau);
                        }
                        if constexpr (HasMimic) {
                            articulus::detail::algorithm_core::
                                aba_jvp_tangent_clustered_from_forces(context);
                        } else {
                            articulus::detail::algorithm_core::aba_jvp_tangent_from_forces(context);
                        }
                        context.poison(pack_da);
                        block.scatter_group(pack_da, da, nv, count, j);
                    }
                });
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$\ddot q@f$ and its directional derivative @f$\delta\ddot q@f$ for every
     * robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[env * nq + coordinate]`.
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
     * @brief With contacts: `contacts.forces[robot * force_dimension + entry]`, and `contacts.tangents`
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

    // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
    // `contacts.tangents` in the same layout (or null).
    template <class T, int Width>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, const ContactForces<T>& contacts,
        T* a, T* da)
    {
        simd::detail::aba_jvp_impl<true>(model, workspace, q, v, tau, dq, dv, dtau,
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), a, da, &contacts);
    }

    // With body-local wrenches, `external_forces[(robot * num_bodies + body) * 6 + component]`,
    // and contacts as above; `external_force_tangents` in the wrenches' layout. Any of them may
    // be null.
    template <class T, int Width>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, const T* external_forces,
        const T* external_force_tangents, const ContactForces<T>* contacts, T* a, T* da)
    {
        simd::detail::aba_jvp_impl<true>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, a, da, contacts);
    }

    // clang-format off
    /**
     * @overload
     * @brief Multi-tangent ABA JVP: factors primal `aba` and prepares primal Newton-Euler forces
     * once per robot pack in L1 scratch, then evaluates `tangents.count` tangents per robot into
     * `da` `(batch * count, nv)`.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const TangentGroup<T>& tangents, const T* external_forces, T* a, T* da,
        const ContactForces<T>* contacts = nullptr)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD aba_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        const auto n = static_cast<std::size_t>(workspace.batch_size());
        articulus::detail::require_buffer(q, n * model.nq(), "q input");
        articulus::detail::require_buffer(v, n * model.nv(), "v input");
        articulus::detail::require_buffer(tau, n * model.nv(), "tau input");
        articulus::detail::require_buffer(a, n * model.nv(), "a output");
        articulus::detail::require_buffer(
            da, n * static_cast<std::size_t>(tangents.count) * model.nv(), "da output");
        if (!tangents.parameters.empty()) {
            detail::validate_simd_parameter_tangents(model, workspace, tangents.parameters, true);
        }
#endif
        detail::validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            detail::aba_jvp_group_pass<true>(
                model, workspace, q, v, tau, tangents, external_forces, a, da, contacts);
        } else {
            detail::aba_jvp_group_pass<false>(
                model, workspace, q, v, tau, tangents, external_forces, a, da, contacts);
        }
    }

    /** @overload */
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const TangentGroup<T>& tangents, T* a, T* da)
    {
        aba_jvp(model, workspace, q, v, tau, tangents, static_cast<const T*>(nullptr), a, da);
    }

    /** @overload @brief With optional model parameter tangents (`dq`, `dv`, `dtau` may be null). */
    template <class T, int Width = native_width_v<T>>
    void aba_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau,
        const ParameterTangents<T>& param_tangents, T* a, T* da, const T* external_forces = nullptr,
        const T* external_force_tangents = nullptr, const ContactForces<T>* contacts = nullptr)
    {
        detail::aba_jvp_impl<true>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
            external_force_tangents, a, da, contacts, &param_tangents);
    }

} // namespace articulus::simd
