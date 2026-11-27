#pragma once

// Packed counterpart of algorithm/detail/rnea_state.hpp: RNEA that keeps its per-body state for
// every robot group, and an rnea_vjp that starts from it instead of running RNEA again (internal:
// articulus.torch calls the first in its forward and the second in its backward). What is kept,
// and why, is explained there.
//
// The dynamics scratch lives per worker, so the forward copies a group's state out of it once
// the group is done, and the backward copies it back before running the reverse pass on it. Only
// the transforms and the forces are kept: the backward rebuilds the body velocities and
// accelerations from them (two cheap sweeps), which halves what goes through memory, and saves
// more than it costs only while that traffic stays small (measured).

#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>

#include <cstddef>

namespace articulus::simd::detail
{

    // RNEA's per-body transforms and forces (Xup, f) of every robot group of a batch, group-major,
    // in storage the caller owns: packs(model, workspace) packs, aligned for Pack<T, Width>.
    template <class T, int Width> struct RneaState
    {
        using pack_type = Pack<T, Width>;
        static_assert(sizeof(SpatialTransform<pack_type>) == 12 * sizeof(pack_type));
        static_assert(sizeof(SpatialForce<pack_type>) == 6 * sizeof(pack_type));
        static_assert(alignof(SpatialTransform<pack_type>) == alignof(pack_type));
        static_assert(alignof(SpatialForce<pack_type>) == alignof(pack_type));

        std::size_t bodies { };
        SpatialTransform<pack_type>* Xup { nullptr };
        SpatialForce<pack_type>* f { nullptr };

        RneaState(const Model<T>& model, const Workspace<T, Width>& workspace, pack_type* storage) :
            bodies(static_cast<std::size_t>(model.num_bodies()))
        {
            const std::size_t entries
                = static_cast<std::size_t>(workspace.packed_batch_size()) * bodies;
            Xup = reinterpret_cast<SpatialTransform<pack_type>*>(storage);
            f = reinterpret_cast<SpatialForce<pack_type>*>(Xup + entries);
        }

        // The packs of storage the state of `workspace`'s batch takes.
        static std::size_t packs(const Model<T>& model, const Workspace<T, Width>& workspace)
        {
            return 18 * static_cast<std::size_t>(workspace.packed_batch_size())
                * static_cast<std::size_t>(model.num_bodies());
        }

        std::size_t entry(int group, int body) const
        {
            return static_cast<std::size_t>(group) * bodies + static_cast<std::size_t>(body);
        }
    };

    template <bool HasMimic, class T, int Width>
    void rnea_keep_state_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        RneaState<T, Width>& state, const T* q, const T* v, const T* a, const T* external_forces,
        T* tau, const ContactForces<T>* contacts)
    {
        const ContactSetView<T> contact_arrays = contact_view(contacts);
        const int nv = model.nv();
        const int bodies = model.num_bodies();
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                const T* pack_v = block.input(v, nv);
                const T* pack_a = block.input(a, nv);
                T* pack_tau = block.output(nv);
                DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v, pack_a,
                    packed_robot, external_forces, pack_tau };
                context.slot = worker;
                block.attach(context);
                attach_contacts(context, contacts, contact_arrays);
                articulus::detail::algorithm_core::rnea(
                    context, workspace.root_acceleration(packed_robot));
                for (int body = 0; body < bodies; ++body) {
                    const std::size_t entry = state.entry(packed_robot, body);
                    state.Xup[entry] = context.xup(body);
                    state.f[entry] = context.force(body);
                }
                block.store(pack_tau, tau, nv);
            });
    }

    // rnea(), also writing its per-body state into `state` (built for `workspace`).
    template <class T, int Width>
    void rnea_keep_state(const Model<T>& model, Workspace<T, Width>& workspace,
        RneaState<T, Width>& state, const T* q, const T* v, const T* a, const T* external_forces,
        T* tau, const ContactForces<T>* contacts = nullptr)
    {
        validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            rnea_keep_state_pass<true>(
                model, workspace, state, q, v, a, external_forces, tau, contacts);
        } else {
            rnea_keep_state_pass<false>(
                model, workspace, state, q, v, a, external_forces, tau, contacts);
        }
    }

    template <bool HasMimic, class T, int Width>
    void rnea_vjp_from_state_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        const RneaState<T, Width>& state, const T* v, const T* a, const T* tau_bar,
        const T* external_forces, T* q_bar, T* v_bar, T* a_bar, const ContactForces<T>* contacts)
    {
        const ContactSetView<T> contact_arrays = contact_view(contacts);
        auto& vjp_storage = workspace.vjp_storage();
        const int nv = model.nv();
        const int bodies = model.num_bodies();
        // No kinematics: the transforms come from the state.
        workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot, int worker) {
            PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                workspace.batch_size(), workspace.pack_block_end(worker) };
            const T* pack_v = block.input(v, nv);
            const T* pack_a = block.input(a, nv);
            const T* pack_tau_bar = block.input(tau_bar, nv);
            T* pack_q_bar = block.output(nv);
            T* pack_v_bar = block.output(nv);
            T* pack_a_bar = block.output(nv);
            DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v, pack_a,
                packed_robot, external_forces, nullptr };
            context.slot = worker;
            block.attach(context);
            attach_contacts(context, contacts, contact_arrays);
            context.vjp_storage = &vjp_storage;
            for (int body = 0; body < bodies; ++body) {
                const std::size_t entry = state.entry(packed_robot, body);
                context.xup(body) = state.Xup[entry];
                context.force(body) = state.f[entry];
                context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
            }
            articulus::detail::algorithm_core::forward_velocities(context);
            articulus::detail::algorithm_core::forward_accelerations(
                context, workspace.root_acceleration(packed_robot));
            articulus::detail::algorithm_core::contact_wrenches_hook(context);
            context.tau_bar_input = pack_tau_bar;
            context.q_bar_output = pack_q_bar;
            context.v_bar_output = pack_v_bar;
            context.a_bar_output = pack_a_bar;
            articulus::detail::algorithm_core::rnea_vjp_reverse(context);
            block.store(pack_q_bar, q_bar, nv);
            block.store(pack_v_bar, v_bar, nv);
            block.store(pack_a_bar, a_bar, nv);
        });
    }

    // rnea_vjp()'s cotangents from the state rnea_keep_state() left in `state` for the same
    // (q, v, a, external_forces, contacts).
    template <class T, int Width>
    void rnea_vjp_from_state(const Model<T>& model, Workspace<T, Width>& workspace,
        const RneaState<T, Width>& state, const T* v, const T* a, const T* tau_bar,
        const T* external_forces, T* q_bar, T* v_bar, T* a_bar,
        const ContactForces<T>* contacts = nullptr)
    {
        validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            rnea_vjp_from_state_pass<true>(model, workspace, state, v, a, tau_bar, external_forces,
                q_bar, v_bar, a_bar, contacts);
        } else {
            rnea_vjp_from_state_pass<false>(model, workspace, state, v, a, tau_bar, external_forces,
                q_bar, v_bar, a_bar, contacts);
        }
    }

} // namespace articulus::simd::detail
