#pragma once

// Packed counterpart of algorithm/detail/aba_factors.hpp: ABA that keeps its factorization of
// M(q) for every robot group, and an aba_vjp that starts from it instead of running ABA again
// (internal: articulus.torch calls the first in its forward and the second in its backward).
// What is kept, and why that is enough, is explained there.
//
// The dynamics scratch lives per worker (a group's factors are overwritten by the next group the
// worker runs), so the kept factors go to their own per-group arrays: KeptFactorsContext is the
// ordinary pass context with only the factor accessors pointed at them.

#include <articulus/algorithm/simd/aba_vjp.hpp>

#include <cstddef>
#include <limits>

namespace articulus::simd::detail
{

    // ABA's factorization of M(q) for every robot group of a batch, in the Workspace's layout
    // (articulated_U_index / articulated_D_index / body_index of the group), in storage the
    // caller owns: packs(model, workspace) packs, aligned for Pack<T, Width>.
    template <class T, int Width> struct AbaFactors
    {
        using pack_type = Pack<T, Width>;
        // The storage holds packs; U and the mimic forces are read as forces of packs.
        static_assert(sizeof(SpatialForce<pack_type>) == 6 * sizeof(pack_type));
        static_assert(alignof(SpatialForce<pack_type>) == alignof(pack_type));

        std::size_t U_count { };
        std::size_t D_count { };
        std::size_t bodies { };
        std::size_t K { };
        std::size_t K2 { };
        SpatialForce<pack_type>* U { nullptr };
        pack_type* D_factor { nullptr };
        pack_type* D_inverse_scalar { nullptr };
        SpatialForce<pack_type>* mimic_ub { nullptr };
        SpatialForce<pack_type>* mimic_ustar { nullptr };
        pack_type* mimic_dstar { nullptr };

        // Not thread-safe (a mimic model sets up the workspace's cluster scratch).
        AbaFactors(const Model<T>& model, Workspace<T, Width>& workspace, pack_type* storage) :
            AbaFactors(model, workspace)
        {
            const auto groups = static_cast<std::size_t>(workspace.packed_batch_size());
            pack_type* next = storage;
            const auto take = [&](std::size_t count) {
                pack_type* begin = next;
                next += count;
                return begin;
            };
            U = reinterpret_cast<SpatialForce<pack_type>*>(take(groups * U_count * 6));
            D_factor = take(groups * D_count);
            D_inverse_scalar = take(groups * bodies);
            mimic_ub = reinterpret_cast<SpatialForce<pack_type>*>(take(groups * K * 6));
            mimic_ustar = reinterpret_cast<SpatialForce<pack_type>*>(take(groups * K * 6));
            mimic_dstar = take(groups * K2);
        }

        // The packs of storage the factors of `workspace`'s batch take.
        static std::size_t packs(const Model<T>& model, Workspace<T, Width>& workspace)
        {
            const AbaFactors sizes(model, workspace);
            return static_cast<std::size_t>(workspace.packed_batch_size())
                * (6 * sizes.U_count + sizes.D_count + sizes.bodies + 12 * sizes.K + sizes.K2);
        }

    private:
        AbaFactors(const Model<T>& model, Workspace<T, Width>& workspace) :
            U_count(workspace.articulated_U_count()),
            D_count(workspace.articulated_D_count()),
            bodies(static_cast<std::size_t>(model.num_bodies()))
        {
            if (model.num_mimic_joints() > 0) {
                const auto& clusters = workspace.mimic_storage();
                K = clusters.K;
                K2 = clusters.K2;
            }
        }
    };

    template <class T, int Width, bool HasMimic>
    struct KeptFactorsContext : DynamicsPassContext<T, Width, HasMimic>
    {
        using Base = DynamicsPassContext<T, Width, HasMimic>;
        using typename Base::value_type;

        AbaFactors<T, Width>* factors { nullptr };

        SpatialForce<value_type>& articulated_U(int body, int column)
        {
            return factors
                ->U[this->workspace.articulated_U_index(body, column, this->packed_robot)];
        }

        void set_articulated_U(int body, int column, const SpatialForce<value_type>& value)
        {
            articulated_U(body, column) = value;
        }

        value_type articulated_D_factor(int body, int row, int column) const
        {
            return factors->D_factor[this->workspace.articulated_D_index(
                body, row, column, this->packed_robot)];
        }

        void set_articulated_D_factor(int body, int row, int column, value_type value)
        {
            factors->D_factor[this->workspace.articulated_D_index(
                body, row, column, this->packed_robot)] = value;
        }

        value_type articulated_D_inverse_scalar(int body) const
        {
            return factors->D_inverse_scalar[this->workspace.body_index(body, this->packed_robot)];
        }

        void set_articulated_D_inverse_scalar(int body, value_type value)
        {
            factors->D_inverse_scalar[this->workspace.body_index(body, this->packed_robot)] = value;
        }

        // The base's reset_aba_joint, through the accessors above.
        void reset_aba_joint(int body)
        {
            const int dimension = this->joint_dimension(body);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    set_articulated_D_factor(body, row, column, value_type { });
                }
                set_articulated_U(body, row, SpatialForce<value_type> { });
                this->set_articulated_u(body, row, value_type { });
            }
            set_articulated_D_inverse_scalar(body, value_type { });
        }

        SpatialForce<value_type>* mimic_ub() const
        {
            return factors->mimic_ub + this->packed_robot * factors->K;
        }

        SpatialForce<value_type>* mimic_ustar() const
        {
            return factors->mimic_ustar + this->packed_robot * factors->K;
        }

        value_type* mimic_dstar() const
        {
            return factors->mimic_dstar + this->packed_robot * factors->K2;
        }
    };

    template <bool HasMimic, class T, int Width>
    void aba_keep_factors_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau,
        const T* external_forces, T* a, const ContactForces<T>* contacts)
    {
        const ContactSetView<T> contact_arrays = contact_view(contacts);
        const int nv = model.nv();
        auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                const T* pack_v = block.input(v, nv);
                const T* pack_tau = block.input(tau, nv);
                T* pack_a = block.output(nv);
                KeptFactorsContext<T, Width, HasMimic> context { { model, workspace, pack_v,
                    nullptr, packed_robot, external_forces, nullptr, pack_tau, pack_a } };
                context.factors = &factors;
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
            });
    }

    // aba(), also writing its factorization into `factors` (built for `workspace`).
    template <class T, int Width>
    void aba_keep_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau,
        const T* external_forces, T* a, const ContactForces<T>* contacts = nullptr)
    {
        validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            aba_keep_factors_pass<true>(
                model, workspace, factors, q, v, tau, external_forces, a, contacts);
        } else {
            aba_keep_factors_pass<false>(
                model, workspace, factors, q, v, tau, external_forces, a, contacts);
        }
    }

    template <bool HasMimic, class T, int Width>
    void aba_vjp_from_factors_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, const T* a,
        const T* a_bar, const T* external_forces, T* tau_bar, T* q_bar, T* v_bar,
        const ContactForces<T>* contacts)
    {
        const ContactSetView<T> contact_arrays = contact_view(contacts);
        auto& jvp_storage = workspace.jvp_storage();
        auto& vjp_storage = workspace.vjp_storage();
        const int nv = model.nv();
        const int bodies = model.num_bodies();
        auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                const T* pack_v = block.input(v, nv);
                const T* pack_tau = block.input(tau, nv);
                const T* pack_a = block.input(a, nv);
                const T* pack_a_bar = block.input(a_bar, nv);
                T* pack_tau_bar = block.output(nv);
                T* pack_q_bar = block.output(nv);
                T* pack_v_bar = block.output(nv);
                // See aba_vjp_pass: read and updated, so it must not alias tau_bar.
                T* pack_discard = block.output(nv);
                KeptFactorsContext<T, Width, HasMimic> context { { model, workspace, pack_v, pack_a,
                    packed_robot, external_forces, nullptr, pack_tau, nullptr } };
                context.factors = &factors;
                context.slot = worker;
                block.attach(context);
                attach_contacts(context, contacts, contact_arrays);
                if constexpr (HasMimic) {
                    context.mimic_storage = clusters;
                }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                // The lanes the forward poisoned (see finish_aba: a NaN) stay poisoned here.
                const T infinity = std::numeric_limits<T>::infinity();
                for (int dof = 0; dof < nv; ++dof) {
                    const Pack<T, Width> value
                        = load_coordinate<T, Width>(pack_a, dof, context.io_batch_size, 0);
                    context.aba_failed
                        = context.aba_failed || !((value < infinity) || (value > -infinity));
                }
#endif
                articulus::detail::algorithm_core::forward_velocities(context);
                articulus::detail::algorithm_core::contact_wrenches_hook(context);
                articulus::detail::algorithm_core::forward_accelerations(
                    context, workspace.root_acceleration(packed_robot));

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
                if constexpr (HasMimic) {
                    articulus::detail::algorithm_core::aba_vjp_reverse_clustered(context);
                } else {
                    articulus::detail::algorithm_core::aba_vjp_reverse(context);
                }
                context.poison(pack_tau_bar);
                context.poison(pack_q_bar);
                context.poison(pack_v_bar);
                block.store(pack_tau_bar, tau_bar, nv);
                block.store(pack_q_bar, q_bar, nv);
                block.store(pack_v_bar, v_bar, nv);
            });
    }

    // aba_vjp()'s cotangents from the factorization aba_keep_factors() left in `factors` for the
    // same (q, v, tau, external_forces, contacts), and its output `a`.
    template <class T, int Width>
    void aba_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, const T* a,
        const T* a_bar, const T* external_forces, T* tau_bar, T* q_bar, T* v_bar,
        const ContactForces<T>* contacts = nullptr)
    {
        validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            aba_vjp_from_factors_pass<true>(model, workspace, factors, q, v, tau, a, a_bar,
                external_forces, tau_bar, q_bar, v_bar, contacts);
        } else {
            aba_vjp_from_factors_pass<false>(model, workspace, factors, q, v, tau, a, a_bar,
                external_forces, tau_bar, q_bar, v_bar, contacts);
        }
    }

} // namespace articulus::simd::detail
