#pragma once

// Packed counterpart of algorithm/detail/inverse_mass_matvec_factors.hpp: inverse_mass_matvec()
// keeping its factorization of M(q) (simd/detail/aba_factors.hpp), and an
// inverse_mass_matvec_vjp that starts from it (internal: articulus.torch calls the first in its
// forward and the second in its backward). The backward rebuilds only the transforms the solve
// reads.

#include <articulus/algorithm/simd/detail/aba_factors.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>

#include <cstddef>

namespace articulus::simd::detail
{

    // out = M^-1 rhs for a pack, from the factors in `context` (out holds rhs on entry).
    template <class Context, class Storage, class T>
    void solve_pack_with_factors(Context& context, Storage& jvp_storage, T* out)
    {
        context.jvp_storage = &jvp_storage;
        context.dtau_output = out;
        context.ddq_output = out;
        for (int body = 0; body < context.body_count(); ++body) {
            context.tangent_force(body) = SpatialForce<typename Context::value_type> { };
        }
        if constexpr (Context::has_mimic) {
            articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);
        } else {
            articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
        }
    }

    // inverse_mass_matvec_pass with the factorization written into `factors` (`from_factors`
    // false), or with no factorization at all, solving with the one in `factors`
    // (`from_factors` true).
    template <bool HasMimic, bool FromFactors, class T, int Width>
    void inverse_mass_matvec_factors_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* x, T* z)
    {
        auto& jvp_storage = workspace.jvp_storage();
        auto& storage = workspace.minv_storage();
        const int nv = model.nv();
        auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                // As in inverse_mass_matvec_pass: the pack's z starts as x.
                T* pack_z = const_cast<T*>(block.input(x, nv));
                KeptFactorsContext<T, Width, HasMimic> context { { model, workspace, nullptr,
                    nullptr, packed_robot, nullptr, nullptr, nullptr, nullptr } };
                context.factors = &factors;
                context.slot = worker;
                block.attach(context);
                if constexpr (HasMimic) {
                    context.mimic_storage = clusters;
                }
                context.storage = &storage;
                if constexpr (!FromFactors) {
                    articulus::detail::algorithm_core::initialize_aba_position_only(context);
                    // Every kept entry is written: the position-only initialization does not
                    // reset the joints the way initialize_aba does.
                    for (int body = 0; body < context.body_count(); ++body) {
                        context.reset_aba_joint(body);
                    }
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                        articulus::detail::algorithm_core::backward_aba_clustered<false>(context);
                    } else {
                        articulus::detail::algorithm_core::backward_aba_position_only(context);
                    }
                }
                solve_pack_with_factors(context, jvp_storage, pack_z);
                context.poison(pack_z);
                block.store(pack_z, z, nv);
            });
    }

    // inverse_mass_matvec(), also writing its factorization into `factors` (built for
    // `workspace`).
    template <class T, int Width>
    void inverse_mass_matvec_keep_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* x, T* z)
    {
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            inverse_mass_matvec_factors_pass<true, false>(model, workspace, factors, q, x, z);
        } else {
            inverse_mass_matvec_factors_pass<false, false>(model, workspace, factors, q, x, z);
        }
    }

    // inverse_mass_matvec_vjp()'s cotangents from the factorization
    // inverse_mass_matvec_keep_factors() left in `factors` for the same q, and its z.
    template <class T, int Width>
    void inverse_mass_matvec_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* z, const T* z_bar, T* q_bar, T* x_bar)
    {
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            inverse_mass_matvec_factors_pass<true, true>(
                model, workspace, factors, q, z_bar, x_bar);
        } else {
            inverse_mass_matvec_factors_pass<false, true>(
                model, workspace, factors, q, z_bar, x_bar);
        }
        auto& storage = workspace.vjp_storage();
        mass_matvec_vjp_impl<false>(
            model, workspace, q, z, x_bar, storage.mass_y.data(), q_bar, storage.mass_x_bar.data());
        const std::size_t n = static_cast<std::size_t>(workspace.batch_size()) * model.nv();
        for (std::size_t i = 0; i < n; ++i) {
            q_bar[i] = -q_bar[i];
        }
    }

} // namespace articulus::simd::detail
