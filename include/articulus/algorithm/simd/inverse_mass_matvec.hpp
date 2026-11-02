#pragma once

// clang-format off
/**
 * @file inverse_mass_matvec.hpp
 * @brief Packed CPU SIMD inverse mass matrix applied to a vector, without assembling it.
 *
 * @details
 * The scalar `articulus::inverse_mass_matvec` evaluated on `Width` independent robots per
 * pack: @f$M(q)^{-1}x@f$ via `aba_jvp`'s own matrix-free solve against the position-only
 * articulated-inertia factorization `inverse_mass_matrix()` itself builds, with @f$\delta
 * q=\delta v=0@f$ so no primal `aba`/`rnea` pass runs at all. Only the value type differs from
 * the scalar backend; the recursion is the exact same shared code.
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; a failed lane's output becomes NaN, other lanes
 * are unaffected, and nothing throws.
 *
 * @see articulus::inverse_mass_matvec
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>

#include <algorithm>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void inverse_mass_matvec_pass(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* z)
        {
            auto& jvp_storage = workspace.jvp_storage();
            auto& storage = workspace.minv_storage();
            const int nv = model.nv();
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    // The residual that aba_jvp's solve would eliminate, dtau - g, is exactly x
                    // here (dq = dv = 0 makes g identically zero), so the pack's z starts as x and
                    // dtau_output/ddq_output alias it: every later write only follows reads
                    // already done with it, the same "answer buffer doubles as scratch" trick the
                    // scalar backend uses.
                    T* pack_z = const_cast<T*>(block.input(x, nv));
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    if constexpr (HasMimic) {
                        context.mimic_storage = clusters;
                    }
                    context.storage = &storage;
                    articulus::detail::algorithm_core::initialize_aba_position_only(context);
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                        articulus::detail::algorithm_core::backward_aba_clustered<false>(context);
                    } else {
                        articulus::detail::algorithm_core::backward_aba_position_only(context);
                    }

                    context.jvp_storage = &jvp_storage;
                    context.dtau_output = pack_z;
                    context.ddq_output = pack_z;
                    for (int body = 0; body < context.body_count(); ++body) {
                        context.tangent_force(body) = SpatialForce<Pack<T, Width>> { };
                    }
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(
                            context);
                    } else {
                        articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
                    }
                    context.poison(pack_z);
                    block.store(pack_z, z, nv);
                });
        }

        template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T,
            int Width>
        void inverse_mass_matvec_impl(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* z)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(x, n * model.nv(), "x input");
                articulus::detail::require_buffer(z, n * model.nv(), "z output");
            }
#else
            (void)Validate;
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                inverse_mass_matvec_pass<true, Layout>(model, workspace, q, x, z);
            } else {
                inverse_mass_matvec_pass<false, Layout>(model, workspace, q, x, z);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$z=M(q)^{-1}x@f$ directly, without assembling @f$M^{-1}@f$, for every
     * robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param x Input vector, same layout.
     * @param z Output @f$M(q)^{-1}x@f$, same layout.
     *
     * @see articulus::inverse_mass_matvec, inverse_mass_matrix, aba_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void inverse_mass_matvec(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* z)
    {
        detail::inverse_mass_matvec_impl<true>(model, workspace, q, x, z);
    }

    // `simd::robot_major` runs the same algorithm on robot-major arrays,
    // `q[robot * nq + coordinate]` and `v[robot * nv + coordinate]`, inputs and outputs alike,
    // without external forces.
    namespace robot_major
    {

        template <class T, int Width>
        void inverse_mass_matvec(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* z)
        {
            simd::detail::inverse_mass_matvec_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, x, z);
        }

    } // namespace robot_major

} // namespace articulus::simd
