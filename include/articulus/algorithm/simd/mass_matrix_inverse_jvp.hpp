#pragma once

// clang-format off
/**
 * @file mass_matrix_inverse_jvp.hpp
 * @brief Packed CPU SIMD inverse mass matrix applied to a vector, without assembling it.
 *
 * @details
 * The scalar `articulus::mass_matrix_inverse_jvp` evaluated on `Width` independent robots per
 * pack: @f$M(q)^{-1}x@f$ via `aba_jvp`'s own matrix-free solve against the position-only
 * articulated-inertia factorization `mass_matrix_inverse()` itself builds, with @f$\delta
 * q=\delta v=0@f$ so no primal `aba`/`rnea` pass runs at all. Only the value type differs from
 * the scalar backend; the recursion is the exact same shared code.
 *
 * @failure Positivity of the joint-space inertia is checked only when
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION` is on; a failed lane's output becomes NaN, other lanes
 * are unaffected, and nothing throws.
 *
 * @see articulus::mass_matrix_inverse_jvp
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/mass_matrix_inverse.hpp>

#include <algorithm>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void mass_matrix_inverse_jvp_pass(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* x, T* Mx)
        {
            auto& jvp_storage = workspace.jvp_storage();
            auto& storage = workspace.minv_storage();

            // The residual that aba_jvp's solve would eliminate, dtau - g, is exactly x
            // here (dq = dv = 0 makes g identically zero): copy it into Mx once, up
            // front over the whole batch, and alias dtau_output/ddq_output to the same
            // buffer inside each lane's job below (every later write only follows reads
            // already done with it, the same "answer buffer doubles as scratch" trick
            // the scalar backend uses).
            const std::size_t count = static_cast<std::size_t>(workspace.batch_size()) * model.nv();
            std::copy(x, x + count, Mx);

            if constexpr (HasMimic) {
                auto& clusters = workspace.mimic_storage();
                workspace.parallel_for(
                    workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                        DynamicsContext<T, Width, true> context { model, workspace, nullptr,
                            nullptr, packed_robot, nullptr, nullptr, nullptr, nullptr };
                        context.storage = &storage;
                        context.mimic_storage = &clusters;
                        context.slot = worker;
                        articulus::detail::algorithm_core::initialize_aba_position_only(context);
                        articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                        articulus::detail::algorithm_core::backward_aba_clustered<false>(context);

                        context.jvp_storage = &jvp_storage;
                        context.dtau_output = Mx;
                        context.ddq_output = Mx;
                        for (int body = 0; body < context.body_count(); ++body) {
                            context.tangent_force(body) = SpatialForce<Pack<T, Width>> { };
                        }
                        articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(
                            context);
                        context.poison(Mx);
                    });
            } else {
                workspace.parallel_for(
                    workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                        DynamicsContext<T, Width> context { model, workspace, nullptr, nullptr,
                            packed_robot, nullptr, nullptr, nullptr, nullptr };
                        context.storage = &storage;
                        context.slot = worker;
                        articulus::detail::algorithm_core::initialize_aba_position_only(context);
                        articulus::detail::algorithm_core::backward_aba_position_only(context);

                        context.jvp_storage = &jvp_storage;
                        context.dtau_output = Mx;
                        context.ddq_output = Mx;
                        for (int body = 0; body < context.body_count(); ++body) {
                            context.tangent_force(body) = SpatialForce<Pack<T, Width>> { };
                        }
                        articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
                        context.poison(Mx);
                    });
            }
        }

        template <bool Validate, class T, int Width>
        void mass_matrix_inverse_jvp_impl(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* Mx)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(x, n * model.nv(), "x input");
                articulus::detail::require_buffer(Mx, n * model.nv(), "Mx output");
            }
#else
            (void)Validate;
#endif
            workspace.invalidate_body_state();
            detail::compute_dynamics_kinematics(model, workspace, q);
            if (model.num_mimic_joints() > 0) {
                mass_matrix_inverse_jvp_pass<true>(model, workspace, x, Mx);
            } else {
                mass_matrix_inverse_jvp_pass<false>(model, workspace, x, Mx);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$Mx=M(q)^{-1}x@f$ directly, without assembling @f$M^{-1}@f$, for every
     * robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param x Input vector, same layout.
     * @param Mx Output @f$M(q)^{-1}x@f$, same layout.
     *
     * @see articulus::mass_matrix_inverse_jvp, mass_matrix_inverse, aba_jvp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void mass_matrix_inverse_jvp(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* Mx)
    {
        detail::mass_matrix_inverse_jvp_impl<true>(model, workspace, q, x, Mx);
    }

} // namespace articulus::simd
