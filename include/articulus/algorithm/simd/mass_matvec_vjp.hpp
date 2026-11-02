#pragma once

// clang-format off
/**
 * @file mass_matvec_vjp.hpp
 * @brief Packed CPU SIMD reverse-mode (VJP) companions to mass_matvec/inverse_mass_matvec.
 *
 * @details
 * The scalar `articulus::mass_matvec_vjp`/`articulus::inverse_mass_matvec_vjp` evaluated on `Width` independent
 * robots per pack: see `articulus/algorithm/mass_matvec_vjp.hpp` for the derivation (both are built
 * entirely out of `rnea_vjp`/`inverse_mass_matvec` reuse, no new math). Only the value type differs from the
 * scalar backend, and the recursion (`articulus::detail::algorithm_core::rnea_vjp`,
 * `solve_mass_from_aba_factors`/`solve_mass_clustered_from_aba_factors`) is the exact same shared
 * code, including its mimic support.
 *
 * @hint
 * The scratch lives in the workspace's `VjpStorage`, allocated by the first VJP call.
 *
 * @see articulus::mass_matvec_vjp, articulus::inverse_mass_matvec_vjp
 */
// clang-format on

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>

#include <algorithm>

namespace articulus::simd
{

    namespace detail
    {

        // Runs rnea_vjp (primal rnea() + its own reverse pass) twice in the same worker job, at
        // (q, v=0, a=x) seeded with y_bar into (y, q_bar, discard, x_bar), then at (q, v=0, a=0)
        // seeded with the same y_bar into (tau0, q_bar0, discard, discard), and combines
        // y -= tau0 and q_bar -= q_bar0; see articulus::mass_matvec_vjp for the identity.
        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void mass_matvec_vjp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar)
        {
            auto& vjp_storage = workspace.vjp_storage();
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            const std::size_t entries = static_cast<std::size_t>(nv) * Width;
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_x = block.input(x, nv);
                    const T* pack_y_bar = block.input(y_bar, nv);
                    const T* pack_zero = block.output(nv);
                    T* pack_y = block.output(nv);
                    T* pack_q_bar = block.output(nv);
                    T* pack_x_bar = block.output(nv);
                    T* pack_tau0 = block.output(nv);
                    T* pack_q_bar0 = block.output(nv);
                    T* pack_discard = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_zero,
                        pack_x, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.vjp_storage = &vjp_storage;
                    context.tau_bar_input = pack_y_bar;
                    context.tau_output = pack_y;
                    context.q_bar_output = pack_q_bar;
                    context.v_bar_output = pack_discard;
                    context.a_bar_output = pack_x_bar;
                    for (int body = 0; body < bodies; ++body) {
                        context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                    }
                    articulus::detail::algorithm_core::rnea_vjp(
                        context, workspace.root_acceleration(packed_robot));

                    context.a_input = pack_zero;
                    context.tau_output = pack_tau0;
                    context.q_bar_output = pack_q_bar0;
                    context.v_bar_output = pack_discard;
                    context.a_bar_output = pack_discard;
                    for (int body = 0; body < bodies; ++body) {
                        context.velocity_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.acceleration_cotangent(body) = SpatialForce<Pack<T, Width>> { };
                        context.force_cotangent(body) = SpatialMotion<Pack<T, Width>> { };
                    }
                    articulus::detail::algorithm_core::rnea_vjp(
                        context, workspace.root_acceleration(packed_robot));

                    for (std::size_t entry = 0; entry < entries; ++entry) {
                        pack_y[entry] -= pack_tau0[entry];
                        pack_q_bar[entry] -= pack_q_bar0[entry];
                    }
                    block.store(pack_y, y, nv);
                    block.store(pack_q_bar, q_bar, nv);
                    block.store(pack_x_bar, x_bar, nv);
                });
        }

        template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T,
            int Width>
        void mass_matvec_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(x, n * model.nv(), "x input");
                articulus::detail::require_buffer(y_bar, n * model.nv(), "y_bar input");
                articulus::detail::require_buffer(y, n * model.nv(), "y output");
                articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
                articulus::detail::require_buffer(x_bar, n * model.nv(), "x_bar output");
            }
#else
            (void)Validate;
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                mass_matvec_vjp_pass<true, Layout>(model, workspace, q, x, y_bar, y, q_bar, x_bar);
            } else {
                mass_matvec_vjp_pass<false, Layout>(model, workspace, q, x, y_bar, y, q_bar, x_bar);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$y=M(q)x@f$ and the cotangents @f$(\bar q,\bar x)@f$ of a given @f$\bar
     * y@f$, for every robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param x Input vector, same layout.
     * @param y_bar Cotangent on `y`, same layout.
     * @param y Output @f$y=M(q)x@f$, same layout (same as `mass_matvec(..., x, y)`).
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), same layout.
     * @param x_bar Output cotangent on `x`, same layout.
     *
     * @see articulus::mass_matvec_vjp, mass_matvec, inverse_mass_matvec_vjp, rnea_vjp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void mass_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar)
    {
        detail::mass_matvec_vjp_impl<true>(model, workspace, q, x, y_bar, y, q_bar, x_bar);
    }

    namespace detail
    {

        template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T,
            int Width>
        void inverse_mass_matvec_vjp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* x, const T* z_bar, T* z, T* q_bar, T* x_bar)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(x, n * model.nv(), "x input");
                articulus::detail::require_buffer(z_bar, n * model.nv(), "z_bar input");
                articulus::detail::require_buffer(z, n * model.nv(), "z output");
                articulus::detail::require_buffer(q_bar, n * model.nv(), "q_bar output");
                articulus::detail::require_buffer(x_bar, n * model.nv(), "x_bar output");
            }
#else
            (void)Validate;
#endif
            const std::size_t n = static_cast<std::size_t>(workspace.batch_size()) * model.nv();
            inverse_mass_matvec_impl<false, Layout>(model, workspace, q, x, z);
            inverse_mass_matvec_impl<false, Layout>(model, workspace, q, z_bar, x_bar);
            auto& storage = workspace.vjp_storage();
            mass_matvec_vjp_impl<false, Layout>(model, workspace, q, z, x_bar,
                storage.mass_y.data(), q_bar, storage.mass_x_bar.data());
            for (std::size_t i = 0; i < n; ++i) {
                q_bar[i] = -q_bar[i];
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$z=M(q)^{-1}x@f$ and the cotangents @f$(\bar q,\bar x)@f$ of a given
     * @f$\bar z@f$, for every robot in the batch.
     *
     * @param model Shared articulated model (mimic joints are supported).
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param x Input vector, same layout.
     * @param z_bar Cotangent on `z`, same layout.
     * @param z Output @f$z=M(q)^{-1}x@f$, same layout (same as `inverse_mass_matvec(..., x, z)`).
     * @param q_bar Output cotangent on `q` (same tangent layout as `v`), same layout.
     * @param x_bar Output cotangent on `x`, same layout.
     *
     * @see articulus::inverse_mass_matvec_vjp, inverse_mass_matvec, mass_matvec_vjp, aba_vjp
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void inverse_mass_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* x, const T* z_bar, T* z, T* q_bar, T* x_bar)
    {
        detail::inverse_mass_matvec_vjp_impl<true>(model, workspace, q, x, z_bar, z, q_bar, x_bar);
    }

    // `simd::robot_major` runs the same algorithms on robot-major arrays, as in `mass_matvec.hpp`.
    namespace robot_major
    {

        template <class T, int Width>
        void mass_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* x, const T* y_bar, T* y, T* q_bar, T* x_bar)
        {
            simd::detail::mass_matvec_vjp_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, x, y_bar, y, q_bar, x_bar);
        }

        template <class T, int Width>
        void inverse_mass_matvec_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* x, const T* z_bar, T* z, T* q_bar, T* x_bar)
        {
            simd::detail::inverse_mass_matvec_vjp_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, x, z_bar, z, q_bar, x_bar);
        }

    } // namespace robot_major

} // namespace articulus::simd
