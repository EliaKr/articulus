#pragma once

// clang-format off
/**
 * @file rnea.hpp
 * @brief Packed CPU SIMD inverse dynamics.
 *
 * Generalized arrays are coordinate-major/environment-fastest; external
 * wrenches are body-major/environment-fastest and body-local.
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
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    // clang-format off
    /** @brief Compute inverse dynamics for every independent batch environment. */
    // clang-format on
    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void rnea_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            const T* a, const SpatialForce<T>* external_forces, T* tau,
            const SpatialMotion<Pack<T, Width>>& root_acceleration)
        {
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                DynamicsContext<T, Width, HasMimic> context { model, workspace, v, a, packed_robot,
                    external_forces, tau };
                articulus::detail::algorithm_core::rnea(context, root_acceleration);
            });
        }

    } // namespace detail

    template <bool Validate, class T, int Width>
    void rnea_impl(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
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
        workspace.invalidate_body_state();
        detail::compute_dynamics_kinematics(model, workspace, q);

        using P = Pack<T, Width>;
        const int packed_batch_size = workspace.packed_batch_size();
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        const SpatialMotion<P> root_acceleration { { }, { -gravity_x, -gravity_y, -gravity_z } };
        if (model.num_mimic_joints() > 0) {
            detail::rnea_pass<true>(
                model, workspace, v, a, external_forces, tau, root_acceleration);
        } else {
            detail::rnea_pass<false>(
                model, workspace, v, a, external_forces, tau, root_acceleration);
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
     * @param external_forces Optional body-local wrenches, `F[body * batch_size + env]`; `nullptr`
     * for none.
     * @param tau Output generalized forces, `tau[coordinate * batch_size + env]`.
     *
     * @layout Coordinate-major, environment-fastest for `q,v,a,tau`; body-major,
     * environment-fastest for external wrenches. Loading one coordinate for a pack is one
     * contiguous vector load.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* a, const SpatialForce<T>* external_forces, T* tau)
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
        rnea(model, workspace, q, v, a, static_cast<const SpatialForce<T>*>(nullptr), tau);
    }

    // clang-format off
    /**
     * @overload
     * @brief `rnea` on a `Batch`: reads `q`, `v`, `a`, and the external wrenches from the batch's
     * own packed storage.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, Batch<T, Width>& batch)
    {
        rnea_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_data(), batch.tau_data());
    }

    // clang-format off
    /**
     * @overload
     * @brief `rnea` on a `BatchView` over caller-owned state (no copy; `q`, `v`, `a`,).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void rnea(const Model<T>& model, BatchView<T, Width>& batch)
    {
        rnea_impl<false>(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.a_data(),
            batch.external_forces_data(), batch.tau_data());
    }

} // namespace articulus::simd
