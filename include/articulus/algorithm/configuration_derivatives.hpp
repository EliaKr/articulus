#pragma once

// clang-format off
/**
 * @file configuration_derivatives.hpp
 * @brief Dense Jacobians of `integrate`, `difference` and `interpolate`.
 *
 * @details
 * The matrices of the maps of configuration_jvp.hpp, @f$n_v\times n_v@f$ and row-major
 * (entry @f$(r,c)@f$ at `[r * nv + c]`), with configuration tangents in each joint's body
 * tangent (the layout of `v`). They are block-diagonal over the joints; the blocks of
 * Euclidean and angle joints are identities (times @f$dt@f$, @f$\alpha@f$, ... as the case
 * may be). Prefer the JVP/VJP whenever only products are needed.
 *
 * @see configuration_jvp.hpp, configuration_vjp.hpp
 * @guide{math,Section "Derivatives of the configuration operations"}
 */
// clang-format on

#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief @f$\partial q'/\partial q@f$ and @f$\partial q'/\partial v@f$ of `integrate(q, v, dt)`.
     *
     * @param model Articulated model.
     * @param q Configuration, length `nq` (does not enter; kept for symmetry with `integrate`).
     * @param v Tangent velocity, length `nv`.
     * @param dt Time step (finite).
     * @param dq_next_dq Output @f$n_v\times n_v@f$ row-major, blocks
     *        @f$\mathrm{Ad}_{\mathrm{Exp}(v\,dt)^{-1}}@f$.
     * @param dq_next_dv Output @f$n_v\times n_v@f$ row-major, blocks @f$dt\,J_r(v\,dt)@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void integrate_derivatives(
        const ModelView<T>& model, const T* q, const T* v, T dt, T* dq_next_dq, T* dq_next_dv)
    {
        (void)q;
        detail::algorithm_core::integrate_derivatives_strided(
            model, v, dt, dq_next_dq, dq_next_dv, 1);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `integrate_derivatives(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void integrate_derivatives(
        const Model<T>& model, const T* q, const T* v, T dt, T* dq_next_dq, T* dq_next_dv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t dense = static_cast<std::size_t>(model.nv()) * model.nv();
        detail::require_finite(dt, "integration timestep");
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(dq_next_dq, dense, "dq_next_dq output");
        detail::require_buffer(dq_next_dv, dense, "dq_next_dv output");
#endif
        integrate_derivatives(model.view(), q, v, dt, dq_next_dq, dq_next_dv);
    }

    // clang-format off
    /**
     * @brief @f$\partial v/\partial q_{\mathrm{from}}@f$ and @f$\partial v/\partial q_{\mathrm{to}}@f$
     * of `difference(q_from, q_to)`.
     *
     * @param model Articulated model.
     * @param q_from Start configuration, length `nq`.
     * @param q_to End configuration, length `nq`.
     * @param dv_dq_from Output @f$n_v\times n_v@f$ row-major, blocks @f$-J_l(v)^{-1}@f$.
     * @param dv_dq_to Output @f$n_v\times n_v@f$ row-major, blocks @f$J_r(v)^{-1}@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void difference_derivatives(
        const ModelView<T>& model, const T* q_from, const T* q_to, T* dv_dq_from, T* dv_dq_to)
    {
        detail::algorithm_core::difference_derivatives_strided(
            model, q_from, q_to, dv_dq_from, dv_dq_to, 1);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `difference_derivatives(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void difference_derivatives(
        const Model<T>& model, const T* q_from, const T* q_to, T* dv_dq_from, T* dv_dq_to)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t dense = static_cast<std::size_t>(model.nv()) * model.nv();
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(dv_dq_from, dense, "dv_dq_from output");
        detail::require_buffer(dv_dq_to, dense, "dv_dq_to output");
#endif
        difference_derivatives(model.view(), q_from, q_to, dv_dq_from, dv_dq_to);
    }

    // clang-format off
    /**
     * @brief @f$\partial q/\partial q_{\mathrm{from}}@f$, @f$\partial q/\partial q_{\mathrm{to}}@f$
     * and @f$\partial q/\partial\alpha@f$ of `interpolate(q_from, q_to, alpha)`.
     *
     * @param model Articulated model.
     * @param q_from Start configuration, length `nq`.
     * @param q_to End configuration, length `nq`.
     * @param alpha Interpolation parameter (finite).
     * @param dq_dq_from Output @f$n_v\times n_v@f$ row-major.
     * @param dq_dq_to Output @f$n_v\times n_v@f$ row-major.
     * @param dq_dalpha Output, length `nv`: the tangent @f$q_{\mathrm{to}}\ominus q_{\mathrm{from}}@f$.
     *
     * @math With @f$d=q_{\mathrm{to}}\ominus q_{\mathrm{from}}@f$, per joint
     * @f$\partial q/\partial q_{\mathrm{to}}=\alpha J_r(\alpha d)J_r(d)^{-1}@f$ and
     * @f$\partial q/\partial q_{\mathrm{from}}=\mathrm{Ad}_{\mathrm{Exp}(\alpha d)^{-1}}
     * -\alpha J_r(\alpha d)J_l(d)^{-1}@f$; Euclidean blocks are @f$\alpha@f$ and @f$1-\alpha@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void interpolate_derivatives(const ModelView<T>& model, const T* q_from,
        const T* q_to, T alpha, T* dq_dq_from, T* dq_dq_to, T* dq_dalpha)
    {
        detail::algorithm_core::interpolate_derivatives_strided(
            model, q_from, q_to, alpha, dq_dq_from, dq_dq_to, dq_dalpha, 1);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `interpolate_derivatives(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void interpolate_derivatives(const Model<T>& model, const T* q_from, const T* q_to, T alpha,
        T* dq_dq_from, T* dq_dq_to, T* dq_dalpha)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t dense = static_cast<std::size_t>(model.nv()) * model.nv();
        detail::require_finite(alpha, "interpolation parameter");
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(dq_dq_from, dense, "dq_dq_from output");
        detail::require_buffer(dq_dq_to, dense, "dq_dq_to output");
        detail::require_buffer(dq_dalpha, static_cast<std::size_t>(model.nv()), "dq_dalpha output");
#endif
        interpolate_derivatives(model.view(), q_from, q_to, alpha, dq_dq_from, dq_dq_to, dq_dalpha);
    }

} // namespace articulus
