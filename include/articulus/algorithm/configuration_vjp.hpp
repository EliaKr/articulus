#pragma once

// clang-format off
/**
 * @file configuration_vjp.hpp
 * @brief Reverse-mode (vector-Jacobian product) companions to `integrate`, `difference` and
 * `interpolate`.
 *
 * @details
 * The transposes of the maps of configuration_jvp.hpp: cotangents of a configuration are in
 * each joint's body tangent, in the layout of `v` (`nv` entries), so that
 * @f$\langle\bar y,\mathrm{JVP}(u)\rangle=\langle\mathrm{VJP}(\bar y),u\rangle@f$. Fixed and mimic
 * joints own no coordinates and are skipped. No workspace is needed; the cotangent input may be
 * null (zero), and the outputs may alias it.
 *
 * @see configuration_jvp.hpp, configuration_derivatives.hpp
 * @guide{math,Section "Derivatives of the configuration operations"}
 */
// clang-format on

#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Cotangents of `integrate(q, v, dt)`'s inputs for a cotangent of its output.
     *
     * @param model Articulated model.
     * @param q Configuration, length `nq` (does not enter the cotangents; kept for symmetry with
     *        `integrate_jvp`).
     * @param v Tangent velocity, length `nv`.
     * @param dt Time step (finite).
     * @param q_next_bar Cotangent of `q_next` (tangent layout of `v`), length `nv`.
     * @param q_bar Output cotangent of `q`, length `nv`.
     * @param v_bar Output cotangent of `v`, length `nv`.
     *
     * @math @f$\bar q=\mathrm{Ad}_{\mathrm{Exp}(\xi)^{-1}}^{\mathsf T}\bar q'@f$,
     * @f$\bar v=dt\,J_r(\xi)^{\mathsf T}\bar q'@f$ with @f$\xi=v\,dt@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void integrate_vjp(const ModelView<T>& model, const T* q, const T* v, T dt,
        const T* q_next_bar, T* q_bar, T* v_bar)
    {
        (void)q;
        detail::algorithm_core::integrate_vjp_strided(model, v, dt, q_next_bar, q_bar, v_bar, 1);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `integrate_vjp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void integrate_vjp(const Model<T>& model, const T* q, const T* v, T dt, const T* q_next_bar,
        T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(dt, "integration timestep");
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(q_bar, static_cast<std::size_t>(model.nv()), "q_bar output");
        detail::require_buffer(v_bar, static_cast<std::size_t>(model.nv()), "v_bar output");
#endif
        integrate_vjp(model.view(), q, v, dt, q_next_bar, q_bar, v_bar);
    }

    // clang-format off
    /**
     * @brief Cotangents of `difference(q_from, q_to)`'s inputs for a cotangent of its output.
     *
     * @param model Articulated model.
     * @param q_from Start configuration, length `nq`.
     * @param q_to End configuration, length `nq`.
     * @param v_bar Cotangent of the difference, length `nv`.
     * @param q_from_bar Output cotangent of `q_from` (tangent layout of `v`), length `nv`.
     * @param q_to_bar Output cotangent of `q_to`, length `nv`.
     *
     * @math With @f$\bar e=J_r(v)^{-\mathsf T}\bar v@f$: @f$\bar q_{\mathrm{to}}=\bar e@f$ and
     * @f$\bar q_{\mathrm{from}}=-\mathrm{Ad}_{E^{-1}}^{\mathsf T}\bar e@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void difference_vjp(const ModelView<T>& model, const T* q_from, const T* q_to,
        const T* v_bar, T* q_from_bar, T* q_to_bar)
    {
        detail::algorithm_core::difference_vjp_strided(
            model, q_from, q_to, v_bar, q_from_bar, q_to_bar, 1);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `difference_vjp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void difference_vjp(const Model<T>& model, const T* q_from, const T* q_to, const T* v_bar,
        T* q_from_bar, T* q_to_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(
            q_from_bar, static_cast<std::size_t>(model.nv()), "q_from_bar output");
        detail::require_buffer(q_to_bar, static_cast<std::size_t>(model.nv()), "q_to_bar output");
#endif
        difference_vjp(model.view(), q_from, q_to, v_bar, q_from_bar, q_to_bar);
    }

    // clang-format off
    /**
     * @brief Cotangents of `interpolate(q_from, q_to, alpha)`'s inputs for a cotangent of its
     * output.
     *
     * @param model Articulated model.
     * @param q_from Start configuration, length `nq`.
     * @param q_to End configuration, length `nq`.
     * @param alpha Interpolation parameter (finite).
     * @param q_bar Cotangent of the interpolated configuration (tangent layout of `v`), length `nv`.
     * @param q_from_bar Output cotangent of `q_from`, length `nv`.
     * @param q_to_bar Output cotangent of `q_to`, length `nv`.
     * @param alpha_bar Output cotangent of `alpha`.
     *
     * @math With @f$d=q_{\mathrm{to}}\ominus q_{\mathrm{from}}@f$: `integrate_vjp` at
     * @f$(q_{\mathrm{from}},d,\alpha)@f$ gives @f$\mathrm{Ad}^{\mathsf T}\bar q@f$ for
     * @f$q_{\mathrm{from}}@f$ and @f$\bar d=\alpha J_r(\alpha d)^{\mathsf T}\bar q@f$, which
     * `difference_vjp` takes on to both configurations; @f$\bar\alpha=\langle d,\bar q\rangle@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void interpolate_vjp(const ModelView<T>& model, const T* q_from, const T* q_to,
        T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T& alpha_bar)
    {
        detail::algorithm_core::interpolate_vjp_strided(
            model, q_from, q_to, alpha, q_bar, q_from_bar, q_to_bar, &alpha_bar, 1);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `interpolate_vjp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void interpolate_vjp(const Model<T>& model, const T* q_from, const T* q_to, T alpha,
        const T* q_bar, T* q_from_bar, T* q_to_bar, T& alpha_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(alpha, "interpolation parameter");
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(
            q_from_bar, static_cast<std::size_t>(model.nv()), "q_from_bar output");
        detail::require_buffer(q_to_bar, static_cast<std::size_t>(model.nv()), "q_to_bar output");
#endif
        interpolate_vjp(model.view(), q_from, q_to, alpha, q_bar, q_from_bar, q_to_bar, alpha_bar);
    }

} // namespace articulus
