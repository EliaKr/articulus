#pragma once

// clang-format off
/**
 * @file configuration_jvp.hpp
 * @brief Forward-mode (Jacobian-vector product) companions to `integrate`, `difference` and
 * `interpolate`.
 *
 * @details
 * Tangents of a configuration are in each joint's body tangent, in the layout of `v` (`nv`
 * entries), with the right increment @f$q\oplus\delta=q\,\mathrm{Exp}(\delta)@f$ used by every
 * derivative of the library. The maps are block-diagonal over the joints; Euclidean and angle
 * joints are identities. Fixed and mimic joints own no coordinates and are skipped, as by the
 * values. No workspace is needed; tangent inputs may be null (zero) and the value outputs null
 * (not computed); outputs may alias the matching inputs.
 *
 * @math Per joint, with @f$\xi=v\,dt@f$, @f$E=q_0^{-1}q_1@f$ and @f$d=\mathrm{Log}(E)@f$:
 * @f[
 *   \delta q'=\mathrm{Ad}_{\mathrm{Exp}(\xi)^{-1}}\delta q+dt\,J_r(\xi)\,\delta v,\qquad
 *   \delta d=J_r(d)^{-1}\bigl(\delta q_1-\mathrm{Ad}_{E^{-1}}\delta q_0\bigr),
 * @f]
 * and for @f$q(\alpha)=q_0\,\mathrm{Exp}(\alpha d)@f$,
 * @f$\delta q=\mathrm{Ad}_{\mathrm{Exp}(\alpha d)^{-1}}\delta q_0+\alpha J_r(\alpha d)\,\delta d
 * +d\,\delta\alpha@f$ (@f$J_r(x)x=x@f$).
 *
 * @see configuration_vjp.hpp, configuration_derivatives.hpp
 * @guide{math,Section "Derivatives of the configuration operations"}
 */
// clang-format on

#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Compute `integrate(q, v, dt)` and its directional derivative.
     *
     * @param model Articulated model.
     * @param q Configuration, length `nq`.
     * @param v Tangent velocity, length `nv`.
     * @param dt Time step (finite).
     * @param dq Tangent direction for `q` (tangent layout of `v`), length `nv`.
     * @param dv Tangent direction for `v`, length `nv`.
     * @param q_next Output configuration, length `nq` (may alias `q`; null to skip the value).
     * @param dq_next Output tangent of `q_next`, length `nv` (may alias `dq` or `dv`).
     *
     * @math @f$\delta q'=\mathrm{Ad}_{\mathrm{Exp}(v\,dt)^{-1}}\delta q+dt\,J_r(v\,dt)\,\delta v@f$
     * per joint; `q` itself does not enter the tangent.
     * @complexity @f$O(N_b)@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void integrate_jvp(const ModelView<T>& model, const T* q, const T* v, T dt,
        const T* dq, const T* dv, T* q_next, T* dq_next)
    {
        detail::algorithm_core::integrate_jvp(model, q, v, dt, dq, dv, q_next, dq_next);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `integrate_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void integrate_jvp(const Model<T>& model, const T* q, const T* v, T dt, const T* dq,
        const T* dv, T* q_next, T* dq_next)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(dt, "integration timestep");
        if (q_next != nullptr) {
            detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        }
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(dq_next, static_cast<std::size_t>(model.nv()), "dq output");
#endif
        integrate_jvp(model.view(), q, v, dt, dq, dv, q_next, dq_next);
    }

    // clang-format off
    /**
     * @brief Compute `difference(q_from, q_to)` and its directional derivative.
     *
     * @param model Articulated model.
     * @param q_from Start configuration, length `nq`.
     * @param q_to End configuration, length `nq`.
     * @param dq_from Tangent direction for `q_from` (tangent layout of `v`), length `nv`.
     * @param dq_to Tangent direction for `q_to`, length `nv`.
     * @param v Output tangent `difference(q_from, q_to)`, length `nv` (null to skip it).
     * @param dv Output tangent of `v`, length `nv`.
     *
     * @math @f$\delta v=J_r(v)^{-1}\bigl(\delta q_{\mathrm{to}}-\mathrm{Ad}_{E^{-1}}\delta
     * q_{\mathrm{from}}\bigr)@f$ with @f$E=q_{\mathrm{from}}^{-1}q_{\mathrm{to}}@f$, so
     * @f$\partial v/\partial q_{\mathrm{to}}=J_r(v)^{-1}@f$ and
     * @f$\partial v/\partial q_{\mathrm{from}}=-J_l(v)^{-1}@f$; Euclidean and angle joints give
     * @f$\delta q_{\mathrm{to}}-\delta q_{\mathrm{from}}@f$.
     * @hint Like the value, the derivative jumps where the shortest tangent does (a relative
     * rotation of @f$\pi@f$).
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void difference_jvp(const ModelView<T>& model, const T* q_from, const T* q_to,
        const T* dq_from, const T* dq_to, T* v, T* dv)
    {
        detail::algorithm_core::difference_jvp(model, q_from, q_to, dq_from, dq_to, v, dv);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `difference_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void difference_jvp(const Model<T>& model, const T* q_from, const T* q_to, const T* dq_from,
        const T* dq_to, T* v, T* dv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(dv, static_cast<std::size_t>(model.nv()), "dv output");
#endif
        difference_jvp(model.view(), q_from, q_to, dq_from, dq_to, v, dv);
    }

    // clang-format off
    /**
     * @brief Compute `interpolate(q_from, q_to, alpha)` and its directional derivative.
     *
     * @param model Articulated model.
     * @param q_from Start configuration, length `nq`.
     * @param q_to End configuration, length `nq`.
     * @param alpha Interpolation parameter (finite; outside `[0, 1]` extrapolates).
     * @param dq_from Tangent direction for `q_from` (tangent layout of `v`), length `nv`.
     * @param dq_to Tangent direction for `q_to`, length `nv`.
     * @param dalpha Tangent of `alpha`.
     * @param q Output configuration, length `nq` (null to skip it).
     * @param dq Output tangent of `q`, length `nv`.
     *
     * @math With @f$d=q_{\mathrm{to}}\ominus q_{\mathrm{from}}@f$ and its tangent @f$\delta d@f$
     * (`difference_jvp`): @f$\delta q=\mathrm{Ad}_{\mathrm{Exp}(\alpha d)^{-1}}\delta
     * q_{\mathrm{from}}+\alpha J_r(\alpha d)\,\delta d+d\,\delta\alpha@f$.
     */
    // clang-format on
    template <class T>
    ARTICULUS_HD void interpolate_jvp(const ModelView<T>& model, const T* q_from, const T* q_to,
        T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq)
    {
        detail::algorithm_core::interpolate_jvp(
            model, q_from, q_to, alpha, dq_from, dq_to, dalpha, q, dq);
    }

    // clang-format off
    /** @overload
     *  @brief Overload taking an owning `Model`; equivalent to `interpolate_jvp(model.view(), ...)`.
     */
    // clang-format on
    template <class T>
    void interpolate_jvp(const Model<T>& model, const T* q_from, const T* q_to, T alpha,
        const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(alpha, "interpolation parameter");
        detail::require_finite(dalpha, "interpolation parameter tangent");
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(dq, static_cast<std::size_t>(model.nv()), "dq output");
#endif
        interpolate_jvp(model.view(), q_from, q_to, alpha, dq_from, dq_to, dalpha, q, dq);
    }

    /**
     * @brief Multi-tangent `integrate_jvp` over `tangents.count` directions.
     *
     * `dq_next` has `tangents.count * nv` entries; `q_next` has `nq` entries (nullable, written
     * once).
     */
    template <class T>
    void integrate_jvp(const ModelView<T>& model, const T* q, const T* v, T dt,
        const TangentGroup<T>& tangents, T* q_next, T* dq_next)
    {
        detail::require_tangent_count(tangents.count, "integrate_jvp");
        for (int j = 0; j < tangents.count; ++j) {
            integrate_jvp(model, q, v, dt, tangents.dq_at(j, model.nv), tangents.dv_at(j, model.nv),
                j == 0 ? q_next : static_cast<T*>(nullptr),
                dq_next + static_cast<std::size_t>(j) * model.nv);
        }
    }

    /** @overload */
    template <class T>
    void integrate_jvp(const Model<T>& model, const T* q, const T* v, T dt,
        const TangentGroup<T>& tangents, T* q_next, T* dq_next)
    {
        detail::require_tangent_count(tangents.count, "integrate_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(dt, "integration timestep");
        if (q_next != nullptr) {
            detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        }
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(
            dq_next, static_cast<std::size_t>(tangents.count) * model.nv(), "dq output");
#endif
        integrate_jvp(model.view(), q, v, dt, tangents, q_next, dq_next);
    }

    /**
     * @brief Multi-tangent `difference_jvp` over `tangents.count` directions.
     *
     * Uses `tangents.dq_from` and `tangents.dq_to`; `dv` has `tangents.count * nv` entries.
     */
    template <class T>
    void difference_jvp(const ModelView<T>& model, const T* q_from, const T* q_to,
        const TangentGroup<T>& tangents, T* v, T* dv)
    {
        detail::require_tangent_count(tangents.count, "difference_jvp");
        for (int j = 0; j < tangents.count; ++j) {
            const T* dq_from_j = tangents.dq_from != nullptr
                ? tangents.dq_from + static_cast<std::size_t>(j) * model.nv
                : nullptr;
            const T* dq_to_j = tangents.dq_to != nullptr
                ? tangents.dq_to + static_cast<std::size_t>(j) * model.nv
                : nullptr;
            difference_jvp(model, q_from, q_to, dq_from_j, dq_to_j,
                j == 0 ? v : static_cast<T*>(nullptr), dv + static_cast<std::size_t>(j) * model.nv);
        }
    }

    /** @overload */
    template <class T>
    void difference_jvp(const Model<T>& model, const T* q_from, const T* q_to,
        const TangentGroup<T>& tangents, T* v, T* dv)
    {
        detail::require_tangent_count(tangents.count, "difference_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(
            dv, static_cast<std::size_t>(tangents.count) * model.nv(), "dv output");
#endif
        difference_jvp(model.view(), q_from, q_to, tangents, v, dv);
    }

    /**
     * @brief Multi-tangent `interpolate_jvp` over `tangents.count` directions.
     *
     * Uses `tangents.dq_from`, `tangents.dq_to`, and `tangents.dalpha`; `dq` has
     * `tangents.count * nv` entries.
     */
    template <class T>
    void interpolate_jvp(const ModelView<T>& model, const T* q_from, const T* q_to, T alpha,
        const TangentGroup<T>& tangents, T* q, T* dq)
    {
        detail::require_tangent_count(tangents.count, "interpolate_jvp");
        for (int j = 0; j < tangents.count; ++j) {
            const T* dq_from_j = tangents.dq_from != nullptr
                ? tangents.dq_from + static_cast<std::size_t>(j) * model.nv
                : nullptr;
            const T* dq_to_j = tangents.dq_to != nullptr
                ? tangents.dq_to + static_cast<std::size_t>(j) * model.nv
                : nullptr;
            interpolate_jvp(model, q_from, q_to, alpha, dq_from_j, dq_to_j, tangents.dalpha,
                j == 0 ? q : static_cast<T*>(nullptr), dq + static_cast<std::size_t>(j) * model.nv);
        }
    }

    /** @overload */
    template <class T>
    void interpolate_jvp(const Model<T>& model, const T* q_from, const T* q_to, T alpha,
        const TangentGroup<T>& tangents, T* q, T* dq)
    {
        detail::require_tangent_count(tangents.count, "interpolate_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_finite(alpha, "interpolation parameter");
        detail::require_finite(tangents.dalpha, "interpolation parameter tangent");
        detail::require_buffer(q_from, static_cast<std::size_t>(model.nq()), "q_from input");
        detail::require_buffer(q_to, static_cast<std::size_t>(model.nq()), "q_to input");
        detail::require_buffer(
            dq, static_cast<std::size_t>(tangents.count) * model.nv(), "dq output");
#endif
        interpolate_jvp(model.view(), q_from, q_to, alpha, tangents, q, dq);
    }

} // namespace articulus
