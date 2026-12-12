#pragma once

/**
 * @file mimic.hpp
 * @brief Implied positions, velocities and accelerations of mimic joints.
 *
 * @details
 * A mimic joint (`Model::add_mimic_body`) has no coordinates of its own: the public `q`, `v`,
 * `a`, `tau` arrays exclude it, yet its motion is fully determined by its independent source
 * joint through the affine constraint
 * @f[
 *   q_m=\kappa\,q_s+\beta,\qquad \dot q_m=\kappa\,\dot q_s,\qquad \ddot q_m=\kappa\,\ddot q_s .
 * @f]
 * Because the constraint is linear in the source, differentiating it twice introduces no bias
 * term and the offset @f$\beta@f$ only enters the position. Chains of mimics are resolved when
 * the model is built, so the source is always an independent joint.
 *
 * @layout Outputs are indexed by *mimic index*, i.e. the position in `Model::mimic_joints()`
 * (mimic bodies in body order); `out` has `Model::num_mimic_joints()` entries.
 */

#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/model/model.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief Write @f$q_m=\kappa\,q_s+\beta@f$ for every mimic joint.
     * @param model Model with zero or more mimic joints.
     * @param q Independent configuration, length `nq`.
     * @param out Length `num_mimic_joints()`.
     */
    // clang-format on
    template <class T> void mimic_positions(const ModelView<T>& model, const T* q, T* out)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(
            out, static_cast<std::size_t>(model.nmimic), "mimic positions output");
#endif
        for (int i = 0; i < model.nmimic; ++i) {
            out[i] = detail::mimic_position(model, model.mimic_bodies[i], q);
        }
    }

    // clang-format off
    /** @brief Write @f$\dot q_m=\kappa\,\dot q_s@f$ for every mimic joint (`v` has length `nv`). */
    // clang-format on
    template <class T> void mimic_velocities(const ModelView<T>& model, const T* v, T* out)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(
            out, static_cast<std::size_t>(model.nmimic), "mimic velocities output");
#endif
        for (int i = 0; i < model.nmimic; ++i) {
            out[i] = detail::mimic_rate(model, model.mimic_bodies[i], v);
        }
    }

    // clang-format off
    /** @brief Write @f$\ddot q_m=\kappa\,\ddot q_s@f$ for every mimic joint (`a` has length `nv`). */
    // clang-format on
    template <class T> void mimic_accelerations(const ModelView<T>& model, const T* a, T* out)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a input");
        detail::require_buffer(
            out, static_cast<std::size_t>(model.nmimic), "mimic accelerations output");
#endif
        for (int i = 0; i < model.nmimic; ++i) {
            out[i] = detail::mimic_rate(model, model.mimic_bodies[i], a);
        }
    }

    // clang-format off
    /** @overload */
    // clang-format on
    template <class T> void mimic_positions(const Model<T>& model, const T* q, T* out)
    {
        mimic_positions(model.view(), q, out);
    }

    // clang-format off
    /** @overload */
    // clang-format on
    template <class T> void mimic_velocities(const Model<T>& model, const T* v, T* out)
    {
        mimic_velocities(model.view(), v, out);
    }

    // clang-format off
    /** @overload */
    // clang-format on
    template <class T> void mimic_accelerations(const Model<T>& model, const T* a, T* out)
    {
        mimic_accelerations(model.view(), a, out);
    }

} // namespace articulus
