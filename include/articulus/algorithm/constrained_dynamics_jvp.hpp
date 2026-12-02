#pragma once

// clang-format off
/**
 * @file constrained_dynamics_jvp.hpp
 * @brief Tangents of the constrained dynamics and of the impulses (`constrained_dynamics.hpp`).
 *
 * @details
 * By the implicit function theorem on the two equations the dynamics solve: the tangent of the solution is one
 * more constrained solve on the same factors, whose right-hand side is the tangent of RNEA with the contacts and of
 * the contact accelerations at the solution. The tangents assume the iteration converged and constant contact
 * Jacobian rank; with redundant contacts they differentiate the frame-local least-norm forces (including the
 * null-space derivative of the active range and contact frames, assuming a cold start or a warm start already in
 * the Delassus range).
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/detail/core/constrained_aba_jvp.hpp>

#include <algorithm>

namespace articulus
{

    // clang-format off
    /**
     * @brief `constrained_aba` and its tangent along @f$(\delta q,\delta v,\delta\tau)@f$.
     *
     * @param dq Configuration tangent, length `nv`.
     * @param dv Velocity tangent, length `nv`.
     * @param dtau Torque tangent, length `nv`.
     * @param da Output tangent of `a`, length `nv`.
     * @param dlambda Output tangent of `lambda`, `set.force_dimension()` values.
     * @return The primal's iteration.
     * @complexity Two constrained solves.
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> constrained_aba_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, const ConstraintSettings<T>& settings, T* a,
        T* lambda, T* da, T* dlambda, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_coordinate_arrays(model, v, tau, dq, dv, dtau, a, da);
        detail::require_buffer(lambda, static_cast<std::size_t>(set.force_dimension()), "lambda");
        detail::require_buffer(dlambda, static_cast<std::size_t>(set.force_dimension()), "dlambda");
#endif
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
            const std::size_t n = static_cast<std::size_t>(model.nv);
            const std::size_t m = static_cast<std::size_t>(set.force_dimension());
            T* vectors = workspace.constraint_vectors.data();
            T* values = workspace.constraint_values.data();
            ConstraintResult<T> result { };
            detail::constraint_run(model, workspace, &jvp, nullptr, set, q, v, references,
                external_forces, external_force_tangents, [&](auto& context) {
                    const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                    result = detail::direct_primal(direct, context, model, settings, tau, a, lambda,
                        vectors + 2 * n, values + 2 * m);
                    context.dq_input = dq;
                    context.dv_input = dv;
                    detail::algorithm_core::constrained_aba_tangent_rhs(context, root, settings, a,
                        lambda, dtau, vectors, vectors + n, values, values + m);
                    detail::direct_solve(direct, vectors + n, values + m, da, dlambda);
                    if (detail::direct_singular(direct)) {
                        detail::direct_multiplier_lift(direct, lambda, vectors);
                        detail::algorithm_core::redundant_multiplier_local_tangent(
                            context, vectors, lambda, values);
                        detail::direct_combine_range_and_nullspace(direct, dlambda, values, 1);
                    }
                });
            return result;
        }
        detail::algorithm_core::ConstraintStatus<T> status { };
        detail::constraint_run(model, workspace, &jvp, nullptr, set, q, v, references,
            external_forces, external_force_tangents, [&](auto& context) {
                const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                const std::size_t n = static_cast<std::size_t>(model.nv);
                const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                T* vectors = workspace.constraint_vectors.data();
                T* values = workspace.constraint_values.data();
                context.tau_input = tau;
                context.acceleration_output = a;
                status
                    = detail::algorithm_core::constrained_aba(context, root, settings, a, lambda);
                context.dq_input = dq;
                context.dv_input = dv;
                detail::algorithm_core::constrained_aba_tangent(context, root, settings, a, lambda,
                    dtau, vectors, vectors + n, values, values + m, da, dlambda);
            });
        return detail::constraint_result(status);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_aba_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, const ConstraintSettings<T>& settings, T* a,
        T* lambda, T* da, T* dlambda, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return constrained_aba_jvp(model.view(), workspace, jvp, set, q, v, tau, dq, dv, dtau,
            settings, a, lambda, da, dlambda, references, external_forces, external_force_tangents);
    }

    // clang-format off
    /**
     * @brief `impulse_dynamics` and its tangent along @f$(\delta q,\delta v)@f$.
     *
     * @param dv_plus Output tangent of `v_plus`, length `nv`.
     * @param dimpulse Output tangent of `impulse`, `set.force_dimension()` values.
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> impulse_dynamics_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const T* dq, const T* dv, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* dv_plus, T* dimpulse)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_coordinate_arrays(model, v, dq, dv, v_plus, dv_plus);
        detail::require_buffer(impulse, static_cast<std::size_t>(set.force_dimension()), "impulse");
        detail::require_buffer(
            dimpulse, static_cast<std::size_t>(set.force_dimension()), "dimpulse");
#endif
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
            const std::size_t n = static_cast<std::size_t>(model.nv);
            const std::size_t m = static_cast<std::size_t>(set.force_dimension());
            T* vectors = workspace.constraint_vectors.data();
            T* values = workspace.constraint_values.data();
            ConstraintResult<T> result { };
            detail::constraint_run(
                model, workspace, &jvp, nullptr, set, q, v, nullptr, [&](auto& context) {
                    T* free = values + 2 * m;
                    T* w = vectors + 2 * n;
                    T* dw = vectors + 3 * n;
                    T* zero = vectors + 4 * n;
                    detail::algorithm_core::impulse_free_residual(context, restitution, free);
                    detail::direct_frames(direct, context);
                    detail::negate_values(free, direct.m);
                    result.iterations = detail::direct_solve(
                        direct, static_cast<const T*>(nullptr), free, v_plus, impulse);
                    detail::negate_values(free, direct.m);
                    result.residual = detail::direct_residual(direct, v_plus, free);
                    for (std::size_t i = 0; i < n; ++i) {
                        w[i] = v_plus[i] + (T(1) + restitution) * v[i];
                        dw[i] = (T(1) + restitution) * dv[i];
                        zero[i] = T(0);
                    }
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.dq_input = dq;
                    detail::algorithm_core::impulse_dynamics_tangent_rhs(
                        context, v_plus, impulse, w, dw, vectors, vectors + n, values, values + m);
                    detail::direct_solve(direct, vectors + n, values + m, dv_plus, dimpulse);
                    if (detail::direct_singular(direct)) {
                        detail::direct_multiplier_lift(direct, impulse, vectors);
                        detail::algorithm_core::redundant_multiplier_local_tangent(
                            context, vectors, impulse, values);
                        detail::direct_combine_range_and_nullspace(direct, dimpulse, values, 1);
                    }
                });
            for (std::size_t i = 0; i < n; ++i) {
                v_plus[i] += v[i];
                dv_plus[i] += dv[i];
            }
            return result;
        }
        const std::size_t n = static_cast<std::size_t>(model.nv);
        detail::algorithm_core::ConstraintStatus<T> status { };
        detail::constraint_run(
            model, workspace, &jvp, nullptr, set, q, v, nullptr, [&](auto& context) {
                const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                T* vectors = workspace.constraint_vectors.data();
                T* values = workspace.constraint_values.data();
                T* w = vectors + 2 * n;
                T* dw = vectors + 3 * n;
                T* zero = vectors + 4 * n;
                status = detail::algorithm_core::impulse_dynamics(
                    context, settings, restitution, v_plus, impulse);
                for (std::size_t i = 0; i < n; ++i) {
                    w[i] = v_plus[i] + (T(1) + restitution) * v[i];
                    dw[i] = (T(1) + restitution) * dv[i];
                    zero[i] = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                context.dq_input = dq;
                detail::algorithm_core::impulse_dynamics_tangent(context, settings, v_plus, impulse,
                    w, dw, vectors, vectors + n, values, values + m, dv_plus, dimpulse);
            });
        for (std::size_t i = 0; i < n; ++i) {
            v_plus[i] += v[i];
            dv_plus[i] += dv[i];
        }
        return detail::constraint_result(status);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const T* dq, const T* dv, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* dv_plus, T* dimpulse)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return impulse_dynamics_jvp(model.view(), workspace, jvp, set, q, v, restitution, dq, dv,
            settings, v_plus, impulse, dv_plus, dimpulse);
    }

} // namespace articulus
