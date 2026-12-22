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
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/tangent_group.hpp>

#include <algorithm>
#include <vector>

namespace articulus
{

    namespace detail
    {

        template <class T>
        ConstraintResult<T> constrained_aba_jvp_impl(const ModelView<T>& model,
            Workspace<T>& workspace, JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q,
            const T* v, const T* tau, const T* dq, const T* dv, const T* dtau,
            const ParameterTangents<T>* param_tangents, const ConstraintSettings<T>& settings, T* a,
            T* lambda, T* da, T* dlambda, const T* references,
            const SpatialForce<T>* external_forces, const SpatialForce<T>* external_force_tangents)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_constraint_settings(settings);
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
            require_coordinate_arrays(model, v, tau, a, da);
            if (dq != nullptr) {
                require_finite_buffer(dq, static_cast<std::size_t>(model.nv), "dq");
            }
            if (dv != nullptr) {
                require_finite_buffer(dv, static_cast<std::size_t>(model.nv), "dv");
            }
            if (dtau != nullptr) {
                require_finite_buffer(dtau, static_cast<std::size_t>(model.nv), "dtau");
            }
            require_buffer(lambda, static_cast<std::size_t>(set.force_dimension()), "lambda");
            require_buffer(dlambda, static_cast<std::size_t>(set.force_dimension()), "dlambda");
            if (param_tangents != nullptr) {
                validate_parameter_tangents(model, *param_tangents, true);
            }
#endif
            if (settings.solver == ConstraintSolver::Direct) {
                auto direct = constraint_direct(model, workspace, set, settings, q);
                const std::size_t n = static_cast<std::size_t>(model.nv);
                const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                T* vectors = workspace.constraint_vectors.data();
                T* values = workspace.constraint_values.data();
                ConstraintResult<T> result { };
                constraint_run(model, workspace, &jvp, nullptr, set, q, v, references,
                    external_forces, external_force_tangents, [&](auto& context) {
                        const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                        result = direct_primal(direct, context, model, settings, tau, a, lambda,
                            vectors + 2 * n, values + 2 * m);
                        context.dq_input = dq;
                        context.dv_input = dv;
                        context.param_tangents = param_tangents;
                        algorithm_core::constrained_aba_tangent_rhs(context, root, settings, a,
                            lambda, dtau, vectors, vectors + n, values, values + m);
                        direct_solve(direct, vectors + n, values + m, da, dlambda);
                        if (direct_singular(direct)) {
                            direct_multiplier_lift(direct, lambda, vectors);
                            algorithm_core::redundant_multiplier_local_tangent(
                                context, vectors, lambda, values);
                            direct_combine_range_and_nullspace(direct, dlambda, values, 1);
                        }
                    });
                return result;
            }
            algorithm_core::ConstraintStatus<T> status { };
            constraint_run(model, workspace, &jvp, nullptr, set, q, v, references, external_forces,
                external_force_tangents, [&](auto& context) {
                    const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                    const std::size_t n = static_cast<std::size_t>(model.nv);
                    const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                    T* vectors = workspace.constraint_vectors.data();
                    T* values = workspace.constraint_values.data();
                    T* guess = values + 3 * m;
                    T* delta = values + 4 * m;
                    if (settings.warm_start) {
                        std::copy(lambda, lambda + m, guess);
                    }
                    context.tau_input = tau;
                    context.acceleration_output = a;
                    status = algorithm_core::constrained_aba(context, root, settings, a, lambda);
                    const T* delta_lambda = nullptr;
                    if (settings.warm_start) {
                        for (std::size_t c = 0; c < m; ++c) {
                            delta[c] = lambda[c] - guess[c];
                        }
                        delta_lambda = delta;
                    }
                    context.dq_input = dq;
                    context.dv_input = dv;
                    context.param_tangents = param_tangents;
                    algorithm_core::constrained_aba_tangent(context, root, settings, a, lambda,
                        dtau, vectors, vectors + n, values, values + m, da, dlambda, delta_lambda);
                });
            return finalize_recursive_result(
                status, model, workspace, set, q, v, tau, settings, references, external_forces);
        }

        template <class T>
        ConstraintResult<T> impulse_dynamics_jvp_impl(const ModelView<T>& model,
            Workspace<T>& workspace, JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q,
            const T* v, T restitution, const T* dq, const T* dv,
            const ParameterTangents<T>* param_tangents, const ConstraintSettings<T>& settings,
            T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_constraint_settings(settings);
            require_restitution(restitution, "impulse_dynamics_jvp: restitution");
            require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
            require_coordinate_arrays(model, v, v_plus, dv_plus);
            if (dq != nullptr) {
                require_finite_buffer(dq, static_cast<std::size_t>(model.nv), "dq");
            }
            if (dv != nullptr) {
                require_finite_buffer(dv, static_cast<std::size_t>(model.nv), "dv");
            }
            require_buffer(impulse, static_cast<std::size_t>(set.force_dimension()), "impulse");
            require_buffer(dimpulse, static_cast<std::size_t>(set.force_dimension()), "dimpulse");
            if (param_tangents != nullptr) {
                validate_parameter_tangents(model, *param_tangents, false);
            }
#endif
            const std::size_t n = static_cast<std::size_t>(model.nv);
            if (settings.solver == ConstraintSolver::Direct) {
                auto direct = constraint_direct(model, workspace, set, settings, q);
                const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                T* vectors = workspace.constraint_vectors.data();
                T* values = workspace.constraint_values.data();
                ConstraintResult<T> result { };
                constraint_run(
                    model, workspace, &jvp, nullptr, set, q, v, nullptr, [&](auto& context) {
                        T* free = values + 2 * m;
                        T* w = vectors + 2 * n;
                        T* dw = vectors + 3 * n;
                        T* zero = vectors + 4 * n;
                        algorithm_core::impulse_free_residual(context, restitution, free);
                        direct_frames(direct, context);
                        negate_values(free, direct.m);
                        result.iterations = direct_solve(
                            direct, static_cast<const T*>(nullptr), free, v_plus, impulse);
                        negate_values(free, direct.m);
                        result.residual = direct_residual(direct, v_plus, free);
                        result.converged = result.residual <= settings.tolerance;
                        result.compatible = result.converged || !direct_singular(direct)
                            || direct.dense.solve.is_compatible(settings.tolerance);
                        for (std::size_t i = 0; i < n; ++i) {
                            w[i] = v_plus[i] + (T(1) + restitution) * v[i];
                            dw[i] = dv != nullptr ? (T(1) + restitution) * dv[i] : T(0);
                            zero[i] = T(0);
                        }
                        context.v_input = zero;
                        context.dv_input = zero;
                        context.dq_input = dq;
                        context.param_tangents = param_tangents;
                        algorithm_core::impulse_dynamics_tangent_rhs(context, v_plus, impulse, w,
                            dw, vectors, vectors + n, values, values + m);
                        direct_solve(direct, vectors + n, values + m, dv_plus, dimpulse);
                        if (direct_singular(direct)) {
                            direct_multiplier_lift(direct, impulse, vectors);
                            algorithm_core::redundant_multiplier_local_tangent(
                                context, vectors, impulse, values);
                            direct_combine_range_and_nullspace(direct, dimpulse, values, 1);
                        }
                    });
                for (std::size_t i = 0; i < n; ++i) {
                    v_plus[i] += v[i];
                    if (dv != nullptr) {
                        dv_plus[i] += dv[i];
                    }
                }
                return result;
            }
            algorithm_core::ConstraintStatus<T> status { };
            constraint_run(model, workspace, &jvp, nullptr, set, q, v, nullptr, [&](auto& context) {
                const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                T* vectors = workspace.constraint_vectors.data();
                T* values = workspace.constraint_values.data();
                T* guess = values + 3 * m;
                T* delta = values + 4 * m;
                T* w = vectors + 2 * n;
                T* dw = vectors + 3 * n;
                T* zero = vectors + 4 * n;
                if (settings.warm_start) {
                    std::copy(impulse, impulse + m, guess);
                }
                status = algorithm_core::impulse_dynamics(
                    context, settings, restitution, v_plus, impulse);
                const T* delta_impulse = nullptr;
                if (settings.warm_start) {
                    for (std::size_t c = 0; c < m; ++c) {
                        delta[c] = impulse[c] - guess[c];
                    }
                    delta_impulse = delta;
                }
                for (std::size_t i = 0; i < n; ++i) {
                    w[i] = v_plus[i] + (T(1) + restitution) * v[i];
                    dw[i] = dv != nullptr ? (T(1) + restitution) * dv[i] : T(0);
                    zero[i] = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                context.dq_input = dq;
                context.param_tangents = param_tangents;
                algorithm_core::impulse_dynamics_tangent(context, settings, v_plus, impulse, w, dw,
                    vectors, vectors + n, values, values + m, dv_plus, dimpulse, delta_impulse);
            });
            for (std::size_t i = 0; i < n; ++i) {
                v_plus[i] += v[i];
                if (dv != nullptr) {
                    dv_plus[i] += dv[i];
                }
            }
            return constraint_result(status, settings.tolerance);
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief `constrained_aba` and its tangent along @f$(\delta q,\delta v,\delta\tau)@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param set The contacts.
     * @param q Configuration, length `nq`.
     * @param v Velocity, length `nv`.
     * @param tau Joint torques, length `nv`.
     * @param dq Configuration tangent, length `nv`.
     * @param dv Velocity tangent, length `nv`.
     * @param dtau Torque tangent, length `nv`.
     * @param settings The iteration and the Baumgarte gains, as `constrained_aba`'s.
     * @param a Output accelerations, length `nv`, as `constrained_aba`'s.
     * @param lambda Output contact forces, `set.force_dimension()` values, as `constrained_aba`'s (with
     *        `settings.warm_start` also the initial forces).
     * @param da Output tangent of `a`, length `nv`.
     * @param dlambda Output tangent of `lambda`, `set.force_dimension()` values.
     * @param references Optional Baumgarte references, as `constrained_aba`'s (or null).
     * @param external_forces Optional body-local wrenches, one per body, held constant in each body's frame;
     *        `nullptr` for none.
     * @param external_force_tangents Optional tangent of `external_forces`, same layout; `nullptr` for zero.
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
        detail::require_coordinate_arrays(model, dq, dv, dtau);
#endif
        return detail::constrained_aba_jvp_impl(model, workspace, jvp, set, q, v, tau, dq, dv, dtau,
            static_cast<const ParameterTangents<T>*>(nullptr), settings, a, lambda, da, dlambda,
            references, external_forces, external_force_tangents);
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

    /** @brief With optional model parameter tangents (`dq`, `dv`, `dtau` may be null). @overload */
    template <class T>
    ConstraintResult<T> constrained_aba_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, const ParameterTangents<T>& param_tangents,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
        return detail::constrained_aba_jvp_impl(model, workspace, jvp, set, q, v, tau, dq, dv, dtau,
            &param_tangents, settings, a, lambda, da, dlambda, references, external_forces,
            external_force_tangents);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_aba_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* dq, const T* dv, const T* dtau, const ParameterTangents<T>& param_tangents,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da, T* dlambda,
        const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr,
        const SpatialForce<T>* external_force_tangents = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return constrained_aba_jvp(model.view(), workspace, jvp, set, q, v, tau, dq, dv, dtau,
            param_tangents, settings, a, lambda, da, dlambda, references, external_forces,
            external_force_tangents);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_aba_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const TangentGroup<T>& group, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da,
        T* dlambda, const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
        detail::require_tangent_count(group.count, "constrained_aba_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_coordinate_arrays(model, v, tau, a);
        detail::require_buffer(lambda, static_cast<std::size_t>(set.force_dimension()), "lambda");
        detail::require_buffer(
            da, static_cast<std::size_t>(group.count) * static_cast<std::size_t>(model.nv), "da");
        detail::require_buffer(dlambda,
            static_cast<std::size_t>(group.count) * static_cast<std::size_t>(set.force_dimension()),
            "dlambda");
        if (!group.parameters.empty()) {
            detail::validate_parameter_tangents(model, group.parameters, true);
        }
#endif
        const std::size_t n = static_cast<std::size_t>(model.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        const std::size_t nb = static_cast<std::size_t>(model.njoints);
        const bool has_params = !group.parameters.empty();
        std::vector<SpatialForce<T>> d_ext_buf;
        if (group.d_external_forces != nullptr) {
            d_ext_buf.resize(nb);
        }
        const auto load_d_ext = [&](int j) -> const SpatialForce<T>* {
            if (group.d_external_forces == nullptr) {
                return nullptr;
            }
            const T* src = group.d_external_forces + static_cast<std::size_t>(j) * nb * 6;
            for (std::size_t body = 0; body < nb; ++body) {
                const T* f = src + body * 6;
                d_ext_buf[body] = { { f[0], f[1], f[2] }, { f[3], f[4], f[5] } };
            }
            return d_ext_buf.data();
        };
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
            T* vectors = workspace.constraint_vectors.data();
            T* values = workspace.constraint_values.data();
            ConstraintResult<T> result { };
            detail::constraint_run(model, workspace, &jvp, nullptr, set, q, v, references,
                external_forces, nullptr, [&](auto& context) {
                    const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                    result = detail::direct_primal(direct, context, model, settings, tau, a, lambda,
                        vectors + 2 * n, values + 2 * m);
                    const bool singular = detail::direct_singular(direct);
                    if (!singular) {
                        detail::algorithm_core::constrained_aba_tangent_prepare_primal(
                            context, root, a, lambda, vectors);
                    } else {
                        detail::direct_multiplier_lift(direct, lambda, vectors + 2 * n);
                    }
                    for (int j = 0; j < group.count; ++j) {
                        const std::size_t j_off = static_cast<std::size_t>(j) * n;
                        const std::size_t m_off = static_cast<std::size_t>(j) * m;
                        context.dq_input = group.dq != nullptr ? group.dq + j_off : nullptr;
                        context.dv_input = group.dv != nullptr ? group.dv + j_off : nullptr;
                        context.external_force_tangents = load_d_ext(j);
                        const ParameterTangents<T> param_slice = has_params
                            ? group.parameters_at(j, model.njoints, model.nv)
                            : ParameterTangents<T> { };
                        context.param_tangents = has_params ? &param_slice : nullptr;
                        const T* dtau_j = group.dtau != nullptr ? group.dtau + j_off : nullptr;
                        if (singular) {
                            detail::algorithm_core::constrained_aba_tangent_rhs(context, root,
                                settings, a, lambda, dtau_j, vectors, vectors + n, values,
                                values + m);
                        } else {
                            detail::algorithm_core::constrained_aba_tangent_rhs_from_primal(context,
                                root, settings, a, lambda, dtau_j, vectors + n, values + m);
                        }
                        detail::direct_solve(
                            direct, vectors + n, values + m, da + j_off, dlambda + m_off);
                        if (singular) {
                            detail::algorithm_core::redundant_multiplier_local_tangent(
                                context, vectors + 2 * n, lambda, values);
                            detail::direct_combine_range_and_nullspace(
                                direct, dlambda + m_off, values, 1);
                        }
                    }
                });
            return result;
        }
        detail::algorithm_core::ConstraintStatus<T> status { };
        detail::constraint_run(model, workspace, &jvp, nullptr, set, q, v, references,
            external_forces, nullptr, [&](auto& context) {
                const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                T* vectors = workspace.constraint_vectors.data();
                T* values = workspace.constraint_values.data();
                T* guess = values + 3 * m;
                T* delta = values + 4 * m;
                if (settings.warm_start) {
                    std::copy(lambda, lambda + m, guess);
                }
                context.tau_input = tau;
                context.acceleration_output = a;
                status
                    = detail::algorithm_core::constrained_aba(context, root, settings, a, lambda);
                const T* delta_lambda = nullptr;
                if (settings.warm_start) {
                    for (std::size_t c = 0; c < m; ++c) {
                        delta[c] = lambda[c] - guess[c];
                    }
                    delta_lambda = delta;
                }
                for (int j = 0; j < group.count; ++j) {
                    const std::size_t j_off = static_cast<std::size_t>(j) * n;
                    const std::size_t m_off = static_cast<std::size_t>(j) * m;
                    context.dq_input = group.dq != nullptr ? group.dq + j_off : nullptr;
                    context.dv_input = group.dv != nullptr ? group.dv + j_off : nullptr;
                    context.external_force_tangents = load_d_ext(j);
                    const ParameterTangents<T> param_slice = has_params
                        ? group.parameters_at(j, model.njoints, model.nv)
                        : ParameterTangents<T> { };
                    context.param_tangents = has_params ? &param_slice : nullptr;
                    const T* dtau_j = group.dtau != nullptr ? group.dtau + j_off : nullptr;
                    detail::algorithm_core::constrained_aba_tangent(context, root, settings, a,
                        lambda, dtau_j, vectors, vectors + n, values, values + m, da + j_off,
                        dlambda + m_off, delta_lambda);
                }
            });
        return detail::finalize_recursive_result(
            status, model, workspace, set, q, v, tau, settings, references, external_forces);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_aba_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const TangentGroup<T>& group, const ConstraintSettings<T>& settings, T* a, T* lambda, T* da,
        T* dlambda, const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return constrained_aba_jvp(model.view(), workspace, jvp, set, q, v, tau, group, settings, a,
            lambda, da, dlambda, references, external_forces);
    }

    // clang-format off
    /**
     * @brief `impulse_dynamics` and its tangent along @f$(\delta q,\delta v)@f$.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param set The contacts.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param restitution The coefficient @f$e@f$, as `impulse_dynamics`'s.
     * @param dq Tangent of `q`, length `nv`.
     * @param dv Tangent of `v`, length `nv`.
     * @param settings The iteration settings, as `impulse_dynamics`'s.
     * @param v_plus Output velocity after the impact, length `nv`.
     * @param impulse Output impulses, `set.force_dimension()` values, as `impulse_dynamics`'s.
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
        detail::require_coordinate_arrays(model, dq, dv);
#endif
        return detail::impulse_dynamics_jvp_impl(model, workspace, jvp, set, q, v, restitution, dq,
            dv, static_cast<const ParameterTangents<T>*>(nullptr), settings, v_plus, impulse,
            dv_plus, dimpulse);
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

    /** @brief With optional model parameter tangents (`dq`, `dv` may be null). @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const T* dq, const T* dv, const ParameterTangents<T>& param_tangents,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
    {
        return detail::impulse_dynamics_jvp_impl(model, workspace, jvp, set, q, v, restitution, dq,
            dv, &param_tangents, settings, v_plus, impulse, dv_plus, dimpulse);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const T* dq, const T* dv, const ParameterTangents<T>& param_tangents,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus, T* dimpulse)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return impulse_dynamics_jvp(model.view(), workspace, jvp, set, q, v, restitution, dq, dv,
            param_tangents, settings, v_plus, impulse, dv_plus, dimpulse);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics_jvp(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const TangentGroup<T>& group, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* dv_plus, T* dimpulse)
    {
        detail::require_tangent_count(group.count, "impulse_dynamics_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_restitution(restitution, "impulse_dynamics_jvp: restitution");
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_coordinate_arrays(model, v, v_plus);
        detail::require_buffer(impulse, static_cast<std::size_t>(set.force_dimension()), "impulse");
        detail::require_buffer(dv_plus,
            static_cast<std::size_t>(group.count) * static_cast<std::size_t>(model.nv), "dv_plus");
        detail::require_buffer(dimpulse,
            static_cast<std::size_t>(group.count) * static_cast<std::size_t>(set.force_dimension()),
            "dimpulse");
        if (!group.parameters.empty()) {
            detail::validate_parameter_tangents(model, group.parameters, false);
        }
#endif
        const std::size_t n = static_cast<std::size_t>(model.nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        const bool has_params = !group.parameters.empty();
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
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
                    result.converged = result.residual <= settings.tolerance;
                    result.compatible = result.converged || !detail::direct_singular(direct)
                        || direct.dense.solve.is_compatible(settings.tolerance);
                    for (std::size_t i = 0; i < n; ++i) {
                        w[i] = v_plus[i] + (T(1) + restitution) * v[i];
                        zero[i] = T(0);
                    }
                    context.v_input = zero;
                    context.dv_input = zero;
                    const bool singular = detail::direct_singular(direct);
                    for (int j = 0; j < group.count; ++j) {
                        const std::size_t j_off = static_cast<std::size_t>(j) * n;
                        const std::size_t m_off = static_cast<std::size_t>(j) * m;
                        const T* dv_j = group.dv != nullptr ? group.dv + j_off : nullptr;
                        for (std::size_t i = 0; i < n; ++i) {
                            dw[i] = dv_j != nullptr ? (T(1) + restitution) * dv_j[i] : T(0);
                        }
                        context.dq_input = group.dq != nullptr ? group.dq + j_off : nullptr;
                        const ParameterTangents<T> param_slice = has_params
                            ? group.parameters_at(j, model.njoints, model.nv)
                            : ParameterTangents<T> { };
                        context.param_tangents = has_params ? &param_slice : nullptr;
                        detail::algorithm_core::impulse_dynamics_tangent_rhs(context, v_plus,
                            impulse, w, dw, vectors, vectors + n, values, values + m);
                        detail::direct_solve(
                            direct, vectors + n, values + m, dv_plus + j_off, dimpulse + m_off);
                        if (singular) {
                            detail::direct_multiplier_lift(direct, impulse, vectors);
                            detail::algorithm_core::redundant_multiplier_local_tangent(
                                context, vectors, impulse, values);
                            detail::direct_combine_range_and_nullspace(
                                direct, dimpulse + m_off, values, 1);
                        }
                        if (dv_j != nullptr) {
                            for (std::size_t i = 0; i < n; ++i) {
                                dv_plus[j_off + i] += dv_j[i];
                            }
                        }
                    }
                });
            for (std::size_t i = 0; i < n; ++i) {
                v_plus[i] += v[i];
            }
            return result;
        }
        detail::algorithm_core::ConstraintStatus<T> status { };
        detail::constraint_run(
            model, workspace, &jvp, nullptr, set, q, v, nullptr, [&](auto& context) {
                T* vectors = workspace.constraint_vectors.data();
                T* values = workspace.constraint_values.data();
                T* guess = values + 3 * m;
                T* delta = values + 4 * m;
                T* w = vectors + 2 * n;
                T* dw = vectors + 3 * n;
                T* zero = vectors + 4 * n;
                if (settings.warm_start) {
                    std::copy(impulse, impulse + m, guess);
                }
                status = detail::algorithm_core::impulse_dynamics(
                    context, settings, restitution, v_plus, impulse);
                const T* delta_impulse = nullptr;
                if (settings.warm_start) {
                    for (std::size_t c = 0; c < m; ++c) {
                        delta[c] = impulse[c] - guess[c];
                    }
                    delta_impulse = delta;
                }
                for (std::size_t i = 0; i < n; ++i) {
                    w[i] = v_plus[i] + (T(1) + restitution) * v[i];
                    zero[i] = T(0);
                }
                context.v_input = zero;
                context.dv_input = zero;
                for (int j = 0; j < group.count; ++j) {
                    const std::size_t j_off = static_cast<std::size_t>(j) * n;
                    const std::size_t m_off = static_cast<std::size_t>(j) * m;
                    const T* dv_j = group.dv != nullptr ? group.dv + j_off : nullptr;
                    for (std::size_t i = 0; i < n; ++i) {
                        dw[i] = dv_j != nullptr ? (T(1) + restitution) * dv_j[i] : T(0);
                    }
                    context.dq_input = group.dq != nullptr ? group.dq + j_off : nullptr;
                    const ParameterTangents<T> param_slice = has_params
                        ? group.parameters_at(j, model.njoints, model.nv)
                        : ParameterTangents<T> { };
                    context.param_tangents = has_params ? &param_slice : nullptr;
                    detail::algorithm_core::impulse_dynamics_tangent(context, settings, v_plus,
                        impulse, w, dw, vectors, vectors + n, values, values + m, dv_plus + j_off,
                        dimpulse + m_off, delta_impulse);
                    if (dv_j != nullptr) {
                        for (std::size_t i = 0; i < n; ++i) {
                            dv_plus[j_off + i] += dv_j[i];
                        }
                    }
                }
            });
        for (std::size_t i = 0; i < n; ++i) {
            v_plus[i] += v[i];
        }
        return detail::constraint_result(status, settings.tolerance);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics_jvp(const Model<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const TangentGroup<T>& group, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        T* dv_plus, T* dimpulse)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return impulse_dynamics_jvp(model.view(), workspace, jvp, set, q, v, restitution, group,
            settings, v_plus, impulse, dv_plus, dimpulse);
    }

} // namespace articulus
