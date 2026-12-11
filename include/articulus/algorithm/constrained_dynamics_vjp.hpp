#pragma once

// clang-format off
/**
 * @file constrained_dynamics_vjp.hpp
 * @brief Cotangents of the constrained dynamics and of the impulses (`constrained_dynamics.hpp`).
 *
 * @details
 * The adjoints of the tangents of `constrained_dynamics_jvp.hpp`: one constrained solve with the transposed system,
 * then RNEA's VJP with the contacts and the contact accelerations' VJP at the solution. With redundant contacts
 * (constant contact Jacobian rank, cold start or warm start already in the Delassus range), the null-space residual
 * of the force cotangent is also pulled back through the derivatives of the active range and contact frames so the
 * VJP is the exact adjoint of the frame-local least-norm multiplier map.
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/detail/core/constrained_aba_vjp.hpp>

#include <algorithm>

namespace articulus
{

    // clang-format off
    /**
     * @brief `constrained_aba` and the cotangents of @f$(q,v,\tau)@f$ for @f$(\bar a,\bar\lambda)@f$.
     *
     * @param a_bar Cotangent of `a`, length `nv`.
     * @param lambda_bar Cotangent of `lambda`, `set.force_dimension()` values; null is zero.
     * @param q_bar Output, length `nv` (overwritten).
     * @param v_bar Output, length `nv` (overwritten).
     * @param tau_bar Output, length `nv` (overwritten).
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> constrained_aba_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* a_bar, const T* lambda_bar, const ConstraintSettings<T>& settings, T* a, T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_coordinate_arrays(model, v, tau, a_bar, a, q_bar, v_bar, tau_bar);
        detail::require_buffer(lambda, static_cast<std::size_t>(set.force_dimension()), "lambda");
#endif
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
            const std::size_t n = static_cast<std::size_t>(model.nv);
            const std::size_t m = static_cast<std::size_t>(set.force_dimension());
            T* vectors = workspace.constraint_vectors.data();
            T* values = workspace.constraint_values.data();
            std::fill(q_bar, q_bar + n, T(0));
            std::fill(v_bar, v_bar + n, T(0));
            ConstraintResult<T> result { };
            detail::constraint_run(model, workspace, nullptr, &vjp, set, q, v, references,
                external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                    const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                    result = detail::direct_primal(direct, context, model, settings, tau, a, lambda,
                        vectors + 2 * n, values + 2 * m);
                    // K (w1, y) = (a_bar, -lambda_bar), w2 = -y, with lambda_bar split into its
                    // range projection and null-space residual eta for redundant contacts.
                    T* y = values;
                    T* eta = values + 2 * m;
                    bool has_eta = false;
                    if (lambda_bar != nullptr) {
                        if (detail::direct_singular(direct)) {
                            has_eta = detail::direct_split_cotangent(direct, lambda_bar, y, eta);
                            detail::negate_values(y, direct.m);
                        } else {
                            for (std::size_t c = 0; c < m; ++c) {
                                y[c] = -lambda_bar[c];
                            }
                        }
                    } else {
                        for (std::size_t c = 0; c < m; ++c) {
                            y[c] = T(0);
                        }
                    }
                    detail::direct_solve(direct, a_bar, y, tau_bar, y);
                    detail::negate_values(y, direct.m);
                    context.q_bar_output = q_bar;
                    context.v_bar_output = v_bar;
                    context.a_bar_output = vectors + n;
                    detail::algorithm_core::constrained_aba_pullback(
                        context, root, settings, a, lambda, vectors, y, values + m, tau_bar);
                    if (has_eta) {
                        detail::direct_multiplier_lift(direct, lambda, vectors);
                        detail::algorithm_core::add_redundant_multiplier_vjp(
                            context, vectors, lambda, eta);
                    }
                });
            return result;
        }
        std::fill(q_bar, q_bar + model.nv, T(0));
        std::fill(v_bar, v_bar + model.nv, T(0));
        const std::size_t m_all = static_cast<std::size_t>(set.force_dimension());
        detail::reserve_constraints(workspace, set);
        if (settings.warm_start) {
            std::copy(lambda, lambda + m_all, workspace.constraint_values.data() + 3 * m_all);
        }
        detail::algorithm_core::ConstraintStatus<T> status { }, cotangent { };
        T cotangent_tol_scale { };
        // `projection`: with redundant contacts, lambda_bar onto what can change the forces.
        const auto run = [&](detail::ConstraintDirect<T>* projection) {
            std::fill(q_bar, q_bar + model.nv, T(0));
            std::fill(v_bar, v_bar + model.nv, T(0));
            if (projection != nullptr && settings.warm_start) {
                std::copy(workspace.constraint_values.data() + 3 * m_all,
                    workspace.constraint_values.data() + 4 * m_all, lambda);
            }
            detail::constraint_run(model, workspace, nullptr, &vjp, set, q, v, references,
                external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                    const SpatialMotion<T> root { Vec3<T> { }, -model.gravity };
                    const std::size_t n = static_cast<std::size_t>(model.nv);
                    const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                    T* vectors = workspace.constraint_vectors.data();
                    T* values = workspace.constraint_values.data();
                    T* guess = values + 3 * m;
                    T* delta = values + 4 * m;
                    context.tau_input = tau;
                    context.acceleration_output = a;
                    status = detail::algorithm_core::constrained_aba(
                        context, root, settings, a, lambda);
                    const T* cotangent_of_lambda = lambda_bar;
                    T* eta = nullptr;
                    bool has_eta = false;
                    if (projection != nullptr && lambda_bar != nullptr) {
                        detail::direct_frames(*projection, context);
                        if (detail::direct_singular(*projection)) {
                            T* projected = projection->dense.R2v;
                            eta = projection->dense.R2q;
                            has_eta = detail::direct_split_cotangent(
                                *projection, lambda_bar, projected, eta);
                            cotangent_of_lambda = projected;
                        }
                    }
                    context.q_bar_output = q_bar;
                    context.v_bar_output = v_bar;
                    context.a_bar_output = vectors + n;
                    const auto solve = [&](const auto& with) {
                        return detail::algorithm_core::constrained_aba_cotangent(context, root,
                            with, a, lambda, a_bar, cotangent_of_lambda, vectors, values,
                            values + m, tau_bar);
                    };
                    if (projection == nullptr && lambda_bar != nullptr) {
                        cotangent_tol_scale
                            = detail::algorithm_core::cotangent_redundant_tolerance_scale(
                                context, lambda_bar);
                        if (cotangent_tol_scale > T(0)) {
                            ConstraintSettings<T> attempt = settings;
                            attempt.tolerance = settings.tolerance * cotangent_tol_scale;
                            cotangent = solve(detail::algorithm_core::stop_at_stall(attempt));
                        } else {
                            cotangent = solve(settings);
                        }
                    } else {
                        cotangent = solve(settings);
                    }
                    if (has_eta) {
                        const T* delta_lambda = lambda;
                        if (settings.warm_start) {
                            for (std::size_t c = 0; c < m; ++c) {
                                delta[c] = lambda[c] - guess[c];
                            }
                            delta_lambda = delta;
                        }
                        detail::direct_multiplier_lift(*projection, delta_lambda, vectors);
                        detail::algorithm_core::add_redundant_multiplier_vjp(
                            context, vectors, delta_lambda, eta);
                    }
                });
        };
        run(nullptr);
        const T attempt_tol = settings.tolerance * cotangent_tol_scale;
        if (lambda_bar != nullptr && cotangent_tol_scale > T(0)
            && !(cotangent.residual_squared <= attempt_tol * attempt_tol)) {
            auto projection = detail::constraint_direct(model, workspace, set, settings, q);
            run(&projection);
        }
        return detail::finalize_recursive_result(
            status, model, workspace, set, q, v, tau, settings, references, external_forces);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_aba_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const T* a_bar, const T* lambda_bar, const ConstraintSettings<T>& settings, T* a, T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return constrained_aba_vjp(model.view(), workspace, vjp, set, q, v, tau, a_bar, lambda_bar,
            settings, a, lambda, q_bar, v_bar, tau_bar, references, external_forces);
    }

    // clang-format off
    /**
     * @brief `impulse_dynamics` and the cotangents of @f$(q,v)@f$ for @f$(\bar v^+,\bar\Lambda)@f$.
     *
     * @param v_plus_bar Cotangent of `v_plus`, length `nv`.
     * @param impulse_bar Cotangent of `impulse`; null is zero.
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> impulse_dynamics_vjp(const ModelView<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const T* v_plus_bar, const T* impulse_bar, const ConstraintSettings<T>& settings, T* v_plus,
        T* impulse, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_coordinate_arrays(model, v, v_plus_bar, v_plus, q_bar, v_bar);
        detail::require_buffer(impulse, static_cast<std::size_t>(set.force_dimension()), "impulse");
#endif
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
            const std::size_t n = static_cast<std::size_t>(model.nv);
            const std::size_t m = static_cast<std::size_t>(set.force_dimension());
            T* vectors = workspace.constraint_vectors.data();
            T* values = workspace.constraint_values.data();
            T* through = vectors + 5 * n;
            std::fill(q_bar, q_bar + n, T(0));
            std::fill(through, through + n, T(0));
            ConstraintResult<T> result { };
            detail::constraint_run(
                model, workspace, nullptr, &vjp, set, q, v, nullptr, [&](auto& context) {
                    T* free = values + 2 * m;
                    T* w = vectors + 2 * n;
                    T* zero = vectors + 3 * n;
                    T* w1 = vectors + n;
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
                    T* y = values;
                    T* eta = values + 2 * m;
                    bool has_eta = false;
                    if (impulse_bar != nullptr) {
                        if (detail::direct_singular(direct)) {
                            has_eta = detail::direct_split_cotangent(direct, impulse_bar, y, eta);
                            detail::negate_values(y, direct.m);
                        } else {
                            for (std::size_t c = 0; c < m; ++c) {
                                y[c] = -impulse_bar[c];
                            }
                        }
                    } else {
                        for (std::size_t c = 0; c < m; ++c) {
                            y[c] = T(0);
                        }
                    }
                    detail::direct_solve(direct, v_plus_bar, y, w1, y);
                    detail::negate_values(y, direct.m);
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.q_bar_output = q_bar;
                    context.v_bar_output = v_bar;
                    context.a_bar_output = through;
                    detail::algorithm_core::impulse_dynamics_pullback(
                        context, v_plus, impulse, w, w1, vectors, vectors + 4 * n, y, values + m);
                    if (has_eta) {
                        detail::direct_multiplier_lift(direct, impulse, vectors);
                        detail::algorithm_core::add_redundant_multiplier_vjp(
                            context, vectors, impulse, eta);
                    }
                });
            for (std::size_t i = 0; i < n; ++i) {
                v_plus[i] += v[i];
                v_bar[i] = v_plus_bar[i] + (T(1) + restitution) * through[i];
            }
            return result;
        }
        const std::size_t n = static_cast<std::size_t>(model.nv);
        const std::size_t m_all = static_cast<std::size_t>(set.force_dimension());
        detail::reserve_constraints(workspace, set);
        if (settings.warm_start) {
            std::copy(impulse, impulse + m_all, workspace.constraint_values.data() + 3 * m_all);
        }
        T* vectors = workspace.constraint_vectors.data();
        T* through_contacts = vectors + 5 * n;
        detail::algorithm_core::ConstraintStatus<T> status { }, cotangent { };
        T cotangent_tol_scale { };
        // `projection`: with redundant contacts, impulse_bar onto what can change the impulses.
        const auto run = [&](detail::ConstraintDirect<T>* projection) {
            std::fill(q_bar, q_bar + model.nv, T(0));
            std::fill(through_contacts, through_contacts + n, T(0));
            if (projection != nullptr && settings.warm_start) {
                std::copy(workspace.constraint_values.data() + 3 * m_all,
                    workspace.constraint_values.data() + 4 * m_all, impulse);
            }
            detail::constraint_run(
                model, workspace, nullptr, &vjp, set, q, v, nullptr, [&](auto& context) {
                    const std::size_t m = static_cast<std::size_t>(set.force_dimension());
                    T* values = workspace.constraint_values.data();
                    T* guess = values + 3 * m;
                    T* delta = values + 4 * m;
                    T* w = vectors + 2 * n;
                    T* zero = vectors + 3 * n;
                    status = detail::algorithm_core::impulse_dynamics(
                        context, settings, restitution, v_plus, impulse);
                    const T* cotangent_of_impulse = impulse_bar;
                    T* eta = nullptr;
                    bool has_eta = false;
                    if (projection != nullptr && impulse_bar != nullptr) {
                        detail::direct_frames(*projection, context);
                        if (detail::direct_singular(*projection)) {
                            T* projected = projection->dense.R2v;
                            eta = projection->dense.R2q;
                            has_eta = detail::direct_split_cotangent(
                                *projection, impulse_bar, projected, eta);
                            cotangent_of_impulse = projected;
                        }
                    }
                    for (std::size_t i = 0; i < n; ++i) {
                        w[i] = v_plus[i] + (T(1) + restitution) * v[i];
                        zero[i] = T(0);
                    }
                    context.v_input = zero;
                    context.dv_input = zero;
                    context.q_bar_output = q_bar;
                    context.v_bar_output = v_bar;
                    context.a_bar_output = through_contacts;
                    const auto solve = [&](const auto& with) {
                        return detail::algorithm_core::impulse_dynamics_cotangent(context, with,
                            v_plus, impulse, w, v_plus_bar, cotangent_of_impulse, vectors + n,
                            vectors, vectors + 4 * n, values, values + m);
                    };
                    if (projection == nullptr && impulse_bar != nullptr) {
                        cotangent_tol_scale
                            = detail::algorithm_core::cotangent_redundant_tolerance_scale(
                                context, impulse_bar);
                        if (cotangent_tol_scale > T(0)) {
                            ConstraintSettings<T> attempt = settings;
                            attempt.tolerance = settings.tolerance * cotangent_tol_scale;
                            cotangent = solve(detail::algorithm_core::stop_at_stall(attempt));
                        } else {
                            cotangent = solve(settings);
                        }
                    } else {
                        cotangent = solve(settings);
                    }
                    if (has_eta) {
                        const T* delta_impulse = impulse;
                        if (settings.warm_start) {
                            for (std::size_t c = 0; c < m; ++c) {
                                delta[c] = impulse[c] - guess[c];
                            }
                            delta_impulse = delta;
                        }
                        detail::direct_multiplier_lift(*projection, delta_impulse, vectors);
                        detail::algorithm_core::add_redundant_multiplier_vjp(
                            context, vectors, delta_impulse, eta);
                    }
                });
        };
        run(nullptr);
        const T attempt_tol = settings.tolerance * cotangent_tol_scale;
        if (impulse_bar != nullptr && cotangent_tol_scale > T(0)
            && !(cotangent.residual_squared <= attempt_tol * attempt_tol)) {
            auto projection = detail::constraint_direct(model, workspace, set, settings, q);
            run(&projection);
        }
        for (std::size_t i = 0; i < n; ++i) {
            v_plus[i] += v[i];
            v_bar[i] = v_plus_bar[i] + (T(1) + restitution) * through_contacts[i];
        }
        return detail::constraint_result(status, settings.tolerance);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics_vjp(const Model<T>& model, Workspace<T>& workspace,
        VjpWorkspace<T>& vjp, const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const T* v_plus_bar, const T* impulse_bar, const ConstraintSettings<T>& settings, T* v_plus,
        T* impulse, T* q_bar, T* v_bar)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return impulse_dynamics_vjp(model.view(), workspace, vjp, set, q, v, restitution,
            v_plus_bar, impulse_bar, settings, v_plus, impulse, q_bar, v_bar);
    }

} // namespace articulus
