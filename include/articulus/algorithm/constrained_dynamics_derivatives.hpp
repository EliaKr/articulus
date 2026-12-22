#pragma once

// clang-format off
/**
 * @file constrained_dynamics_derivatives.hpp
 * @brief Dense derivatives of the constrained dynamics and of the impulses (`constrained_dynamics.hpp`).
 *
 * @details
 * The implicit function theorem in closed form: the derivatives of the two equations at the solution (RNEA's with
 * the contacts, and the contact accelerations' by one walk from each contact to the root), then the system's inverse from
 * @f$M^{-1}@f$, @f$J_c@f$ and the Delassus matrix. With redundant contacts (constant contact Jacobian rank, cold start
 * or warm start already in the Delassus range), the Delassus matrix is singular: its factorization solves for the
 * range component and the null-space derivative of the frame-local least-norm forces is added to `dlambda_dq`. The matrices are row-major:
 * `da_dq[row * nv + column]`, `dlambda_dq[row * nv + column]` with `force_dimension()` rows.
 *
 * @guide{math,Section "Derivatives of the constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/detail/constraint_dense.hpp>
#include <articulus/algorithm/detail/core/constrained_aba_derivatives.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>

#include <algorithm>

namespace articulus
{

    namespace detail
    {

        // dR2/dq and, when `R2v` is given, dR2/dv in the contacts' frames, and J in the frames
        // (column-major, m x n), at the context's state.
        template <class Context, class T>
        void constraint_residual_matrices(Context& context, const ConstraintSettings<T>& settings,
            int n, int m, T* R2q, T* R2v, T* Jc)
        {
            const std::size_t size = static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
            for (T* matrix : { R2q, R2v, Jc }) {
                if (matrix != nullptr) {
                    std::fill(matrix, matrix + size, T(0));
                }
            }
            algorithm_core::forward_velocities(context);
            algorithm_core::forward_accelerations(context, SpatialMotion<T> { });
            algorithm_core::contact_world_transforms(context);
            algorithm_core::constraint_residual_derivatives(context, settings, R2q, R2v, Jc);
        }

        // The residual's derivatives, J and the frames' transforms; the factors follow from
        // scratch.solve.prepare().
        template <class Context, class T>
        void constraint_dense_matrices(Context& context, const ConstraintSettings<T>& settings,
            ConstraintDenseScratch<T>& scratch, int n, int m, bool velocity)
        {
            constraint_residual_matrices(
                context, settings, n, m, scratch.R2q, velocity ? scratch.R2v : nullptr, scratch.Jc);
            algorithm_core::store_constraint_frames(context, scratch.frames);
        }

        // For rank-deficient contacts, add the null-space derivative
        // T_c^-T (I - P_f) (d(J_f u)/dq - (d T_c^T / dq) lambda*) into row-major m x n
        // `dlambda_dq`.
        template <class T>
        void add_redundant_multiplier_derivatives(ConstraintDirect<T>& direct,
            const ModelView<T>& model, Workspace<T>& workspace, JvpWorkspace<T>& jvp,
            const ContactSet<T>& set, const T* q, const T* lambda, T* dlambda_dq)
        {
            if (dlambda_dq == nullptr || !direct_singular(direct)) {
                return;
            }
            const int n = direct.n, m = direct.m;
            const std::size_t size = static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
            auto& scratch = direct.dense;
            T* u = workspace.constraint_vectors.data();
            direct_multiplier_lift(direct, lambda, u);
            std::fill(scratch.R2q, scratch.R2q + size, T(0));
            constraint_run(model, workspace, &jvp, nullptr, set, q, static_cast<const T*>(nullptr),
                nullptr, [&](auto& context) {
                    algorithm_core::redundant_multiplier_local_derivatives(
                        context, u, lambda, scratch.R2q);
                });
            T* row_major = scratch.solve.r;
            for (int row = 0; row < m; ++row) {
                for (int col = 0; col < n; ++col) {
                    row_major[row * n + col] = scratch.R2q[col * m + row];
                }
            }
            direct_combine_range_and_nullspace(direct, dlambda_dq, row_major, n);
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief `constrained_aba` and its derivatives in @f$(q,v,\tau)@f$.
     *
     * The primal follows `settings.solver`: with `Direct` it comes from the same factorization as the derivatives,
     * in the same pass.
     *
     * @hint The derivatives factor the mass and Delassus matrices whatever the solver (one solve per column), so
     * `Direct` is the cheaper choice here: `Recursive` adds one iterative solve for the primal, which then matches
     * `constrained_aba` with the same settings exactly (warm start included). For one direction,
     * `constrained_aba_jvp` and `_vjp` are much cheaper than a dense matrix.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Scratch of `rnea_derivatives`.
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param set The contacts.
     * @param q Configuration, length `nq`.
     * @param v Velocity, length `nv`.
     * @param tau Joint torques, length `nv`.
     * @param settings The iteration and the Baumgarte gains, as `constrained_aba`'s.
     * @param a Output accelerations, length `nv`, as `constrained_aba`'s.
     * @param lambda Output contact forces, `set.force_dimension()` values, as `constrained_aba`'s (with
     *        `settings.warm_start` also the initial forces).
     * @param da_dq,da_dv,da_dtau Outputs, `nv x nv` row-major; any may be null.
     * @param dlambda_dq,dlambda_dv,dlambda_dtau Outputs, `force_dimension() x nv` row-major; any may be null.
     * @param references Optional Baumgarte references, as `constrained_aba`'s (or null).
     * @param external_forces Optional body-local wrenches, one per body, held constant in each body's frame;
     *        `nullptr` for none.
     * @complexity `crba`, `rnea_derivatives`, one pass with a walk to the root per contact, tree-sparse solves and
     * @f$O(n_v^2m+n_vm^2)@f$ dense products.
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> constrained_aba_derivatives(const ModelView<T>& model,
        Workspace<T>& workspace, DerivativeWorkspace<T>& derivatives, JvpWorkspace<T>& jvp,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const ConstraintSettings<T>& settings, T* a, T* lambda, T* da_dq, T* da_dv, T* da_dtau,
        T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_finite_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_coordinate_arrays(model, v, tau, a);
        detail::require_buffer(lambda, static_cast<std::size_t>(set.force_dimension()), "lambda");
#endif
        const int n = model.nv, m = set.force_dimension();
        const std::size_t M = static_cast<std::size_t>(m);
        const bool iterate = settings.solver == ConstraintSolver::Recursive;
        detail::reserve_constraints(workspace, set);
        if (iterate && settings.warm_start) {
            std::copy(lambda, lambda + M, workspace.constraint_values.data() + 3 * M);
        }
        ConstraintResult<T> result { };
        if (iterate) {
            result = constrained_aba(
                model, workspace, set, q, v, tau, settings, a, lambda, references, external_forces);
        }
        detail::ConstraintDirect<T> direct {
            detail::constraint_dense_scratch(model, workspace, set, settings, q), n, m
        };
        // One scratch: the solve's state (singular, refined) is set where it is factored.
        auto& scratch = direct.dense;
        detail::constraint_run(model, workspace, &jvp, nullptr, set, q, v, references,
            external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                if (iterate) {
                    context.a_input = a;
                    detail::constraint_dense_matrices(context, settings, scratch, n, m, true);
                    scratch.solve.prepare();
                    return;
                }
                // The primal on the factors, then the residual's derivatives at it.
                result = detail::direct_primal(direct, context, model, settings, tau, a, lambda,
                    workspace.constraint_vectors.data(), workspace.constraint_values.data());
                context.a_input = a;
                detail::algorithm_core::forward_accelerations(context, SpatialMotion<T> { });
                const std::size_t size = static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
                std::fill(scratch.R2q, scratch.R2q + size, T(0));
                std::fill(scratch.R2v, scratch.R2v + size, T(0));
                detail::algorithm_core::constraint_residual_derivatives(
                    context, settings, scratch.R2q, scratch.R2v);
            });
        rnea_derivatives(model, workspace, derivatives, q, v, a, external_forces,
            ContactForces<T> { &set, lambda }, scratch.Dq, scratch.Dv);
        for (int kind = 0; kind < 3; ++kind) {
            T* da = kind == 0 ? da_dq : kind == 1 ? da_dv : da_dtau;
            T* dlambda = kind == 0 ? dlambda_dq : kind == 1 ? dlambda_dv : dlambda_dtau;
            if (da == nullptr && dlambda == nullptr) {
                continue;
            }
            // Straight into the outputs when given.
            T* X = da != nullptr ? da : scratch.X;
            T* Y = dlambda != nullptr ? dlambda : scratch.Y;
            if (kind == 2) {
                scratch.solve.solve(nullptr, T(1), nullptr, T(0), n, X, Y);
            } else {
                scratch.solve.solve(kind == 0 ? scratch.Dq : scratch.Dv, T(-1),
                    kind == 0 ? scratch.R2q : scratch.R2v, T(-1), n, X, Y);
            }
            if (dlambda != nullptr) {
                detail::forces_rows_to_coordinates(scratch, n, Y);
            }
        }
        const T* delta_lambda = lambda;
        if (iterate && settings.warm_start) {
            T* guess = workspace.constraint_values.data() + 3 * M;
            T* delta = workspace.constraint_values.data() + 4 * M;
            for (std::size_t c = 0; c < M; ++c) {
                delta[c] = lambda[c] - guess[c];
            }
            delta_lambda = delta;
        }
        detail::add_redundant_multiplier_derivatives(
            direct, model, workspace, jvp, set, q, delta_lambda, dlambda_dq);
        return result;
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_aba_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, JvpWorkspace<T>& jvp, const ContactSet<T>& set,
        const T* q, const T* v, const T* tau, const ConstraintSettings<T>& settings, T* a,
        T* lambda, T* da_dq, T* da_dv, T* da_dtau, T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau,
        const T* references = nullptr, const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return constrained_aba_derivatives(model.view(), workspace, derivatives, jvp, set, q, v,
            tau, settings, a, lambda, da_dq, da_dv, da_dtau, dlambda_dq, dlambda_dv, dlambda_dtau,
            references, external_forces);
    }

    // clang-format off
    /**
     * @brief `impulse_dynamics` and its derivatives in @f$(q,v)@f$.
     *
     * The primal follows `settings.solver`, as in `constrained_aba_derivatives`.
     *
     * @hint As there, `Direct` is the cheaper choice: the factorization is built either way, and `Recursive` adds one
     * iterative solve for the primal.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param derivatives Derivative scratch paired with `model` (see `DerivativeWorkspace`).
     * @param jvp JVP scratch paired with `model` (see `JvpWorkspace`).
     * @param set The contacts.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param restitution The coefficient @f$e@f$, as `impulse_dynamics`'s.
     * @param settings The iteration settings, as `impulse_dynamics`'s.
     * @param v_plus Output velocity after the impact, length `nv`.
     * @param impulse Output impulses, `set.force_dimension()` values, as `impulse_dynamics`'s.
     * @param dv_plus_dq,dv_plus_dv Outputs, `nv x nv` row-major; either may be null.
     * @param dimpulse_dq,dimpulse_dv Outputs, `force_dimension() x nv` row-major; either may be null.
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> impulse_dynamics_derivatives(const ModelView<T>& model,
        Workspace<T>& workspace, DerivativeWorkspace<T>& derivatives, JvpWorkspace<T>& jvp,
        const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* dv_plus_dq, T* dv_plus_dv,
        T* dimpulse_dq, T* dimpulse_dv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_restitution(restitution, "impulse_dynamics_derivatives: restitution");
        detail::require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_finite_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_coordinate_arrays(model, v, v_plus);
        detail::require_buffer(impulse, static_cast<std::size_t>(set.force_dimension()), "impulse");
#endif
        const int n = model.nv, m = set.force_dimension();
        const std::size_t N = static_cast<std::size_t>(n);
        const std::size_t M = static_cast<std::size_t>(m);
        const bool iterate = settings.solver == ConstraintSolver::Recursive;
        detail::reserve_constraints(workspace, set);
        if (iterate && settings.warm_start) {
            std::copy(impulse, impulse + M, workspace.constraint_values.data() + 3 * M);
        }
        ConstraintResult<T> result { };
        if (iterate) {
            result = impulse_dynamics(
                model, workspace, set, q, v, restitution, settings, v_plus, impulse);
        }
        detail::ConstraintDirect<T> direct {
            detail::constraint_dense_scratch(model, workspace, set, settings, q), n, m
        };
        // One scratch: the solve's state (singular, refined) is set where it is factored.
        auto& scratch = direct.dense;
        T* vectors = workspace.constraint_vectors.data();
        T* jump = vectors;
        T* w = vectors + N;
        T* zero = vectors + 2 * N;
        std::fill(zero, zero + N, T(0));
        // R2 = J_c (dv_jump + (1 + e) v): the contact accelerations at rest with a = w, and
        // dR2/dv = (1 + e) J_c.
        const ConstraintSettings<T> plain { };
        detail::constraint_run(
            model, workspace, &jvp, nullptr, set, q, v, nullptr, [&](auto& context) {
                detail::algorithm_core::forward_velocities(context);
                detail::algorithm_core::contact_world_transforms(context);
                if (iterate) {
                    for (std::size_t i = 0; i < N; ++i) {
                        jump[i] = v_plus[i] - v[i];
                    }
                } else {
                    // The primal on the factors: K (dv_jump, impulse_f) = (0, -(1 + e) P V_f).
                    T* r = workspace.constraint_values.data();
                    detail::algorithm_core::impulse_offsets(context, restitution);
                    for (int contact = 0; contact < set.size(); ++contact) {
                        detail::algorithm_core::store_contact_motion(
                            context, r, contact, context.constraint_offset(contact) * T(-1));
                    }
                    detail::direct_frames(direct, context);
                    result.iterations = detail::direct_solve_frames(
                        direct, static_cast<const T*>(nullptr), r, jump, impulse);
                    detail::negate_values(r, m);
                    result.residual = detail::direct_residual_frames(direct, jump, r);
                    result.converged = result.residual <= settings.tolerance;
                    result.compatible = result.converged || !detail::direct_singular(direct)
                        || direct.dense.solve.is_compatible(settings.tolerance);
                    for (std::size_t i = 0; i < N; ++i) {
                        v_plus[i] = v[i] + jump[i];
                    }
                }
                for (std::size_t i = 0; i < N; ++i) {
                    w[i] = v_plus[i] + restitution * v[i];
                }
                context.v_input = zero;
                context.a_input = w;
                const std::size_t size = N * static_cast<std::size_t>(m);
                std::fill(scratch.R2q, scratch.R2q + size, T(0));
                if (iterate) {
                    std::fill(scratch.Jc, scratch.Jc + size, T(0));
                    detail::algorithm_core::store_constraint_frames(context, scratch.frames);
                }
                detail::algorithm_core::forward_velocities(context);
                detail::algorithm_core::forward_accelerations(context, SpatialMotion<T> { });
                detail::algorithm_core::constraint_residual_derivatives(
                    context, plain, scratch.R2q, nullptr, iterate ? scratch.Jc : nullptr);
            });
        if (iterate) {
            scratch.solve.prepare();
        }
        // R1 = M dv_jump - J_c^T Lambda is RNEA at rest without gravity.
        const ContactForces<T> impulses { &set, impulse };
        detail::rnea_derivatives_at_rest(
            model, workspace, derivatives, q, zero, jump, &impulses, scratch.Dq);
        if (dv_plus_dq != nullptr || dimpulse_dq != nullptr) {
            T* X = dv_plus_dq != nullptr ? dv_plus_dq : scratch.X;
            T* Y = dimpulse_dq != nullptr ? dimpulse_dq : scratch.Y;
            scratch.solve.solve(scratch.Dq, T(-1), scratch.R2q, T(-1), n, X, Y);
            detail::forces_rows_to_coordinates(scratch, n, Y);
            const T* delta_impulse = impulse;
            if (iterate && settings.warm_start) {
                T* guess = workspace.constraint_values.data() + 3 * M;
                T* delta = workspace.constraint_values.data() + 4 * M;
                for (std::size_t c = 0; c < M; ++c) {
                    delta[c] = impulse[c] - guess[c];
                }
                delta_impulse = delta;
            }
            detail::add_redundant_multiplier_derivatives(
                direct, model, workspace, jvp, set, q, delta_impulse, dimpulse_dq);
        }
        if (dv_plus_dv != nullptr || dimpulse_dv != nullptr) {
            // R1 does not depend on v: B1 is zero.
            T* X = dv_plus_dv != nullptr ? dv_plus_dv : scratch.X;
            T* Y = dimpulse_dv != nullptr ? dimpulse_dv : scratch.Y;
            scratch.solve.solve(nullptr, T(0), scratch.Jc, -(T(1) + restitution), n, X, Y);
            for (std::size_t i = 0; i < N; ++i) {
                X[i * N + i] += T(1);
            }
            detail::forces_rows_to_coordinates(scratch, n, Y);
        }
        return result;
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics_derivatives(const Model<T>& model, Workspace<T>& workspace,
        DerivativeWorkspace<T>& derivatives, JvpWorkspace<T>& jvp, const ContactSet<T>& set,
        const T* q, const T* v, T restitution, const ConstraintSettings<T>& settings, T* v_plus,
        T* impulse, T* dv_plus_dq, T* dv_plus_dv, T* dimpulse_dq, T* dimpulse_dv)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return impulse_dynamics_derivatives(model.view(), workspace, derivatives, jvp, set, q, v,
            restitution, settings, v_plus, impulse, dv_plus_dq, dv_plus_dv, dimpulse_dq,
            dimpulse_dv);
    }

} // namespace articulus
