#pragma once

// clang-format off
/**
 * @file constrained_dynamics.hpp
 * @brief The forward dynamics under contact constraints, the impulses of an impact, and the Delassus matrix;
 * their tangents, cotangents and dense derivatives are in `constrained_dynamics_jvp.hpp`,
 * `constrained_dynamics_vjp.hpp` and `constrained_dynamics_derivatives.hpp`.
 *
 * @details
 * `constrained_aba` solves @f$Ma+h-J_c^{\mathsf T}\lambda=\tau@f$ with @f$J_ca+\dot J_cv+\gamma=0@f$ for the
 * accelerations and the contact forces together. The constraint is `contact_acceleration` set to zero, so a point
 * contact keeps its classical acceleration at zero, and @f$\gamma@f$ is the optional Baumgarte term of the settings.
 * The forces are in the contacts' coordinates, as the dynamics of `contacts.hpp` take them. The solve is a proximal
 * iteration whose inner solve is ABA with the contacts' constrained directions added to their bodies' inertias, so
 * each refinement is @f$O(N_b)@f$; redundant contacts converge to the forces of least norm.
 *
 * `impulse_dynamics` gives the velocity after an impact, @f$M(v^+-v)=J_c^{\mathsf T}\Lambda@f$ with
 * @f$J_cv^+=-e\,J_cv@f$, and `delassus` the matrix @f$G=J_cM^{-1}J_c^{\mathsf T}@f$ in the contacts' coordinates.
 *
 * @guide{math,Section "Constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/contacts.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/detail/constraint_dense.hpp>
#include <articulus/algorithm/detail/core/constrained_aba.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace articulus
{

    namespace detail
    {

        template <class T> void validate_constraint_settings(const ConstraintSettings<T>& settings)
        {
            if (settings.solver != ConstraintSolver::Recursive
                && settings.solver != ConstraintSolver::Direct) {
                throw std::invalid_argument("ConstraintSettings: invalid solver");
            }
            if (!std::isfinite(settings.tolerance) || settings.tolerance < T(0)) {
                throw std::invalid_argument(
                    "ConstraintSettings: tolerance must be finite and non-negative");
            }
            if (!std::isfinite(settings.Kp) || !std::isfinite(settings.Kd)) {
                throw std::invalid_argument("ConstraintSettings: Kp and Kd must be finite");
            }
            if (settings.max_iterations < 0) {
                throw std::invalid_argument(
                    "ConstraintSettings: max_iterations must not be negative");
            }
            if (settings.solver == ConstraintSolver::Direct) {
                if (!std::isfinite(settings.mu) || !(settings.mu >= T(0))) {
                    throw std::invalid_argument(
                        "ConstraintSettings: the direct solver needs finite mu >= 0");
                }
                return;
            }
            if (!std::isfinite(settings.mu) || !(settings.mu > T(0))) {
                throw std::invalid_argument("ConstraintSettings: mu must be finite and positive");
            }
            if (!std::isfinite(settings.mu_min) || !(settings.mu_min > T(0))
                || settings.mu_min > settings.mu || !std::isfinite(settings.mu_decrease)
                || !(settings.mu_decrease > T(0) && settings.mu_decrease < T(1))) {
                throw std::invalid_argument(
                    "ConstraintSettings: need 0 < mu_min <= mu and 0 < mu_decrease < 1");
            }
            if (!std::isfinite(settings.mu_stall)) {
                throw std::invalid_argument("ConstraintSettings: mu_stall must be finite");
            }
        }

        // The dense solve has no room for contact forces without degrees of freedom (and the
        // Delassus matrix would be zero), so constrained dynamics reject such a model.
        template <class T> void require_degrees_of_freedom(int nv, const ContactSet<T>& set)
        {
            if (nv == 0 && set.force_dimension() > 0) {
                throw std::invalid_argument(
                    "constrained dynamics: contacts need a model with degrees of freedom");
            }
        }

        // The per-contact scratch, sized on first use by a set.
        template <class T>
        void reserve_constraints(Workspace<T>& workspace, const ContactSet<T>& set)
        {
            const std::size_t count = static_cast<std::size_t>(set.size());
            if (workspace.constraint_force.size() < count) {
                workspace.constraint_force.resize(count);
                workspace.constraint_base_force.resize(count);
                workspace.constraint_offset.resize(count);
            }
            const std::size_t values = static_cast<std::size_t>(set.force_dimension()) * 5;
            if (workspace.constraint_values.size() < values) {
                workspace.constraint_values.resize(values);
            }
        }

        // The context of the constrained dynamics: the products' context with ABA's factors, the
        // constraint scratch, and without a JVP workspace the mass solve's arrays from the
        // workspace.
        template <bool HasMimic, class T>
        DynamicsContext<T, HasMimic> constraint_context(const ModelView<T>& model,
            Workspace<T>& workspace, typename not_deduced<JvpWorkspace<T>>::type* jvp,
            typename not_deduced<VjpWorkspace<T>>::type* vjp)
        {
            auto context = dynamics_product_context<HasMimic>(model, workspace, jvp, vjp, nullptr);
            context.articulated_U_data = workspace.articulated_U.data();
            context.articulated_D_factor_data = workspace.articulated_D_factor.data();
            context.articulated_D_inverse_scalar_data
                = workspace.articulated_D_inverse_scalar.data();
            context.articulated_u_data = workspace.articulated_u.data();
            if constexpr (HasMimic) {
                auto& scratch = workspace.mimic_aba;
                context.mimic_ub_data = scratch.ub.data();
                context.mimic_ustar_data = scratch.ustar.data();
                context.mimic_dacc_data = scratch.dacc.data();
                context.mimic_dstar_data = scratch.dstar.data();
                context.mimic_eacc_data = scratch.eacc.data();
                context.mimic_estar_data = scratch.estar.data();
                context.mimic_value_data = scratch.value.data();
                context.mimic_tmp_data = scratch.tmp.data();
                context.mimic_sq_offset_data = scratch.sq_offset.data();
            }
            context.constraint_force_data = workspace.constraint_force.data();
            context.constraint_base_force_data = workspace.constraint_base_force.data();
            context.constraint_offset_data = workspace.constraint_offset.data();
            context.constraint_step_data = workspace.constraint_step.data();
            context.constraint_base_data = workspace.constraint_base.data();
            if (jvp == nullptr) {
                context.tangent_force_data = workspace.f.data();
                context.tangent_acceleration_data = workspace.constraint_acceleration.data();
            }
            return context;
        }

        // `run(context)` with the set attached at q, and the bodies' velocities at v when given.
        // The body-local wrenches and their tangents (either null) are those of `aba`.
        template <class T, class Run>
        void constraint_run(const ModelView<T>& model, Workspace<T>& workspace,
            typename not_deduced<JvpWorkspace<T>>::type* jvp,
            typename not_deduced<VjpWorkspace<T>>::type* vjp, const ContactSet<T>& set, const T* q,
            typename not_deduced<const T>::type* v, typename not_deduced<const T>::type* references,
            typename not_deduced<const SpatialForce<T>>::type* external_forces,
            typename not_deduced<const SpatialForce<T>>::type* external_force_tangents, Run&& run)
        {
            require_degrees_of_freedom(model.nv, set);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            if (jvp != nullptr) {
                validate_jvp_workspace(model, *jvp);
            }
            if (vjp != nullptr) {
                validate_vjp_workspace(model, *vjp);
            }
            require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
            require_contact_set(model, set);
            if (references != nullptr) {
                require_buffer(
                    references, static_cast<std::size_t>(set.size()) * 7, "contact references");
            }
#endif
            reserve_constraints(workspace, set);
            workspace.invalidate_body_state();
            compute_dynamics_kinematics(model, q, workspace);
            if (v != nullptr) {
                compute_velocities(model, workspace, v);
            }
            const ContactForces<T> contacts { &set };
            const auto go = [&](auto mimic) {
                auto context
                    = constraint_context<decltype(mimic)::value>(model, workspace, jvp, vjp);
                AttachedContacts<T> attached;
                attach_contacts(context, workspace, &contacts, attached);
                context.v_input = v;
                context.constraint_references = references;
                context.external_forces = external_forces;
                context.external_force_tangents = external_force_tangents;
                run(context);
            };
            if (model.nmimic > 0) {
                go(std::true_type { });
            } else {
                go(std::false_type { });
            }
        }

        template <class T, class Run>
        void constraint_run(const ModelView<T>& model, Workspace<T>& workspace,
            typename not_deduced<JvpWorkspace<T>>::type* jvp,
            typename not_deduced<VjpWorkspace<T>>::type* vjp, const ContactSet<T>& set, const T* q,
            typename not_deduced<const T>::type* v, typename not_deduced<const T>::type* references,
            Run&& run)
        {
            constraint_run(model, workspace, jvp, vjp, set, q, v, references,
                static_cast<const SpatialForce<T>*>(nullptr),
                static_cast<const SpatialForce<T>*>(nullptr), std::forward<Run>(run));
        }

        // The dense scratch with M at q (CRBA); the frames, J in them and the factors come from
        // a run (direct_frames, or the dense derivatives' matrices).
        template <class T>
        ConstraintDenseScratch<T> constraint_dense_scratch(const ModelView<T>& model,
            Workspace<T>& workspace, const ContactSet<T>& set,
            const ConstraintSettings<T>& settings, const T* q)
        {
            require_degrees_of_freedom(model.nv, set);
            const std::size_t size
                = constraint_dense_size<T>(model.nv, set.force_dimension(), set.size());
            if (workspace.constraint_dense.size() < size) {
                workspace.constraint_dense.resize(size);
            }
            auto scratch = constraint_dense_layout(
                workspace.constraint_dense.data(), model, set.view(), settings);
            crba(model, workspace, q, scratch.M);
            return scratch;
        }

        template <class T>
        ConstraintDirect<T> constraint_direct(const ModelView<T>& model, Workspace<T>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q)
        {
            reserve_constraints(workspace, set);
            return { constraint_dense_scratch(model, workspace, set, settings, q), model.nv,
                set.force_dimension() };
        }

        // The frames, J in them and the factors, inside a run whose world transforms are done.
        template <class T, class Context>
        void direct_frames(ConstraintDirect<T>& direct, Context& context)
        {
            auto& dense = direct.dense;
            std::fill(dense.Jc, dense.Jc + static_cast<std::size_t>(direct.n) * direct.m, T(0));
            algorithm_core::store_constraint_frames(context, dense.frames);
            algorithm_core::constraint_frame_jacobian(context, dense.Jc);
            dense.solve.prepare();
        }

        // The direct primal inside a run (kinematics and velocities done): a and lambda from one
        // solve of K (a, lambda_f) = (tau - h, -rho), h and rho the torques and the contacts'
        // residual of RNEA at a = 0, then the frames and the factors. h and r are scratch (nv, m).
        template <class T, class Context>
        ConstraintResult<T> direct_primal(ConstraintDirect<T>& direct, Context& context,
            const ModelView<T>& model, const ConstraintSettings<T>& settings, const T* tau, T* a,
            T* lambda, T* h, T* r)
        {
            std::fill(a, a + model.nv, T(0));
            context.a_input = a;
            algorithm_core::constraint_rnea_free(
                context, SpatialMotion<T> { Vec3<T> { }, -model.gravity }, settings, h, r);
            direct_frames(direct, context);
            for (int i = 0; i < model.nv; ++i) {
                h[i] = tau[i] - h[i];
            }
            negate_values(r, direct.m);
            const int iterations = direct_solve_frames(direct, h, r, a, lambda);
            negate_values(r, direct.m);
            const T residual = direct_residual_frames(direct, a, r);
            const bool converged = residual <= settings.tolerance;
            const bool compatible = converged || !direct_singular(direct)
                || direct.dense.solve.is_compatible(settings.tolerance);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (!compatible) {
                throw std::runtime_error(
                    "constrained dynamics: incompatible constraint right-hand side on redundant "
                    "contacts (b is not in range(J_c))");
            }
#endif
            return { iterations, residual, converged, compatible };
        }

        template <class T>
        ConstraintResult<T> constraint_result(
            const algorithm_core::ConstraintStatus<T>& status, T tolerance)
        {
            const T residual = math::sqrt(status.residual_squared);
            const bool converged = residual <= tolerance;
            return { status.iterations, residual, converged, true };
        }

        // Check whether a non-converged recursive constrained_aba solve failed due to an
        // incompatible constraint RHS (b not in range(J_c)) on redundant contacts.
        template <class T>
        bool check_recursive_compatibility(const ModelView<T>& model, Workspace<T>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* tau,
            const ConstraintSettings<T>& settings, const T* references,
            const SpatialForce<T>* external_forces)
        {
            if (set.force_dimension() == 0) {
                return true;
            }
            auto direct = constraint_direct(model, workspace, set, settings, q);
            bool compatible = true;
            constraint_run(model, workspace, nullptr, nullptr, set, q, v, references,
                external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                    const std::size_t n = static_cast<std::size_t>(model.nv);
                    T* zero_a = workspace.constraint_vectors.data();
                    T* h = zero_a + n;
                    T* r = workspace.constraint_values.data();
                    std::fill(zero_a, zero_a + n, T(0));
                    context.a_input = zero_a;
                    algorithm_core::constraint_rnea_free(
                        context, SpatialMotion<T> { Vec3<T> { }, -model.gravity }, settings, h, r);
                    direct_frames(direct, context);
                    if (!direct_singular(direct)) {
                        return;
                    }
                    for (int i = 0; i < model.nv; ++i) {
                        h[i] = tau[i] - h[i];
                    }
                    negate_values(r, direct.m);
                    // Populate direct.dense.solve.r = -rho_free = B2 - J_loc M^-1 (tau - h).
                    direct.dense.solve.solve(h, T(1), r, T(1), 1, direct.dense.X, direct.dense.Y);
                    compatible = direct.dense.solve.is_compatible(settings.tolerance);
                });
            return compatible;
        }

        template <class T>
        ConstraintResult<T> finalize_recursive_result(
            const algorithm_core::ConstraintStatus<T>& status, const ModelView<T>& model,
            Workspace<T>& workspace, const ContactSet<T>& set, const T* q, const T* v, const T* tau,
            const ConstraintSettings<T>& settings, const T* references,
            const SpatialForce<T>* external_forces)
        {
            ConstraintResult<T> result = constraint_result(status, settings.tolerance);
            if (!result.converged && std::isfinite(result.residual)) {
                result.compatible = check_recursive_compatibility(
                    model, workspace, set, q, v, tau, settings, references, external_forces);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                if (!result.compatible) {
                    throw std::runtime_error(
                        "constrained dynamics: incompatible constraint right-hand side on "
                        "redundant contacts (b is not in range(J_c))");
                }
#endif
            }
            return result;
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief The accelerations and contact forces of the constrained dynamics.
     *
     * Solves @f$M(q)a+h(q,v)-J_c(q)^{\mathsf T}\lambda=\tau@f$ and @f$J_ca+\dot J_cv+\gamma=0@f$, where the
     * second is `contact_acceleration` plus the Baumgarte term
     * @f$\gamma=K_dJ_cv+K_pe@f$ of `settings`, @f$e@f$ being each contact frame's placement error against its
     * reference in the contact's coordinates (the position error of a point contact, the logarithm of
     * @f$M_{\mathrm{ref}}^{-1}M_f@f$ of a wrench contact).
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param set The contacts.
     * @param q Configuration, length `nq`.
     * @param v Velocity, length `nv`.
     * @param tau Joint torques, length `nv`.
     * @param settings The iteration and the Baumgarte gains.
     * @param a Output accelerations, length `nv`.
     * @param lambda Output contact forces, `set.force_dimension()` values in the contacts' coordinates; with
     *        `settings.warm_start` also the recursive solver's initial forces. The outputs must not alias
     *        the inputs (`v` included) or each other.
     * @param references Optional reference placements, 7 values per contact: a unit quaternion
     * @param external_forces Optional body-local wrenches, one per body, held constant in each body's frame;
     *        `nullptr` for none.
     *        @f$(w,x,y,z)@f$ and a position in the world, as a free-flyer configuration (the rotation of a point
     *        contact is not read). Without them `Kp` is not used.
     * @return The refinements taken and the norm of the final constraint residual (in the contacts' frames).
     *
     * @impl
     * A proximal iteration on @f$\lambda@f$: ABA on @f$M+\mu^{-1}J_c^{\mathsf T}J_c@f$, whose extra term is a
     * constant inertia on each contact's body, then matrix-free solves on the same factors as @f$\lambda@f$ is
     * refined. The forces returned satisfy the dynamics exactly for the accelerations returned. The `Direct` solver
     * factors CRBA's @f$M=L^{\mathsf T}DL@f$ on the tree's sparsity and solves the Delassus system from that factor.
     *
     * @complexity @f$O(N_b)@f$ per refinement; `Direct`: CRBA, one RNEA, the tree-sparse factorization and
     * @f$O(n_vm^2+m^3)@f$.
     * @guide{math,Section "Constrained dynamics"}
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> constrained_aba(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_coordinate_arrays(model, v, tau, a);
        detail::require_buffer(
            lambda, static_cast<std::size_t>(set.force_dimension()), "lambda output");
#endif
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
            ConstraintResult<T> result { };
            detail::constraint_run(model, workspace, nullptr, nullptr, set, q, v, references,
                external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                    result = detail::direct_primal(direct, context, model, settings, tau, a, lambda,
                        workspace.constraint_vectors.data(), workspace.constraint_values.data());
                });
            return result;
        }
        detail::algorithm_core::ConstraintStatus<T> status { };
        detail::constraint_run(model, workspace, nullptr, nullptr, set, q, v, references,
            external_forces, static_cast<const SpatialForce<T>*>(nullptr), [&](auto& context) {
                context.tau_input = tau;
                context.acceleration_output = a;
                status = detail::algorithm_core::constrained_aba(
                    context, SpatialMotion<T> { Vec3<T> { }, -model.gravity }, settings, a, lambda);
            });
        return detail::finalize_recursive_result(
            status, model, workspace, set, q, v, tau, settings, references, external_forces);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> constrained_aba(const Model<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references = nullptr,
        const SpatialForce<T>* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return constrained_aba(model.view(), workspace, set, q, v, tau, settings, a, lambda,
            references, external_forces);
    }

    // clang-format off
    /**
     * @brief The velocity after an impact and its contact impulses.
     *
     * Solves @f$M(q)(v^+-v)-J_c(q)^{\mathsf T}\Lambda=0@f$ and @f$J_cv^+=-e\,J_cv@f$, with @f$J_cv@f$ the
     * contacts' velocities in their coordinates.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param set The contacts.
     * @param q Configuration, length `nq`.
     * @param v Generalized velocity, length `nv`.
     * @param restitution The coefficient @f$e@f$, 0 for an impact that stops the contacts.
     * @param settings The iteration settings (solver, tolerances, warm start).
     * @param v_plus Output velocity after the impact, length `nv`.
     * @param impulse Output impulses @f$\Lambda@f$, `set.force_dimension()` values in the contacts'
     *        coordinates; with `settings.warm_start` also the recursive solver's initial impulses. The
     *        outputs must not alias the inputs (`v_plus` is not updated in place from `v`) or each other.
     * @complexity @f$O(N_b)@f$ per refinement, as `constrained_aba`.
     */
    // clang-format on
    template <class T>
    ConstraintResult<T> impulse_dynamics(const ModelView<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        if (!std::isfinite(restitution)) {
            throw std::invalid_argument("impulse_dynamics: restitution must be finite");
        }
        detail::require_coordinate_arrays(model, v, v_plus);
        detail::require_buffer(
            impulse, static_cast<std::size_t>(set.force_dimension()), "impulse output");
#endif
        if (settings.solver == ConstraintSolver::Direct) {
            auto direct = detail::constraint_direct(model, workspace, set, settings, q);
            T* r = workspace.constraint_values.data();
            detail::constraint_run(
                model, workspace, nullptr, nullptr, set, q, v, nullptr, [&](auto& context) {
                    detail::algorithm_core::impulse_free_residual(context, restitution, r);
                    detail::direct_frames(direct, context);
                });
            detail::negate_values(r, direct.m);
            const int iterations
                = detail::direct_solve(direct, static_cast<const T*>(nullptr), r, v_plus, impulse);
            detail::negate_values(r, direct.m);
            const T residual = detail::direct_residual(direct, v_plus, r);
            for (int i = 0; i < model.nv; ++i) {
                v_plus[i] += v[i];
            }
            const bool converged = residual <= settings.tolerance;
            const bool compatible = converged || !detail::direct_singular(direct)
                || direct.dense.solve.is_compatible(settings.tolerance);
            return { iterations, residual, converged, compatible };
        }
        detail::algorithm_core::ConstraintStatus<T> status { };
        detail::constraint_run(
            model, workspace, nullptr, nullptr, set, q, v, nullptr, [&](auto& context) {
                status = detail::algorithm_core::impulse_dynamics(
                    context, settings, restitution, v_plus, impulse);
            });
        for (int i = 0; i < model.nv; ++i) {
            v_plus[i] += v[i];
        }
        return detail::constraint_result(status, settings.tolerance);
    }

    /** @overload */
    template <class T>
    ConstraintResult<T> impulse_dynamics(const Model<T>& model, Workspace<T>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        return impulse_dynamics(
            model.view(), workspace, set, q, v, restitution, settings, v_plus, impulse);
    }

    // clang-format off
    /**
     * @brief The Delassus matrix @f$G=J_c(q)M(q)^{-1}J_c(q)^{\mathsf T}+\epsilon I@f$ in the contacts' coordinates,
     * `force_dimension() x force_dimension()`, column-major: `G[column * force_dimension() + row]`.
     *
     * @param model Articulated model.
     * @param workspace Scratch paired with `model`.
     * @param set The contacts.
     * @param q Configuration, length `nq`.
     * @param G Output, `set.force_dimension()` squared values, column-major as above.
     * @param damping @f$\epsilon\ge0@f$, added to the diagonal.
     * @complexity `crba`, the tree-sparse factorization of @f$M@f$, and @f$O(n_vm^2)@f$ products at most.
     */
    // clang-format on
    template <class T>
    void delassus(const ModelView<T>& model, Workspace<T>& workspace, const ContactSet<T>& set,
        const T* q, T* G, T damping = T(0))
    {
        const int m = set.force_dimension();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::require_buffer(
            G, static_cast<std::size_t>(m) * static_cast<std::size_t>(m), "G output");
        if (!std::isfinite(damping) || damping < T(0)) {
            throw std::invalid_argument("delassus: damping must be finite and non-negative");
        }
#endif
        auto scratch
            = detail::constraint_dense_scratch(model, workspace, set, ConstraintSettings<T> { }, q);
        detail::constraint_run(
            model, workspace, nullptr, nullptr, set, q, nullptr, nullptr, [&](auto& context) {
                detail::algorithm_core::contact_world_transforms(context);
                std::fill(scratch.Jc, scratch.Jc + static_cast<std::size_t>(model.nv) * m, T(0));
                detail::algorithm_core::store_constraint_frames(context, scratch.frames);
                detail::algorithm_core::constraint_frame_jacobian(context, scratch.Jc);
            });
        scratch.solve.prepare(G, false);
        // G = T G_f T^T: T on every column, then on every row.
        detail::constraint_frame_map(
            scratch.set, scratch.frames, detail::ConstraintMap::motion_to_coordinates, G, m);
        for (int row = 0; row < m; ++row) {
            detail::constraint_frame_map(scratch.set, scratch.frames,
                detail::ConstraintMap::motion_to_coordinates, G + row * m);
        }
        for (int i = 0; i < m; ++i) {
            G[i * m + i] += damping;
        }
    }

    /** @overload */
    template <class T>
    void delassus(const Model<T>& model, Workspace<T>& workspace, const ContactSet<T>& set,
        const T* q, T* G, T damping = T(0))
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        delassus(model.view(), workspace, set, q, G, damping);
    }

} // namespace articulus
