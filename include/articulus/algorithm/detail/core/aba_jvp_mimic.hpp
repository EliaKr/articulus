#pragma once

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>

// Constraint-embedding companion to aba_jvp_mimic.hpp's matrix-free M(q)^-1 solve,
// for a model with mimic joints. The identity is unchanged (see aba_jvp.hpp):
// differentiating RNEA(q, v, ABA(q, v, tau)) = tau still gives
// M_y(q) . d(a) = dtau - g, with g = rnea_jvp's own tangent pass (da = 0),
// evaluated in the model's INDEPENDENT (public) coordinates y. What changes is
// only the linear solve: M_y is no longer factored by plain backward_aba/
// forward_aba, but by the constraint-embedding recursion of aba_mimic.hpp
// (a bordered Schur complement eliminated at each cluster's lowest common
// ancestor). Rather than differentiate that factorization, this sends a
// SECOND, RHS-only pass through the SAME elimination tree backward_aba_clustered()
// already built: every coefficient (U, D-factor/Dinv, Ub, Ustar, Dstar) is a
// pure function of q alone and is reused verbatim; only the eliminated
// right-hand side (the bias/e/u quantities) is recomputed from the residual
// r = dtau - g in place of tau/bias.
//
// Scratch reuse (all free once a real aba_jvp() mimic call reaches this
// point -- see aba_jvp.hpp for how the public wrapper points these at the
// right buffers): the spatial RHS p_i reuses tangent_force (as in the plain
// case), the per-joint eliminated "u" reuses articulated_u (the primal u is
// already spent by forward_aba_clustered()), the cluster RHS e/e* reuses
// mimic_eacc/mimic_estar (the primal bias-based e/e* are likewise already
// spent), and the recovered delta-y reuses mimic_value (the primal y is
// already spent). articulated_U, articulated_D_factor/D_inverse_scalar,
// mimic_ub, mimic_ustar and mimic_dstar must NOT be touched: they are this
// solve's M_y factorization, left behind by the primal aba_clustered() call
// that must already have run successfully on this context.
namespace articulus::detail::algorithm_core
{

    // Zeroes only the cluster RHS scratch (eacc/estar); unlike
    // initialize_mimic_clusters(), ub/ustar/dacc/dstar are left untouched --
    // they hold the M_y factorization this solve reuses.
    template <class Context> ARTICULUS_HD void initialize_mimic_clusters_rhs(Context& context)
    {
        using V = typename Context::value_type;
        const auto& model = context.mimic_view();
        const int slots = model.alive_offset[model.njoints];
        for (int i = 0; i < slots; ++i) {
            context.mimic_eacc()[i] = V(0);
            context.mimic_estar()[i] = V(0);
        }
    }

    // RHS-only mirror of backward_aba_clustered<WithBias=true>: same traversal,
    // same cluster bookkeeping, but every term that would have come from a
    // physical bias/velocity product instead comes from the residual
    // r = dtau - g (context.residual_component()). Requires a completed
    // backward_aba_clustered<true>() on this context (U, D-factor/Dinv, Ub,
    // Ustar, Dstar cached) and context.tangent_force zero-initialized at
    // every body.
    template <class Context> ARTICULUS_HD void backward_mass_solve_clustered(Context& context)
    {
        using V = typename Context::value_type;
        const auto& model = context.mimic_view();
        V* z = context.mimic_tmp();

        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int a0 = model.alive_offset[body];
            const int k = model.alive_offset[body + 1] - a0;
            const int* vars = model.alive_vars + a0;
            const SpatialForce<V>* ub = context.mimic_ub() + a0;
            const SpatialForce<V>* ustar = context.mimic_ustar() + a0;
            const V* dstar = context.mimic_dstar() + context.mimic_sq_offset()[body];
            V* eacc = context.mimic_eacc() + a0;
            V* estar = context.mimic_estar() + a0;
            const int cluster = model.body_cluster[body];
            const int dimension = cluster >= 0 ? 0 : context.joint_dimension(body);

            SpatialForce<V> p = context.tangent_force(body);

            if (cluster >= 0) {
                int own = 0;
                while (vars[own] != cluster) {
                    ++own;
                }
                const auto column
                    = context.joint_subspace(body, 0) * V(model.body_cluster_coeff[body]);
                eacc[own]
                    += (model.cluster_leader[cluster] == body ? context.residual_component(body, 0)
                                                              : V(0))
                    - motion_force_dot(column, p);
            }

            if (dimension > 0) {
                V rhs[6] { };
                for (int column = 0; column < dimension; ++column) {
                    rhs[column] = context.residual_component(body, column)
                        - motion_force_dot(context.joint_subspace(body, column), p);
                    context.set_articulated_u(body, column, rhs[column]);
                }
                V du[6] { };
                if (dimension == 1) {
                    du[0] = context.articulated_D_inverse_scalar(body) * rhs[0];
                } else {
                    V factor[36] { };
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            factor[row * 6 + column]
                                = context.articulated_D_factor(body, row, column);
                        }
                    }
                    detail::cholesky_solve(factor, dimension, rhs, du);
                }
                for (int column = 0; column < dimension; ++column) {
                    add_scaled_force(p, context.articulated_U(body, column), du[column]);
                }
                for (int t = 0; t < k; ++t) {
                    V value = eacc[t];
                    for (int column = 0; column < dimension; ++column) {
                        value -= motion_force_dot(context.joint_subspace(body, column), ub[t])
                            * du[column];
                    }
                    estar[t] = value;
                }
            } else {
                for (int t = 0; t < k; ++t) {
                    estar[t] = eacc[t];
                }
            }

            int eliminated = 0;
            while (eliminated < k && model.cluster_lca[vars[eliminated]] == body) {
                ++eliminated;
            }
            const int open = k - eliminated;
            if (eliminated > 0) {
                for (int a = 0; a < eliminated; ++a) {
                    z[a] = estar[a];
                }
                cholesky_leading_solve(dstar, eliminated, k, z);
                for (int a = 0; a < eliminated; ++a) {
                    add_scaled_force(p, ustar[a], z[a]);
                }
                for (int o = 0; o < open; ++o) {
                    V value = estar[eliminated + o];
                    for (int a = 0; a < eliminated; ++a) {
                        value -= dstar[a * k + eliminated + o] * z[a];
                    }
                    estar[eliminated + o] = value;
                }
            }

            context.tangent_force(body) = p;
            const int parent = context.parent(body);
            if (parent >= 0) {
                context.tangent_force(parent) += context.xup(body).apply_force_to_parent(p);
                const int parent_a0 = model.alive_offset[parent];
                for (int o = 0; o < open; ++o) {
                    const int slot = model.alive_parent_slot[a0 + eliminated + o];
                    context.mimic_eacc()[parent_a0 + slot] += estar[eliminated + o];
                }
            }
        }
    }

    // RHS-only mirror of forward_aba_clustered: same traversal, no root
    // acceleration and no "+ c(body)" bias-acceleration term (this is a
    // fixed-q linear solve, not a physical acceleration recursion).
    template <class Context> ARTICULUS_HD void forward_mass_solve_clustered(Context& context)
    {
        using V = typename Context::value_type;
        const auto& model = context.mimic_view();
        V* tmp = context.mimic_tmp();

        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto parent_tangent_acceleration
                = parent >= 0 ? context.tangent_acceleration(parent) : SpatialMotion<V> { };
            const auto lock = context.xup(body).apply_motion(parent_tangent_acceleration);
            context.tangent_acceleration(body) = lock;

            const int a0 = model.alive_offset[body];
            const int k = model.alive_offset[body + 1] - a0;
            const int* vars = model.alive_vars + a0;
            const V* dstar = context.mimic_dstar() + context.mimic_sq_offset()[body];
            const SpatialForce<V>* ub = context.mimic_ub() + a0;
            const SpatialForce<V>* ustar = context.mimic_ustar() + a0;
            const V* estar = context.mimic_estar() + a0;
            const int cluster = model.body_cluster[body];

            int eliminated = 0;
            while (eliminated < k && model.cluster_lca[vars[eliminated]] == body) {
                ++eliminated;
            }
            if (eliminated > 0) {
                for (int a = 0; a < eliminated; ++a) {
                    V rhs = estar[a] - motion_force_dot(lock, ustar[a]);
                    for (int o = eliminated; o < k; ++o) {
                        rhs -= dstar[a * k + o] * context.mimic_value()[vars[o]];
                    }
                    tmp[a] = rhs;
                }
                cholesky_leading_solve(dstar, eliminated, k, tmp);
                for (int a = 0; a < eliminated; ++a) {
                    context.mimic_value()[vars[a]] = tmp[a];
                }
            }

            auto acceleration = lock;
            const int dimension = cluster >= 0 ? 0 : context.joint_dimension(body);
            if (dimension > 0) {
                V rhs[6] { };
                for (int q = 0; q < dimension; ++q) {
                    rhs[q] = context.articulated_u(body, q)
                        - motion_force_dot(lock, context.articulated_U(body, q));
                    for (int t = 0; t < k; ++t) {
                        rhs[q] -= motion_force_dot(context.joint_subspace(body, q), ub[t])
                            * context.mimic_value()[vars[t]];
                    }
                }
                V solved[6] { };
                if (dimension == 1) {
                    solved[0] = context.articulated_D_inverse_scalar(body) * rhs[0];
                } else {
                    V factor[36] { };
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            factor[row * 6 + column]
                                = context.articulated_D_factor(body, row, column);
                        }
                    }
                    detail::cholesky_solve(factor, dimension, rhs, solved);
                }
                for (int q = 0; q < dimension; ++q) {
                    context.store_ddq(body, q, solved[q]);
                    acceleration += context.joint_subspace(body, q) * solved[q];
                }
            }
            if (cluster >= 0) {
                const V y = context.mimic_value()[cluster];
                acceleration
                    += context.joint_subspace(body, 0) * (V(model.body_cluster_coeff[body]) * y);
                if (model.cluster_leader[cluster] == body) {
                    context.store_ddq(body, 0, y);
                }
            }
            context.tangent_acceleration(body) = acceleration;
        }
    }

    template <class Context>
    ARTICULUS_HD void solve_mass_clustered_from_aba_factors(Context& context)
    {
        initialize_mimic_clusters_rhs(context);
        backward_mass_solve_clustered(context);
        forward_mass_solve_clustered(context);
    }

    // Pure linear tangent pass for a mimic model: assumes aba_clustered() AND
    // aba_jvp_prepare_forces() have already run. Does not mutate primal state.
    template <class Context>
    ARTICULUS_HD void aba_jvp_tangent_clustered_from_forces(Context& context)
    {
        using T = typename Context::value_type;

        forward_velocities_jvp(context);
        forward_accelerations_jvp(context);
        initialize_rnea_forces_jvp(context);
        propagate_rnea_forces_jvp(context);
        project_mimic_torques_jvp(context);
        add_joint_dynamics_torque_tangent(context);

        // See aba_jvp.hpp's aba_jvp_tangent(): goes through store_torque_tangent()/
        // residual_component() rather than indexing dtau_output directly, so a
        // batched (SIMD) context's batch-layout buffer is only ever touched
        // through its own accessors.
        for (int body = 0; body < context.body_count(); ++body) {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.store_torque_tangent(body, column,
                    context.tau(body, column) - context.residual_component(body, column));
            }
            context.tangent_force(body) = SpatialForce<T> { };
        }

        solve_mass_clustered_from_aba_factors(context);
    }

    // Full aba_jvp() for a mimic model: assumes aba_clustered() has already run
    // successfully on this context (U, D-factor/Dinv, Ub, Ustar, Dstar cached,
    // a written), exactly as run_aba_mimic() leaves it.
    template <class Context> ARTICULUS_HD void aba_jvp_tangent_clustered(Context& context)
    {
        aba_jvp_prepare_forces(context);
        aba_jvp_tangent_clustered_from_forces(context);
    }

} // namespace articulus::detail::algorithm_core
