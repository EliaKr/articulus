#pragma once

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>

namespace articulus::detail::algorithm_core
{

    // Forward-mode (JVP) companion to aba(): given a tangent direction
    // (dq, dv, dtau), computes d(a) WITHOUT ever assembling an n_v x n_v
    // Jacobian or a dense Minv, by combining two pieces that already exist:
    //
    //   1. rnea_jvp()'s own tangent pass, evaluated at the ABA-consistent
    //      primal state (q, v, a = a) with da = 0. RNEA is affine in its
    //      acceleration argument, so this single call already gives
    //      g = dtau_dq.dq + dtau_dv.dv -- correctly including the dM(q)/dq
    //      . a term, since it differentiates RNEA at the TRUE a, not
    //      at a = 0.
    //   2. A matrix-free solve of M(q) . ddq = (dtau - g), reusing the U,
    //      D-factor/Dinv that a completed backward_aba() already left
    //      behind on this context -- no new factorization, same geometry
    //      inverse_mass_matrix() would use, but without ever writing out the
    //      n_v x n_v inverse.
    //
    // This identity follows from differentiating RNEA(q, v, ABA(q,v,tau)) =
    // tau in direction (dq, dv, dtau):
    //   M(q) d(a) + [dtau_dq.dq + dtau_dv.dv] = dtau
    //   d(a) = M(q)^{-1} (dtau - g)
    //
    // The solve below mirrors backward_aba()/forward_aba()'s own structure,
    // minus every bias/c/velocity term (M(q)^{-1} r is a pure linear solve,
    // not a physical acceleration recursion): a backward elimination of the
    // residual r through the SAME elimination tree backward_aba() already
    // built (producing a reduced, per-joint "u"), then a forward recovery
    // (mirroring forward_aba(), without the "+ c_i" bias-acceleration term).
    //
    // Scratch reuse (all free by the time this runs in a real aba_jvp()
    // call): p_i reuses tangent_force (rnea_jvp's backward pass is done with
    // it), delta-a^sp reuses tangent_acceleration (only read once, by
    // initialize_rnea_forces_jvp), the per-joint eliminated "u" reuses
    // articulated_u/set_articulated_u (the primal u is already spent by
    // forward_aba()), and the residual r is read through context.tau()
    // (reusing tau_input, likewise already spent) -- see aba_jvp.hpp for how
    // the public wrapper points these at the right buffers.

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void backward_mass_solve(Context& context, const Exec& exec = { })
    {
        using T = typename Context::value_type;
        exec.dag_bwd_colored(
            context,
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int dimension = context.joint_dimension(body);
                SpatialForce<T> reduced_p = context.tangent_force(body);

                if (dimension == 1) {
                    const auto subspace = context.joint_subspace(body, 0);
                    const T u = context.residual_component(body, 0)
                        - motion_force_dot(subspace, reduced_p);
                    context.set_articulated_u(body, 0, u);
                    const T y = context.articulated_D_inverse_scalar(body) * u;
                    add_scaled_force(reduced_p, context.articulated_U(body, 0), y);
                } else if (dimension > 1) {
                    if constexpr (detail::context_has_multi_dof<Context>::value) {
                        detail::with_multi_dof_dimension(dimension, [&](auto dim_tag) {
                            constexpr int N = decltype(dim_tag)::value;
                            constexpr int cap = N > 0 ? N : 6;
                            const int dim = N > 0 ? N : dimension;
                            T rhs[cap] { };
                            for (int column = 0; column < dim; ++column) {
                                rhs[column] = context.residual_component(body, column)
                                    - motion_force_dot(
                                        context.joint_subspace(body, column), reduced_p);
                                context.set_articulated_u(body, column, rhs[column]);
                            }
                            detail::cholesky_solve_in_place<N>(
                                dim,
                                [&](int r, int c) {
                                    return context.articulated_D_factor(body, r, c);
                                },
                                rhs);
                            for (int column = 0; column < dim; ++column) {
                                add_scaled_force(
                                    reduced_p, context.articulated_U(body, column), rhs[column]);
                            }
                        });
                    }
                }

                context.tangent_force(body) = reduced_p;
            },
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int parent = context.parent(body);
                if (parent >= 0) {
                    context.tangent_force(parent)
                        += context.xup(body).apply_force_to_parent(context.tangent_force(body));
                }
            });
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void forward_mass_solve(Context& context, const Exec& exec = { })
    {
        using T = typename Context::value_type;
        exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int parent = context.parent(body);
            const auto parent_acceleration
                = parent >= 0 ? context.tangent_acceleration(parent) : SpatialMotion<T> { };
            context.tangent_acceleration(body)
                = context.xup(body).apply_motion(parent_acceleration);

            const int dimension = context.joint_dimension(body);
            if (dimension == 0) {
                return;
            }
            if constexpr (!detail::context_has_multi_dof<Context>::value) {
                const T rhs = context.articulated_u(body, 0)
                    - motion_force_dot(
                        context.tangent_acceleration(body), context.articulated_U(body, 0));
                const T solved = context.articulated_D_inverse_scalar(body) * rhs;
                context.store_ddq(body, 0, solved);
                context.tangent_acceleration(body) += context.joint_subspace(body, 0) * solved;
            } else if (dimension == 1) {
                const T rhs = context.articulated_u(body, 0)
                    - motion_force_dot(
                        context.tangent_acceleration(body), context.articulated_U(body, 0));
                const T solved = context.articulated_D_inverse_scalar(body) * rhs;
                context.store_ddq(body, 0, solved);
                context.tangent_acceleration(body) += context.joint_subspace(body, 0) * solved;
            } else {
                detail::with_multi_dof_dimension(dimension, [&](auto dim_tag) {
                    constexpr int N = decltype(dim_tag)::value;
                    constexpr int cap = N > 0 ? N : 6;
                    const int dim = N > 0 ? N : dimension;
                    T solved[cap] { };
                    for (int column = 0; column < dim; ++column) {
                        solved[column] = context.articulated_u(body, column)
                            - motion_force_dot(context.tangent_acceleration(body),
                                context.articulated_U(body, column));
                    }
                    detail::cholesky_solve_in_place<N>(
                        dim, [&](int r, int c) { return context.articulated_D_factor(body, r, c); },
                        solved);
                    for (int column = 0; column < dim; ++column) {
                        context.store_ddq(body, column, solved[column]);
                        context.tangent_acceleration(body)
                            += context.joint_subspace(body, column) * solved[column];
                    }
                });
            }
        });
    }

    // Requires a completed backward_aba() on this context (U, D-factor/Dinv
    // cached) and context.tau_input pointing at the residual r = dtau - g,
    // and context.tangent_force zero-initialized at every body.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void solve_mass_from_aba_factors(Context& context, const Exec& exec = { })
    {
        backward_mass_solve(context, exec);
        forward_mass_solve(context, exec);
    }

    // Primal Newton-Euler force recompute at the ABA-consistent (q, v, a = a) point:
    // populates context.force(body) once per robot so multiple tangents can reuse it.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void aba_jvp_prepare_forces(Context& context, const Exec& exec = { })
    {
        initialize_rnea_forces(context, exec);
        propagate_rnea_forces(context, exec);
    }

    // Pure linear tangent pass of aba_jvp(): assumes aba() AND aba_jvp_prepare_forces() have
    // already populated xup, velocity, acceleration, c, force, and the ABA factors (U, D, Dinv).
    // Does not mutate any primal state, so multiple tangents may run back-to-back.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void aba_jvp_tangent_from_forces(Context& context, const Exec& exec = { })
    {
        using T = typename Context::value_type;

        // g = dtau_dq.dq + dtau_dv.dv, evaluated at the true (q, v, a):
        // rnea_jvp's own tangent pass, with da = 0 (joint_acceleration_tangent
        // reads da_input, left null/zero by the caller for this step).
        rnea_jvp_tangent(context, exec);

        // residual r = dtau - g, reusing dtau_output (which propagate_rnea_
        // forces_jvp() just filled with g) and the caller's dtau as tau_input
        // for the mass solve below. Goes through store_torque_tangent()/
        // residual_component() rather than indexing dtau_output directly:
        // for a batched (SIMD) context dtau_output is a raw per-coordinate
        // buffer, not a value_type array, so only the context's own
        // batch-layout-aware accessors may touch it.
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.store_torque_tangent(body, column,
                    context.tau(body, column) - context.residual_component(body, column));
            }
            context.tangent_force(body) = SpatialForce<T> { };
        });
        exec.sync();

        solve_mass_from_aba_factors(context, exec);
    }

    // Full aba_jvp(): assumes aba()'s own passes (forward_velocities,
    // initialize_aba, backward_aba, forward_aba) have already run
    // successfully on this context, exactly as a real aba() call leaves it.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void aba_jvp_tangent(Context& context, const Exec& exec = { })
    {
        aba_jvp_prepare_forces(context, exec);
        aba_jvp_tangent_from_forces(context, exec);
    }

} // namespace articulus::detail::algorithm_core
