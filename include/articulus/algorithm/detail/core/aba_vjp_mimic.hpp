#pragma once

#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/aba_vjp.hpp>

// Constraint-embedding companion to aba_vjp.hpp's matrix-free M(q)^-1 solve,
// for a model with mimic joints. The identity is unchanged (see
// aba_vjp.hpp): z = M_y(q)^-1 . a_bar in the model's INDEPENDENT (public)
// coordinates y, then tau_bar = z, q_bar = -rnea_vjp's own q_bar seeded with
// z, v_bar = likewise negated. What changes is only the linear solve: M_y is
// factored by the constraint-embedding recursion of aba_mimic.hpp, so z is
// recovered via solve_mass_clustered_from_aba_factors() (the SAME RHS-only
// pass through the SAME elimination tree aba_jvp_tangent_clustered() already
// uses) instead of solve_mass_from_aba_factors(). rnea_vjp_reverse() itself
// needs no mimic-specific variant: its mimic handling (expand_mimic_torques,
// vjp_dimension, accumulate_coordinate_cotangent) already works per-body,
// independent of whether the mass solve that produced its tau_bar seed was
// clustered or not.
namespace articulus::detail::algorithm_core
{

    // Requires aba_clustered() to have already run successfully on this
    // context (U, D-factor/Dinv, Ub, Ustar, Dstar cached, qddot written),
    // exactly as run_aba_mimic() leaves it, and context.acceleration_cotangent_data/
    // velocity_cotangent_data/force_cotangent_data zero-initialized at every body.
    template <class Context> ARTICULUS_HD void aba_vjp_reverse_clustered(Context& context)
    {
        using T = typename Context::value_type;

        // Must run before the mass solve below (see aba_vjp.hpp's
        // aba_vjp_reverse() for why: context.tau_output aliases the same
        // buffer context.ddq_output writes z into).
        initialize_rnea_forces(context);
        propagate_rnea_forces(context);

        for (int body = 0; body < context.body_count(); ++body) {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.store_torque_tangent(body, column, context.acceleration_bar(body, column));
            }
            context.tangent_force(body) = SpatialForce<T> { };
        }
        solve_mass_clustered_from_aba_factors(context);

        rnea_vjp_reverse(context);

        for (int body = 0; body < context.body_count(); ++body) {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const int vi = context.velocity_index(body);
                context.q_bar_output[vi + column] = -context.q_bar_output[vi + column];
                context.v_bar_output[vi + column] = -context.v_bar_output[vi + column];
            }
        }
    }

} // namespace articulus::detail::algorithm_core
