#pragma once

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

namespace articulus::detail::algorithm_core
{

    // Reverse-mode (VJP) companion to aba(): given a cotangent a_bar on
    // aba()'s own output a, computes tau_bar, q_bar, v_bar such that for
    // every tangent direction (dq, dv, dtau), a_bar . d(a) = tau_bar .
    // dtau + q_bar . dq + v_bar . dv -- the adjoint of aba_jvp()'s own
    // d(a) = M(q)^-1 (dtau - g).
    //
    // From RNEA(q, v, ABA(q, v, tau)) = tau holding identically for every
    // (q, v, tau), differentiate in each argument and dualize (M(q) =
    // dRNEA/da is symmetric):
    //   d(ABA)/d(tau) = M^-1                => tau_bar = M(q)^-1 . a_bar =: z
    //   M . d(ABA)/d(q) = -dtau_dq          => q_bar = -dtau_dq^T . z
    //   M . d(ABA)/d(v) = -dtau_dv          => v_bar = -dtau_dv^T . z
    // "dtau_dq^T . z" and "dtau_dv^T . z" are exactly rnea_vjp()'s own q_bar,
    // v_bar outputs when its tau_bar input is z -- so z is computed first
    // (the SAME matrix-free M(q)^-1 . r solve aba_jvp() already uses,
    // solve_mass_from_aba_factors(), just with the residual r replaced by
    // a_bar: both are "solve M(q) . x = rhs" against the SAME cached
    // factorization, nothing about the solve itself differs between JVP and
    // VJP), then rnea_vjp_reverse() runs seeded with that z, and its q_bar/
    // v_bar outputs are negated. rnea_vjp_reverse()'s own a_bar output is a
    // byproduct with no meaning here (ABA has no acceleration input of its
    // own -- that differentiation already happened via the mass solve) and
    // is discarded by the caller pointing a_bar_output at scratch.
    //
    // Requires aba()'s own passes (forward_velocities, initialize_aba,
    // backward_aba, forward_aba) to have already run successfully on this
    // context, exactly as a real aba() call leaves it, and
    // context.acceleration_cotangent_data/velocity_cotangent_data/
    // force_cotangent_data zero-initialized at every body (as rnea_vjp_reverse
    // requires).
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void aba_vjp_reverse(Context& context, const Exec& exec = { })
    {
        using T = typename Context::value_type;

        // aba()'s own primal pass never computes context.force(body) (the
        // Newton-Euler force rnea_vjp_reverse()'s backward pass needs):
        // recompute it here at the ABA-consistent (q, v, a = a) point,
        // same as aba_jvp_tangent() does for its own rnea_jvp tangent pass.
        // Must run BEFORE the mass solve below: context.tau_output aliases
        // the same buffer context.ddq_output writes z into (see aba_vjp.hpp
        // for how the public wrapper arranges this), and its contents (the
        // primal tau recompute) are discarded, a byproduct of needing
        // force(body) -- if this ran after the solve, it would clobber z.
        initialize_rnea_forces(context, exec);
        propagate_rnea_forces(context, exec);

        // z = M(q)^-1 . a_bar, reusing aba()'s cached U/D-factor/Dinv.
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.store_torque_tangent(body, column, context.acceleration_bar(body, column));
            }
            context.tangent_force(body) = SpatialForce<T> { };
        });
        exec.sync();
        solve_mass_from_aba_factors(context, exec);

        // tau_bar_input now aliases the same buffer ddq_output just wrote z
        // into (see aba_vjp.hpp for how the public wrapper arranges this).
        rnea_vjp_reverse(context, exec);

        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.negate_q_bar(body, column);
                context.negate_v_bar(body, column);
            }
        });
        if (exec.is_leader()) {
            negate_contact_cotangents(context);
            negate_parameter_cotangents_hook(context);
        }
        exec.sync();
    }

} // namespace articulus::detail::algorithm_core
