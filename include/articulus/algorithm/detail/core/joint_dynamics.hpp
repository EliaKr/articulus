#pragma once

#include <articulus/algorithm/detail/core/parameter_hooks.hpp>
#include <articulus/algorithm/detail/exec.hpp>
#include <articulus/config.hpp>

namespace articulus::detail::algorithm_core
{

    // Armature, damping and friction of the independent joint coordinates, which are off unless a
    // model or a batch sets them:
    //
    //   tau = M(q) a + C(q, v) + g(q) + A a + D v + F v / sqrt(v^2 + s^2)
    //
    // A enters the mass matrix: the factorizations add it to the joint-space inertia, and
    // everything below adds it where M is applied. The damping and friction terms are a torque
    // that depends only on v, so ABA subtracts them from its input (context.aba_torque()), and
    // their only derivative is the diagonal of d tau / d v.

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void add_joint_dynamics_torque(Context& context, const Exec& exec = { })
    {
        if (!context.has_joint_dynamics()) {
            return;
        }
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.add_torque(body, column, context.joint_dynamics_torque(body, column));
            }
        });
    }

    // Also serves the mass-matrix product, where da is the direction and dv is absent.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void add_joint_dynamics_torque_tangent(Context& context, const Exec& exec = { })
    {
        if (exec.is_leader()) {
            add_parameter_joint_dynamics_tangent_hook(context);
        }
        exec.sync();
        if (!context.has_joint_dynamics()) {
            return;
        }
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.add_torque_tangent(
                    body, column, context.joint_dynamics_torque_tangent(body, column));
            }
        });
        exec.sync();
    }

    // The adjoint of add_joint_dynamics_torque_tangent.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void add_joint_dynamics_cotangents(Context& context, const Exec& exec = { })
    {
        if (exec.is_leader()) {
            accumulate_parameter_joint_dynamics_cotangents_hook(context);
        }
        exec.sync();
        if (!context.has_joint_dynamics()) {
            return;
        }
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto tau_bar = context.tau_bar(body, column);
                context.accumulate_a_bar(
                    body, column, context.joint_armature(body, column) * tau_bar);
                context.accumulate_v_bar(
                    body, column, context.joint_passive_slope(body, column) * tau_bar);
            }
        });
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void add_armature_to_mass_matrix(
        Context& context, typename Context::scalar_type* M, const Exec& exec = { })
    {
        if (!context.has_armature()) {
            return;
        }
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.add_mass_matrix_diagonal(
                    M, context.velocity_index(body) + column, context.joint_armature(body, column));
            }
        });
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void add_passive_slope_to_dtau_dv(Context& context, const Exec& exec = { })
    {
        if (!context.has_joint_dynamics()) {
            return;
        }
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.add_dtau_dv_diagonal(context.velocity_index(body) + column,
                    context.joint_passive_slope(body, column));
            }
        });
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void add_armature_to_rnea_mass(Context& context, const Exec& exec = { })
    {
        if (!context.has_armature()) {
            return;
        }
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                context.add_rnea_mass_diagonal(
                    context.velocity_index(body) + column, context.joint_armature(body, column));
            }
        });
    }

} // namespace articulus::detail::algorithm_core
