#pragma once

#include <articulus/algorithm/detail/core/contacts_jvp.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/parameter_hooks.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>

namespace articulus::detail::algorithm_core
{

    // Forward-mode (JVP) companion to rnea(): given a tangent direction
    // (dq, dv, da) at the same (q, v, a) rnea() just ran for in this context,
    // computes dtau, the directional derivative of tau in that direction, in
    // one extra forward+backward tree pass -- without ever assembling the
    // n_v x n_v Jacobians rnea_derivatives()/crba() would need to compute
    // dtau_dq . dq + dtau_dv . dv + M(q) . da instead.
    //
    // Unlike rnea_derivatives() (which works in the WORLD frame to cheaply
    // get every column of the full Jacobian at once), this stays in each
    // body's own LOCAL frame and mirrors rnea()'s own forward/backward
    // structure exactly: every quantity below is the tangent (directional
    // derivative) of the SAME-NAMED primal quantity rnea() left in the
    // context. Notation: s_i = S_i . dq_i (the perturbation's own generator,
    // in body i's local frame -- every joint's motion subspace S_i is
    // configuration-independent and dq's own tangent coordinate is exactly
    // its subspace column, the same right/body-local trivialization
    // rnea_derivatives() relies on), jv_i = S_i . v_i and ja_i = S_i . a_i
    // the joint's own (local) velocity/acceleration contribution, X_i the
    // local parent -> body transform (context.xup(body)), and d(.) a tangent
    // companion. From v_i = X_i . v_parent + jv_i and
    // a_i = X_i . a_parent + ja_i + v_i x jv_i (c_i):
    //
    //   d(v_i) = X_i . d(v_parent) - s_i x (v_i - jv_i) + S_i . d(v_i's own input)
    //   d(a_i) = X_i . d(a_parent) - s_i x (a_i - ja_i - c_i)
    //            + S_i . d(a_i's own input) + d(v_i) x jv_i + v_i x S_i . d(v_i's own input)
    //
    // (the "X_i . d(parent) - s_i x (...)" shape is the linearization of
    // composing X_i(q_i) with an extra right-trivialized joint motion s_i;
    // "X_i . d(parent)" is the part already accounted for by the parent's
    // own tangent, "- s_i x (...)" the part from perturbing this joint's own
    // q_i). Forces mirror f_i = I_i a_i + v_i x* (I_i v_i) - f_ext_i and its
    // backward transfer force(parent) += X_i^T force(body):
    //
    //   d(f_i)        = I_i d(a_i) + d(v_i) x* (I_i v_i) + v_i x* (I_i d(v_i)) - d(f_ext_i)
    //   d(force(parent)) += X_i^T d(force(body)) + X_i^T (s_i x* force(body))
    //
    // (the correction is X_i^T applied to "s_i x* force(body)", computed
    // entirely in body i's OWN frame, not "s_i x* (X_i^T force(body))": s_i
    // and force(body) are both body-i-frame quantities, while X_i^T
    // force(body) already lives in the PARENT's frame, so crossing s_i
    // against it directly mixes frames. Derived from the motion identity
    // above via the motion/force duality (v x w).F = -w.(v x* F):
    // d(X.m).f = -(s x (X.m)).f = (X.m).(s x* f) = m.(X^T(s x* f)) for every
    // m, hence d(X^T.f) = X^T(s x* f).)

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void forward_velocity_jvp_of_body(Context& context, int body)
    {
        const int parent = context.parent(body);
        const auto parent_tangent_velocity = parent >= 0
            ? context.tangent_velocity(parent)
            : SpatialMotion<typename Context::value_type> { };
        const auto generator = transport_motion_tangent(context, body);
        const auto base = context.velocity(body) - context.joint_velocity(body);
        context.tangent_velocity(body) = context.xup(body).apply_motion(parent_tangent_velocity)
            - cross_motion(generator, base) + context.joint_velocity_tangent(body);
    }

    template <class Context> ARTICULUS_HD void forward_velocities_jvp(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            forward_velocity_jvp_of_body(context, body);
        }
    }

    template <class Context>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void forward_acceleration_jvp_of_body(
        Context& context, int body)
    {
        const int parent = context.parent(body);
        const auto parent_tangent_acceleration = parent >= 0 ? context.tangent_acceleration(parent)
                                                             : root_acceleration_tangent(context);
        const auto generator = transport_motion_tangent(context, body);
        const auto base
            = context.acceleration(body) - context.joint_acceleration(body) - context.c(body);
        const auto& joint_velocity = context.joint_velocity(body);
        const auto joint_velocity_tangent = context.joint_velocity_tangent(body);
        const auto& dv = context.tangent_velocity(body);
        context.tangent_acceleration(body)
            = context.xup(body).apply_motion(parent_tangent_acceleration)
            - cross_motion(generator, base) + context.joint_acceleration_tangent(body)
            + cross_motion(dv, joint_velocity)
            + cross_motion(context.velocity(body), joint_velocity_tangent);
    }

    template <class Context> ARTICULUS_HD void forward_accelerations_jvp(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            forward_acceleration_jvp_of_body(context, body);
        }
    }

    template <class Context, class = void>
    struct has_external_force_tangents_query : std::false_type
    {
    };
    template <class Context>
    struct has_external_force_tangents_query<Context,
        std::void_t<decltype(std::declval<const Context&>().has_external_force_tangents())>>
        : std::true_type
    {
    };

    template <class Context> ARTICULUS_HD bool context_has_external_force_tangents(const Context& c)
    {
        if constexpr (has_external_force_tangents_query<Context>::value) {
            return c.has_external_force_tangents();
        }
        return true;
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void initialize_rnea_forces_jvp(Context& context, const Exec& exec = { })
    {
        if (exec.is_leader()) {
            contact_tangents_hook(context);
        }
        exec.sync();
        const bool has_external_tangent = context_has_external_force_tangents(context);
        const bool has_inertia_tangent = has_inertia_tangents_hook(context);
        exec.par_for(context.body_count(), [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
            const auto& velocity = context.velocity(body);
            const auto& dv = context.tangent_velocity(body);
            const auto& inertia = context.inertia(body);
            const auto momentum = inertia.mul(velocity);
            const auto tangent_momentum = inertia.mul(dv);
            context.tangent_force(body) = inertia.mul(context.tangent_acceleration(body))
                + cross_force(dv, momentum) + cross_force(velocity, tangent_momentum);

            if (has_inertia_tangent) {
                add_inertia_tangent_force_hook(context, body, velocity, context.acceleration(body));
            }

            if (has_external_tangent) {
                const auto external_tangent = context.external_force_tangent(body);
                context.tangent_force(body).torque -= external_tangent.torque;
                context.tangent_force(body).force -= external_tangent.force;
            }
        });
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void propagate_rnea_forces_jvp(Context& context, const Exec& exec = { })
    {
        exec.dag_bwd_colored(
            context,
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int dimension = context.joint_dimension(body);
                for (int column = 0; column < dimension; ++column) {
                    const auto value = motion_force_dot(
                        context.joint_subspace(body, column), context.tangent_force(body));
                    context.store_torque_tangent(body, column, value);
                }
            },
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                const int parent = context.parent(body);
                if (parent >= 0) {
                    const auto generator = transport_motion_tangent(context, body);
                    context.tangent_force(parent) += context.xup(body).apply_force_to_parent(
                        context.tangent_force(body) + cross_force(generator, context.force(body)));
                }
            });
    }

    // See rnea.hpp's project_mimic_torques: a separate pass because a mimic
    // body is visited before its source.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void project_mimic_torques_jvp(Context& context, const Exec& exec = { })
    {
        if constexpr (context_supports_mimic<Context>::value) {
            if (exec.is_leader()) {
                for (int index = 0; index < context.mimic_count(); ++index) {
                    context.accumulate_mimic_torque_tangent(index);
                }
            }
            exec.sync();
        }
    }

    // Assumes rnea()'s own passes already ran in `context` (same q, v, a).
    // On serial host/SIMD backends, dispatch through the separate loop
    // functions so AVX2 (16 YMM registers) allocates each sweep independently
    // without blowing up the caller's register budget (e.g. nonlinear_effects_jvp).
    // Parallel CUDA uses two dag_fwd sweeps or a fused sweep without host spills.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_jvp_tangent(Context& context, const Exec& exec = { })
    {
        if constexpr (Exec::is_serial) {
            forward_velocities_jvp(context);
            forward_accelerations_jvp(context);
        } else {
            exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                forward_velocity_jvp_of_body(context, body);
                forward_acceleration_jvp_of_body(context, body);
            });
        }
        initialize_rnea_forces_jvp(context, exec);
        propagate_rnea_forces_jvp(context, exec);
        project_mimic_torques_jvp(context, exec);
        add_joint_dynamics_torque_tangent(context, exec);
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_jvp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const Exec& exec = { })
    {
        rnea(context, root_acceleration, exec);
        rnea_jvp_tangent(context, exec);
    }

} // namespace articulus::detail::algorithm_core
