#pragma once

#include <articulus/algorithm/detail/core/contacts_vjp.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/parameter_hooks.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>

namespace articulus::detail::algorithm_core
{

    // Reverse-mode (VJP) companion to rnea(): given a cotangent tau_bar on
    // rnea()'s own output (already run in this context, same q, v, a),
    // computes q_bar, v_bar, a_bar such that for every tangent direction
    // (dq, dv, da), tau_bar . d(tau) = q_bar . dq + v_bar . dv + a_bar . da
    // (the adjoint identity rnea_jvp()'s own dtau satisfies by construction).
    //
    // Derived by reversing rnea()'s own four passes one at a time, each
    // exactly transposed against the real primal code (every cross-product
    // transpose below was verified against finite-difference-free oracles:
    // rnea_derivatives()+crba()'s dense Jacobians contracted with tau_bar,
    // and the adjoint identity above, using rnea_jvp() as the independent
    // forward-mode reference). Notation mirrors detail/core/rnea_jvp.hpp:
    // s_i = S_i . dq_i, jv_i = S_i . v_i, X_i = context.xup(body). A bar
    // denotes a cotangent of the same-named primal quantity; per the
    // motion/force duality (v x w).F = -w.(v x* F), a SpatialMotion primal
    // quantity's cotangent is SpatialForce-typed and vice versa.
    //
    // Every primal pass here is either a "broadcast" (root -> leaves: a
    // child reads its parent's value, e.g. v_i = X_i . v_parent + jv_i) or a
    // "reduction" (leaves -> root: a parent accumulates from its children,
    // e.g. force(parent) += X_i^T . force(body)). A pass's reverse runs in
    // the OPPOSITE order of the pass it reverses, so that every body's own
    // cotangent is fully accumulated (from whichever side feeds it) before
    // it is read or propagated further:
    //
    //   propagate_rnea_forces   (reduction,  leaves -> root)  reverses to
    //     reverse_propagate_rnea_forces (broadcast, root -> leaves)
    //   forward_accelerations   (broadcast, root -> leaves)   reverses to
    //     reverse_forward_accelerations (reduction,  leaves -> root)
    //   forward_velocities      (broadcast, root -> leaves)   reverses to
    //     reverse_forward_velocities    (reduction,  leaves -> root)
    //
    // Per-edge transposes used throughout (X = context.xup(body), s = the
    // joint's own generator S_i, f/m a force/motion-typed primal value):
    //   force(parent) += X^T . force(body)         =>  force_cotangent(body) += X .
    //   force_cotangent(parent) d(X^T.f)/dq . s = X^T.(s x* f)              =>  s_bar =
    //   -(X.f_p_bar) x* f a(child) = X . a(parent) + ...              =>  a_bar(parent) += X^T .
    //   a_bar(child) d(X.m)/dq . s = -s x (X.m)                  =>  s_bar = -(X.m) x* m_bar c_i =
    //   v_i x jv_i (bilinear)                 =>  v_i_bar += jv_i x* c_bar; jv_i_bar += -v_i x*
    //   c_bar f_i = I.a_i + v_i x* (I.v_i) - f_ext_i       =>  a_bar += I.f_bar;
    //                                                    v_bar += -(f_bar x* (I.v_i)) - I.(v_i x
    //                                                    f_bar)
    // (every "x*" above is cross_force(motion, force); every bare "x" is
    // cross_motion(motion, motion)).

    // Reverse of propagate_rnea_forces(): seeds force_cotangent(body) from
    // tau_bar at every ordinary body (the adjoint of tau_i = S_i^T . f_i),
    // then broadcasts each body's force_cotangent down from its (already
    // finalized, since this runs root -> leaves) parent.
    template <class Context>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void reverse_propagate_rnea_force_of_body(
        Context& context, int body)
    {
        const int dimension = context.joint_dimension(body);
        for (int column = 0; column < dimension; ++column) {
            context.force_cotangent(body)
                += context.joint_subspace(body, column) * context.tau_bar(body, column);
        }

        const int parent = context.parent(body);
        if (parent >= 0) {
            const auto pushed = context.xup(body).apply_motion(context.force_cotangent(parent));
            context.force_cotangent(body) += pushed;
            const auto defect = cross_force(pushed, context.force(body));
            const int vjp_dimension = context.vjp_dimension(body);
            for (int column = 0; column < vjp_dimension; ++column) {
                context.accumulate_q_bar(body, column,
                    -motion_force_dot(context.joint_subspace(body, column), defect));
            }
            accumulate_placement_cotangent_hook(context, body, -defect);
        }
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void reverse_propagate_rnea_forces(Context& context, const Exec& exec = { })
    {
        exec.dag_fwd(context, [&](int body) ARTICULUS_HOST_LAMBDA_INLINE { reverse_propagate_rnea_force_of_body(context, body); });
    }

    // A mimic body has no tau_output slot of its own, so its force_cotangent
    // seed is a separate pass mirroring accumulate_mimic_torque's own
    // adjoint (project_mimic_torques's reverse): expand the source's
    // tau_bar onto the mimic body's force_cotangent. Must run before
    // reverse_propagate_rnea_forces(), which otherwise would reach a mimic
    // body with no seed of its own.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void expand_mimic_torques(Context& context, const Exec& exec = { })
    {
        if constexpr (context_supports_mimic<Context>::value) {
            if (exec.is_leader()) {
                for (int index = 0; index < context.mimic_count(); ++index) {
                    context.expand_mimic_force_cotangent(index);
                }
            }
            exec.sync();
        }
    }

    // Reverse of initialize_rnea_forces(): f_i = I_i.a_i + v_i x* (I_i.v_i) - f_ext_i.
    template <class Context>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void reverse_initialize_rnea_force_of_body(
        Context& context, int body, bool has_inertia_cotangent)
    {
        const auto& force_bar = context.force_cotangent(body);
        contact_cotangent_hook(context, body, force_bar);
        const auto& inertia = context.inertia(body);
        context.acceleration_cotangent(body) += inertia.mul(force_bar);

        const auto& velocity = context.velocity(body);
        if (has_inertia_cotangent) {
            accumulate_inertia_cotangent_hook(
                context, body, velocity, context.acceleration(body), force_bar);
        }
        const auto momentum = inertia.momentum(velocity);
        auto contribution = cross_force(force_bar, momentum);
        contribution.torque = -contribution.torque;
        contribution.force = -contribution.force;
        const auto second = inertia.mul(cross_motion(velocity, force_bar));
        contribution.torque -= second.torque;
        contribution.force -= second.force;
        context.velocity_cotangent(body) += contribution;
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void reverse_initialize_rnea_forces(Context& context, const Exec& exec = { })
    {
        const bool has_inertia_cotangent = has_inertia_cotangents_hook(context);
        exec.par_for(context.body_count(),
            [&](int body) ARTICULUS_HOST_LAMBDA_INLINE { reverse_initialize_rnea_force_of_body(context, body, has_inertia_cotangent); });
        exec.sync();
    }

    // Reverse of forward_accelerations() (a_i = X_i.a_parent + ja_i + c_i,
    // c_i = v_i x jv_i): a reduction (leaves -> root), including the
    // "c_i" sub-step's contribution to velocity_cotangent since it needs the
    // same already-accumulated acceleration_cotangent(body) this pass
    // produces.
    template <class Context>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void reverse_forward_acceleration_of_body(
        Context& context, int body)
    {
        const auto acceleration_bar = context.acceleration_cotangent(body);
        const int vjp_dimension = context.vjp_dimension(body);
        for (int column = 0; column < vjp_dimension; ++column) {
            context.accumulate_a_bar(body, column,
                motion_force_dot(context.joint_subspace(body, column), acceleration_bar));
        }

        const int parent = context.parent(body);
        if (parent >= 0) {
            context.acceleration_cotangent(parent)
                += context.xup(body).apply_force_to_parent(acceleration_bar);
            const auto transported = context.xup(body).apply_motion(context.acceleration(parent));
            const auto defect = cross_force(transported, acceleration_bar);
            for (int column = 0; column < vjp_dimension; ++column) {
                context.accumulate_q_bar(
                    body, column, -motion_force_dot(context.joint_subspace(body, column), defect));
            }
            accumulate_placement_cotangent_hook(context, body, -defect);
        } else {
            accumulate_gravity_cotangent_hook(context, body, acceleration_bar);
            if (wants_placement_cotangents_hook(context)) {
                const auto jv = context.joint_velocity(body);
                const auto transported = context.acceleration(body)
                    - context.joint_acceleration(body) - cross_motion(context.velocity(body), jv);
                const auto defect = cross_force(transported, acceleration_bar);
                accumulate_placement_cotangent_hook(context, body, -defect);
            }
        }

        const auto joint_velocity = context.joint_velocity(body);
        context.velocity_cotangent(body) += cross_force(joint_velocity, acceleration_bar);
        const auto velocity_defect = cross_force(context.velocity(body), acceleration_bar);
        for (int column = 0; column < vjp_dimension; ++column) {
            context.accumulate_v_bar(body, column,
                -motion_force_dot(context.joint_subspace(body, column), velocity_defect));
        }
    }

    template <class Context> ARTICULUS_HD void reverse_forward_accelerations(Context& context)
    {
        for (int body = context.body_count() - 1; body >= 0; --body) {
            reverse_forward_acceleration_of_body(context, body);
        }
    }

    // Reverse of forward_velocities() (v_i = X_i.v_parent + jv_i): a
    // reduction (leaves -> root), same shape as reverse_forward_accelerations.
    template <class Context>
    ARTICULUS_HD ARTICULUS_HOST_FORCEINLINE void reverse_forward_velocity_of_body(
        Context& context, int body)
    {
        const auto velocity_bar = context.velocity_cotangent(body);
        const int vjp_dimension = context.vjp_dimension(body);
        for (int column = 0; column < vjp_dimension; ++column) {
            context.accumulate_v_bar(
                body, column, motion_force_dot(context.joint_subspace(body, column), velocity_bar));
        }

        const int parent = context.parent(body);
        if (parent >= 0) {
            context.velocity_cotangent(parent)
                += context.xup(body).apply_force_to_parent(velocity_bar);
            const auto transported = context.xup(body).apply_motion(context.velocity(parent));
            const auto defect = cross_force(transported, velocity_bar);
            for (int column = 0; column < vjp_dimension; ++column) {
                context.accumulate_q_bar(
                    body, column, -motion_force_dot(context.joint_subspace(body, column), defect));
            }
            accumulate_placement_cotangent_hook(context, body, -defect);
        }
    }

    template <class Context> ARTICULUS_HD void reverse_forward_velocities(Context& context)
    {
        for (int body = context.body_count() - 1; body >= 0; --body) {
            reverse_forward_velocity_of_body(context, body);
        }
    }

    // Assumes rnea()'s own passes already ran in this context (same q, v, a)
    // and that tau_bar_input is set, q_bar_output/v_bar_output/a_bar_output
    // are zero-initialized (every stage below accumulates onto them with
    // +=), and velocity_cotangent/acceleration_cotangent/force_cotangent are
    // zero-initialized at every body.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_vjp_reverse(Context& context, const Exec& exec = { })
    {
        expand_mimic_torques(context, exec);
        reverse_propagate_rnea_forces(context, exec);
        reverse_initialize_rnea_forces(context, exec);
        if constexpr (Exec::is_serial) {
            reverse_forward_accelerations(context);
            reverse_forward_velocities(context);
        } else {
            // Fused leaves -> root reduction for both acceleration_cotangent and
            // velocity_cotangent: at depth L, children at depth L+1 have already
            // scattered both cotangents into body, so body finalizes its own
            // acceleration_cotangent -> velocity_cotangent update and scatters
            // both up to parent in one colored backward sweep (halving barriers).
            exec.dag_bwd_colored(
                context,
                [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                    const auto acceleration_bar = context.acceleration_cotangent(body);
                    const int vjp_dimension = context.vjp_dimension(body);
                    for (int column = 0; column < vjp_dimension; ++column) {
                        context.accumulate_a_bar(body, column,
                            motion_force_dot(
                                context.joint_subspace(body, column), acceleration_bar));
                    }
                    const int parent = context.parent(body);
                    if (parent >= 0) {
                        const auto transported
                            = context.xup(body).apply_motion(context.acceleration(parent));
                        const auto defect = cross_force(transported, acceleration_bar);
                        for (int column = 0; column < vjp_dimension; ++column) {
                            context.accumulate_q_bar(body, column,
                                -motion_force_dot(context.joint_subspace(body, column), defect));
                        }
                        accumulate_placement_cotangent_hook(context, body, -defect);
                    } else {
                        accumulate_gravity_cotangent_hook(context, body, acceleration_bar);
                        if (wants_placement_cotangents_hook(context)) {
                            const auto jv = context.joint_velocity(body);
                            const auto transported = context.acceleration(body)
                                - context.joint_acceleration(body)
                                - cross_motion(context.velocity(body), jv);
                            const auto defect = cross_force(transported, acceleration_bar);
                            accumulate_placement_cotangent_hook(context, body, -defect);
                        }
                    }

                    const auto joint_velocity = context.joint_velocity(body);
                    context.velocity_cotangent(body)
                        += cross_force(joint_velocity, acceleration_bar);
                    const auto velocity_defect
                        = cross_force(context.velocity(body), acceleration_bar);
                    for (int column = 0; column < vjp_dimension; ++column) {
                        context.accumulate_v_bar(body, column,
                            -motion_force_dot(
                                context.joint_subspace(body, column), velocity_defect));
                    }

                    const auto velocity_bar = context.velocity_cotangent(body);
                    for (int column = 0; column < vjp_dimension; ++column) {
                        context.accumulate_v_bar(body, column,
                            motion_force_dot(context.joint_subspace(body, column), velocity_bar));
                    }
                    if (parent >= 0) {
                        const auto transported
                            = context.xup(body).apply_motion(context.velocity(parent));
                        const auto defect = cross_force(transported, velocity_bar);
                        for (int column = 0; column < vjp_dimension; ++column) {
                            context.accumulate_q_bar(body, column,
                                -motion_force_dot(context.joint_subspace(body, column), defect));
                        }
                        accumulate_placement_cotangent_hook(context, body, -defect);
                    }
                },
                [&](int body) ARTICULUS_HOST_LAMBDA_INLINE {
                    const int parent = context.parent(body);
                    if (parent >= 0) {
                        context.acceleration_cotangent(parent) += context.xup(body)
                            .apply_force_to_parent(context.acceleration_cotangent(body));
                        context.velocity_cotangent(parent) += context.xup(body)
                            .apply_force_to_parent(context.velocity_cotangent(body));
                    }
                });
        }
        add_joint_dynamics_cotangents(context, exec);
        if (exec.is_leader()) {
            contact_cotangents_hook(context);
        }
        exec.sync();
    }

    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD void rnea_vjp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const Exec& exec = { })
    {
        rnea(context, root_acceleration, exec);
        rnea_vjp_reverse(context, exec);
    }

} // namespace articulus::detail::algorithm_core
