#pragma once

#include <articulus/algorithm/detail/core/constrained_aba_jvp.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics_vjp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

// The cotangents of the constrained dynamics. K^T (w1, w2) = (a_bar, lambda_bar) is solved as
// K (w1, y) = (a_bar, -lambda_bar) with w2 = -y, since K^T is K with its off-diagonal blocks
// negated; then tau_bar = w1 and (q_bar, v_bar) = -(dR1^T w1 + dR2^T w2): RNEA-VJP with tau_bar =
// w1 and the contacts at lambda, and the contact accelerations' VJP plus Baumgarte's with r_bar =
// w2.
namespace articulus::detail::algorithm_core
{

    template <class Context> ARTICULUS_HD void zero_vjp_arrays(Context& context)
    {
        using value_type = typename Context::value_type;
        for (int body = 0; body < context.body_count(); ++body) {
            context.velocity_cotangent(body) = SpatialForce<value_type> { };
            context.acceleration_cotangent(body) = SpatialForce<value_type> { };
            context.force_cotangent(body) = SpatialMotion<value_type> { };
        }
    }

    // The cotangents of gamma (the transpose of add_baumgarte_jvp) for r_bar in the contacts'
    // coordinates: into the bodies' velocity cotangents and, as
    // seed_contact_acceleration_cotangents does, the pose cotangents in contact_tangent().
    template <class Context, class Settings>
    ARTICULUS_HD void add_baumgarte_vjp(
        Context& context, const Settings& settings, const typename Context::scalar_type* r_bar)
    {
        using value_type = typename Context::value_type;
        using force = SpatialForce<value_type>;
        const bool position = settings.Kp != 0 && context.constraint_references != nullptr;
        if (settings.Kd == 0 && !position) {
            return;
        }
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            const auto V = X.apply_motion(context.velocity(body));
            const auto gamma = constraint_baumgarte(context, settings, contact, V);
            const auto given = load_contact_motion(context, r_bar, contact);
            const ReferenceFrame coordinates = set.coordinates(contact);
            // g = T_c^T r_bar, a force in the frame.
            force g = as_force(given);
            force t_bar { };
            if (coordinates == ReferenceFrame::LocalWorldAligned) {
                const auto E = contact_frame_from_world(context, contact).E;
                g = { E * given.angular, E * given.linear };
                t_bar.torque = gamma.angular.cross(g.torque) + gamma.linear.cross(g.force);
            } else if (coordinates == ReferenceFrame::World) {
                g = force_to_child(contact_frame_from_world(context, contact), as_force(given));
                t_bar = cross_force(gamma, g);
            }
            g = as_force(constraint_projection(context, contact, as_motion(g)));
            if (settings.Kd != 0) {
                context.velocity_cotangent(body)
                    += X.apply_force_to_parent(g * value_type(settings.Kd));
            }
            if (position) {
                const force scaled = g * value_type(settings.Kp);
                if (set.is_point(contact)) {
                    const auto e = constraint_placement_error(context, contact).linear;
                    t_bar.torque += scaled.force.cross(e);
                    t_bar.force += scaled.force;
                } else {
                    const auto value
                        = [&](int entry) { return context.constraint_reference(contact, entry); };
                    const auto W = contact_frame_from_world(context, contact);
                    const Mat3<value_type> Rt
                        = Quaternion<value_type> { value(0), value(1), value(2), value(3) }
                              .unit_matrix()
                              .transpose();
                    const SE3<value_type> error { SO3<value_type>(Rt * W.E.transpose()),
                        Rt * (W.r - Vec3<value_type> { value(4), value(5), value(6) }) };
                    const auto pulled = constraint_se3(
                        error, 2, SpatialMotion<value_type> { scaled.torque, scaled.force });
                    t_bar.torque += pulled.angular;
                    t_bar.force += pulled.linear;
                }
            }
            context.contact_tangent(body) += X.apply_force_to_parent(t_bar);
        }
    }

    // q_bar, v_bar += the gradients of r_bar . R2 at fixed a. The VJP arrays are zero.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_residual_vjp(Context& context, const Settings& settings,
        const typename Context::scalar_type* r_bar, typename Context::scalar_type* r)
    {
        contact_acceleration(context, r);
        seed_contact_acceleration_cotangents(context, r_bar);
        add_baumgarte_vjp(context, settings, r_bar);
        finish_contact_acceleration_vjp(context, constraint_needs_pose(context, settings));
    }

    template <class Context> ARTICULUS_HD void negate_coordinate_cotangents(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            for (int column = 0; column < context.joint_dimension(body); ++column) {
                context.negate_q_bar(body, column);
                context.negate_v_bar(body, column);
            }
        }
    }

    // values = -given (null given is zero), in the contacts' layout.
    template <class Context>
    ARTICULUS_HD void negated_contact_values(Context& context,
        const typename Context::scalar_type* given, typename Context::scalar_type* values)
    {
        for (int entry = 0; entry < context.contact_set->force_dimension; ++entry) {
            context.store_contact_value(values, entry,
                given != nullptr ? -context.contact_value(given, entry)
                                 : typename Context::value_type(0));
        }
    }

    // (q_bar, v_bar) = -(dR1^T w1 + dR2^T w2) of the constrained dynamics with w1 = tau_bar and w2
    // in `w2`, into the context's q_bar_output and v_bar_output (zero); a_bar_output is scratch.
    template <class Context, class Settings>
    ARTICULUS_HD void constrained_aba_pullback(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings,
        const typename Context::scalar_type* a, const typename Context::scalar_type* lambda,
        typename Context::scalar_type* tau, const typename Context::scalar_type* w2,
        typename Context::scalar_type* r, const typename Context::scalar_type* tau_bar)
    {
        zero_vjp_arrays(context);
        context.a_input = a;
        context.contact_forces = lambda;
        context.contact_force_cotangents = nullptr;
        context.tau_output = tau;
        context.tau_bar_input = tau_bar;
        rnea(context, root);
        rnea_vjp_reverse(context);
        context.contact_forces = nullptr;

        zero_vjp_arrays(context);
        set_parameter_gravity_and_passive_hook(context, false, false);
        constraint_residual_vjp(context, settings, w2, r);
        set_parameter_gravity_and_passive_hook(context, true, true);
        negate_coordinate_cotangents(context);
        negate_parameter_cotangents_hook(context);
    }

    // The impulses' q_bar into q_bar_output (zero) and -J_c^T w2 into a_bar_output (zero), for w1
    // and w2. The context's v_input and dv_input are zero; w is dv_jump + (1 + e) v.
    template <class Context>
    ARTICULUS_HD void impulse_dynamics_pullback(Context& context,
        const typename Context::scalar_type* dv_jump, const typename Context::scalar_type* impulse,
        const typename Context::scalar_type* w, const typename Context::scalar_type* w1,
        typename Context::scalar_type* tau, typename Context::scalar_type* a_bar_scratch,
        const typename Context::scalar_type* w2, typename Context::scalar_type* r)
    {
        using value_type = typename Context::value_type;
        zero_vjp_arrays(context);
        context.a_input = dv_jump;
        context.contact_forces = impulse;
        context.contact_force_cotangents = nullptr;
        context.tau_output = tau;
        context.tau_bar_input = w1;
        auto* const a_bar = context.a_bar_output;
        context.a_bar_output = a_bar_scratch;
        set_parameter_gravity_and_passive_hook(context, false, false);
        rnea(context, SpatialMotion<value_type> { });
        rnea_vjp_reverse(context);
        context.contact_forces = nullptr;
        context.a_bar_output = a_bar;

        zero_vjp_arrays(context);
        context.a_input = w;
        contact_acceleration_vjp(context, w2, r);
        set_parameter_gravity_and_passive_hook(context, true, true);
        negate_coordinate_cotangents(context);
        negate_parameter_cotangents_hook(context);
        for (int body = 0; body < context.body_count(); ++body) {
            for (int column = 0; column < context.joint_dimension(body); ++column) {
                context.negate_a_bar(body, column);
            }
        }
    }

    // Squared norm of Q^-1 lambda_bar in the contacts' frames (0 when lambda_bar is null).
    template <class Context>
    ARTICULUS_HD typename Context::value_type cotangent_frame_norm_squared(
        Context& context, const typename Context::scalar_type* lambda_bar)
    {
        using value_type = typename Context::value_type;
        if (lambda_bar == nullptr) {
            return value_type(0);
        }
        const auto& set = *context.contact_set;
        value_type norm_sq { };
        for (int contact = 0; contact < set.count; ++contact) {
            const auto local = constraint_projection(context, contact,
                constraint_motion_from_coordinates(
                    context, contact, load_contact_motion(context, lambda_bar, contact)));
            norm_sq += motion_squared_norm(local);
        }
        return norm_sq;
    }

    // Scalar tolerance scale for a recursive cotangent attempt: min(1, ||Q^-1 lambda_bar||)
    // (clamped below at machine epsilon) when contacts may be rank-deficient and lambda_bar is
    // nonzero; returns 0 when contacts are proven full-rank or lambda_bar is zero (no stall-stop
    // or redundant fallback needed).
    template <class Context>
    ARTICULUS_HD typename Context::scalar_type cotangent_redundant_tolerance_scale(
        Context& context, const typename Context::scalar_type* lambda_bar)
    {
        using value_type = typename Context::value_type;
        using scalar_type = typename Context::scalar_type;
        if (lambda_bar == nullptr || context.contact_set->force_dimension == 0) {
            return scalar_type(0);
        }
        const value_type null_mask = contacts_null_mask_recursive(context);
        if (context.constraint_converged(null_mask, scalar_type(0))) {
            return scalar_type(0);
        }
        const value_type bar_sq = cotangent_frame_norm_squared(context, lambda_bar);
        if (context.constraint_converged(bar_sq, scalar_type(0))) {
            return scalar_type(0);
        }
        const scalar_type eps = math::constants<scalar_type>::epsilon;
        if constexpr (std::is_same_v<value_type, scalar_type>) {
            const scalar_type norm = math::sqrt(bar_sq);
            return norm < scalar_type(1) ? (norm > eps ? norm : eps) : scalar_type(1);
        } else {
            scalar_type min_scale = scalar_type(1);
            bool any_nonzero = false;
            for (int lane = 0; lane < value_type::width; ++lane) {
                if (null_mask.lane(lane) == scalar_type(0)) {
                    continue;
                }
                const scalar_type b = bar_sq.lane(lane);
                if (b > scalar_type(0)) {
                    any_nonzero = true;
                    const scalar_type norm = math::sqrt(b);
                    if (norm < min_scale) {
                        min_scale = norm;
                    }
                }
            }
            if (!any_nonzero) {
                return scalar_type(0);
            }
            return min_scale > eps ? min_scale : eps;
        }
    }

    // q_bar, v_bar, tau_bar of the constrained dynamics for (a_bar, lambda_bar), after
    // constrained_aba on this context gave a and lambda. q_bar and v_bar are the context's
    // q_bar_output, v_bar_output, zero; a_bar_output is scratch. lambda_bar may be null. tau
    // (nv) and y, r (the contacts' size) are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> constrained_aba_cotangent(
        Context& context, const SpatialMotion<typename Context::value_type>& root,
        const Settings& settings, const typename Context::scalar_type* a,
        const typename Context::scalar_type* lambda, const typename Context::scalar_type* a_bar,
        const typename Context::scalar_type* lambda_bar, typename Context::scalar_type* tau,
        typename Context::scalar_type* y, typename Context::scalar_type* r,
        typename Context::scalar_type* tau_bar)
    {
        negated_contact_values(context, lambda_bar, y);
        const auto status = constrained_solve(context, settings, a_bar, y, tau_bar, y);
        negate_contact_values(context, y);
        constrained_aba_pullback(context, root, settings, a, lambda, tau, y, r, tau_bar);
        return status;
    }

    // q_bar += (d(J_f u)/dq - (d T_c^T / dq) lambda*)^T eta for redundant contacts, where
    // u = M^-1 J_f^T G_f^+ lambda_f* (same coordinate layout as a), lambda is in the contacts'
    // coordinates, and eta = (I - P_f) T_c^-1 lambda_bar is in the contacts' frames. Exact
    // transpose of redundant_multiplier_local_tangent. Uses acceleration(),
    // acceleration_cotangent(), and contact_tangent() as scratch.
    template <class Context>
    ARTICULUS_HD void add_redundant_multiplier_vjp(Context& context,
        const typename Context::scalar_type* u, const typename Context::scalar_type* lambda,
        const typename Context::scalar_type* eta)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        using force = SpatialForce<value_type>;
        if (context.q_bar_output == nullptr && !wants_placement_cotangents_hook(context)) {
            return;
        }
        const auto& set = *context.contact_set;
        if (set.has_world_coordinates()) {
            contact_world_transforms(context);
        }
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const motion base = parent >= 0
                ? context.xup(body).apply_motion(context.acceleration(parent))
                : motion { };
            context.acceleration(body) = base + input_motion(context, body, u);
            context.acceleration_cotangent(body) = force { };
            context.contact_tangent(body) = force { };
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const auto X = contact_placement(context, contact);
            const int body = set.body[contact];
            const motion eta_c = load_contact_motion(context, eta, contact);
            context.acceleration_cotangent(body) += X.apply_force_to_parent(as_force(eta_c));
            const ReferenceFrame coordinates = set.coordinates(contact);
            if (coordinates != ReferenceFrame::Local) {
                force lambda_f = constraint_force_from_coordinates(
                    context, contact, contact_values(context, lambda, contact));
                if (set.is_point(contact)) {
                    lambda_f.torque = Vec3<value_type> { };
                }
                force g = force_negated(cross_force(eta_c, lambda_f));
                if (coordinates == ReferenceFrame::LocalWorldAligned || set.is_point(contact)) {
                    g.force = Vec3<value_type> { };
                }
                context.contact_tangent(body) += X.apply_force_to_parent(g);
            }
        }
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int parent = context.parent(body);
            if (parent >= 0) {
                const force& a_bar = context.acceleration_cotangent(body);
                context.acceleration_cotangent(parent)
                    += context.xup(body).apply_force_to_parent(a_bar);
                const motion transported
                    = context.xup(body).apply_motion(context.acceleration(parent));
                add_transport_cotangent(context, body, transported, a_bar, context.q_bar_output);
            }
        }
        if (set.has_world_coordinates()) {
            reduce_contact_pose_cotangents(context);
        }
    }

    // q_bar of impulse_dynamics for (v_plus_bar, impulse_bar) into q_bar_output (zero), and
    // -J_c^T w2 into a_bar_output (zero), after it gave dv_jump and impulse on this context:
    // v_bar = v_plus_bar + (1 + e) a_bar_output. The context's v_input and dv_input are zero; w is
    // dv_jump + (1 + e) v; v_bar_output, a_bar_scratch, w1, tau (nv) and y, r (the contacts' size)
    // are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> impulse_dynamics_cotangent(
        Context& context, const Settings& settings, const typename Context::scalar_type* dv_jump,
        const typename Context::scalar_type* impulse, const typename Context::scalar_type* w,
        const typename Context::scalar_type* v_plus_bar,
        const typename Context::scalar_type* impulse_bar, typename Context::scalar_type* w1,
        typename Context::scalar_type* tau, typename Context::scalar_type* a_bar_scratch,
        typename Context::scalar_type* y, typename Context::scalar_type* r)
    {
        negated_contact_values(context, impulse_bar, y);
        const auto status = constrained_solve(context, settings, v_plus_bar, y, w1, y);
        negate_contact_values(context, y);
        impulse_dynamics_pullback(context, dv_jump, impulse, w, w1, tau, a_bar_scratch, y, r);
        return status;
    }

} // namespace articulus::detail::algorithm_core
