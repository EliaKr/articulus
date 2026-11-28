#pragma once

#include <articulus/algorithm/detail/core/constrained_aba.hpp>
#include <articulus/algorithm/detail/core/contact_kinematics_jvp.hpp>
#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>

// The tangents of the constrained dynamics, by the implicit function theorem. With
//
//   R1 = rnea(q, v, a; lambda) - tau = M a + h - J_c^T lambda - tau
//   R2 = contact_acceleration(q, v, a) + gamma(q, v)
//
// and K = [M -J_c^T; J_c 0] their Jacobian in (a, lambda), the tangent of the solution is
// K (da, dlambda) = (dtau - dR1, -dR2), with dR1, dR2 the tangents at fixed (a, lambda): RNEA-JVP
// with the contacts and da = 0, and the contact accelerations' JVP plus Baumgarte's. The solve is
// constrained_solve, on the factors the primal left. The impulses are the same with
// R1 = M dv_jump - J_c^T Lambda (RNEA at v = 0 without gravity) and R2 = J_c (dv_jump + (1 + e) v).
namespace articulus::detail::algorithm_core
{

    // Whether gamma's tangent needs the frames' pose tangents in contact_motion().
    template <class Context, class Settings>
    ARTICULUS_HD bool constraint_needs_pose(const Context& context, const Settings& settings)
    {
        return context.contact_set->has_world_coordinates()
            || (settings.Kp != 0 && context.constraint_references != nullptr);
    }

    // The tangent of the placement error along the frame's tangent twist t.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_placement_error_tangent(
        Context& context, int contact, const SpatialMotion<typename Context::value_type>& t)
    {
        using value_type = typename Context::value_type;
        if (context.contact_set->is_point(contact)) {
            const auto e = constraint_placement_error(context, contact).linear;
            return { Vec3<value_type> { }, t.linear - t.angular.cross(e) };
        }
        const auto value = [&](int entry) { return context.constraint_reference(contact, entry); };
        const auto W = contact_frame_from_world(context, contact);
        const Mat3<value_type> Rt
            = Quaternion<value_type> { value(0), value(1), value(2), value(3) }
                  .unit_matrix()
                  .transpose();
        const SE3<value_type> error { SO3<value_type>(Rt * W.E.transpose()),
            Rt * (W.r - Vec3<value_type> { value(4), value(5), value(6) }) };
        return constraint_se3(error, 1, t);
    }

    // dr += the tangent of gamma in the contacts' coordinates, T_c (P (Kd dV + Kp de) + t x
    // gamma_f), the last term being the turn of the coordinates (its rotation for
    // LocalWorldAligned). The bodies' velocity tangents are done, and with constraint_needs_pose
    // the pose tangents.
    template <class Context, class Settings>
    ARTICULUS_HD void add_baumgarte_jvp(
        Context& context, const Settings& settings, typename Context::scalar_type* dr)
    {
        using value_type = typename Context::value_type;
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
            SpatialMotion<value_type> d { };
            if (settings.Kd != 0) {
                d += X.apply_motion(context.tangent_velocity(body)) * value_type(settings.Kd);
            }
            const ReferenceFrame coordinates = set.coordinates(contact);
            SpatialMotion<value_type> t { };
            if (position || coordinates != ReferenceFrame::Local) {
                t = X.apply_motion(context.contact_motion(body));
            }
            if (position) {
                d += constraint_placement_error_tangent(context, contact, t)
                    * value_type(settings.Kp);
            }
            d = constraint_projection(context, contact, d);
            if (coordinates == ReferenceFrame::LocalWorldAligned) {
                d += SpatialMotion<value_type> { t.angular.cross(gamma.angular),
                    t.angular.cross(gamma.linear) };
            } else if (coordinates == ReferenceFrame::World) {
                d += cross_motion(t, gamma);
            }
            store_contact_motion(context, dr, contact,
                load_contact_motion(context, dr, contact)
                    + constraint_motion_to_coordinates(context, contact, d));
        }
    }

    template <class Context>
    ARTICULUS_HD void negate_contact_values(Context& context, typename Context::scalar_type* values)
    {
        for (int entry = 0; entry < context.contact_set->force_dimension; ++entry) {
            context.store_contact_value(values, entry, -context.contact_value(values, entry));
        }
    }

    // dR2 at fixed a into dr (the contacts' coordinates), after the gravity-free primal passes
    // (and, with world coordinates, contact_world_transforms): the contact accelerations' tangent
    // with da as the context has it, plus gamma's.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_residual_tangent(
        Context& context, const Settings& settings, typename Context::scalar_type* dr)
    {
        contact_acceleration_tangent(context, dr);
        if (settings.Kp != 0 && context.constraint_references != nullptr
            && !context.contact_set->has_world_coordinates()) {
            contact_world_transforms(context);
            contact_pose_tangents(context);
        }
        add_baumgarte_jvp(context, settings, dr);
    }

    // The same with the primal passes; r is scratch.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_residual_jvp(Context& context, const Settings& settings,
        typename Context::scalar_type* r, typename Context::scalar_type* dr)
    {
        using value_type = typename Context::value_type;
        forward_velocities(context);
        forward_accelerations(context, SpatialMotion<value_type> { });
        contact_accelerations(context, r);
        constraint_residual_tangent(context, settings, dr);
    }

    // The right-hand side (rhs, rhs_contacts) of the tangent's solve: (dtau - dR1, -dR2) at a and
    // lambda along the context's dq and dv. tau and r are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD void constrained_aba_tangent_rhs(Context& context,
        const SpatialMotion<typename Context::value_type>& root, const Settings& settings,
        const typename Context::scalar_type* a, const typename Context::scalar_type* lambda,
        const typename Context::scalar_type* dtau, typename Context::scalar_type* tau,
        typename Context::scalar_type* rhs, typename Context::scalar_type* /*r*/,
        typename Context::scalar_type* rhs_contacts)
    {
        using value_type = typename Context::value_type;
        context.a_input = a;
        context.da_input = nullptr;
        context.contact_forces = lambda;
        context.contact_force_tangents = nullptr;
        context.tau_output = tau;
        context.dtau_output = rhs;
        rnea(context, root);
        rnea_jvp_tangent(context);
        context.constraint_subtract_from(rhs, dtau);
        context.contact_forces = nullptr;
        // velocity() and tangent_velocity() are already exact for (q, v, dq, dv), and
        // acceleration() / tangent_acceleration() differ from the gravity-free contact kinematics
        // only by the transported pure-linear gravity twist g_i = E_i g_p and its tangent
        // dg_i = E_i dg_p - s_i.angular x g_i. Store (dg_i, g_i) in c(body) (free after rnea_jvp).
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const Vec3<value_type> g_lin
                = X.E * (parent >= 0 ? context.c(parent).linear : root.linear);
            const Vec3<value_type> dg_lin
                = (parent >= 0 ? X.E * context.c(parent).angular : Vec3<value_type> { })
                - context.joint_motion_tangent(body).angular.cross(g_lin);
            context.c(body) = SpatialMotion<value_type> { dg_lin, g_lin };
            context.acceleration(body).linear -= g_lin;
            context.tangent_acceleration(body).linear -= dg_lin;
        }
        if (context.contact_set->has_world_coordinates()) {
            contact_world_transforms(context);
        }
        contact_acceleration_tangent_from_state(context, rhs_contacts);
        if (settings.Kp != 0 && context.constraint_references != nullptr
            && !context.contact_set->has_world_coordinates()) {
            contact_world_transforms(context);
            contact_pose_tangents(context);
        }
        add_baumgarte_jvp(context, settings, rhs_contacts);
        negate_contact_values(context, rhs_contacts);
    }

    // (da, dlambda) of the constrained dynamics along the context's dq, dv and dtau, after
    // constrained_aba on this context gave a and lambda. tau, rhs (nv) and r, rhs_contacts (the
    // contacts' size) are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> constrained_aba_tangent(
        Context& context, const SpatialMotion<typename Context::value_type>& root,
        const Settings& settings, const typename Context::scalar_type* a,
        const typename Context::scalar_type* lambda, const typename Context::scalar_type* dtau,
        typename Context::scalar_type* tau, typename Context::scalar_type* rhs,
        typename Context::scalar_type* r, typename Context::scalar_type* rhs_contacts,
        typename Context::scalar_type* da, typename Context::scalar_type* dlambda)
    {
        constrained_aba_tangent_rhs(
            context, root, settings, a, lambda, dtau, tau, rhs, r, rhs_contacts);
        return constrained_solve(context, settings, rhs, rhs_contacts, da, dlambda);
    }

    // The right-hand side of the impulses' tangent: (-dR1, -dR2) along the context's dq, with
    // v_input and dv_input zero, w = dv_jump + (1 + e) v and dw = (1 + e) dv.
    template <class Context>
    ARTICULUS_HD void impulse_dynamics_tangent_rhs(Context& context,
        const typename Context::scalar_type* dv_jump, const typename Context::scalar_type* impulse,
        const typename Context::scalar_type* w, const typename Context::scalar_type* dw,
        typename Context::scalar_type* tau, typename Context::scalar_type* rhs,
        typename Context::scalar_type* r, typename Context::scalar_type* rhs_contacts)
    {
        using value_type = typename Context::value_type;
        const SpatialMotion<value_type> still { };
        context.a_input = dv_jump;
        context.da_input = nullptr;
        context.contact_forces = impulse;
        context.contact_force_tangents = nullptr;
        context.tau_output = tau;
        context.dtau_output = rhs;
        rnea(context, still);
        rnea_jvp_tangent(context);
        context.constraint_subtract_from(rhs, nullptr);
        context.contact_forces = nullptr;
        context.a_input = w;
        context.da_input = dw;
        contact_acceleration_jvp(context, r, rhs_contacts);
        negate_contact_values(context, rhs_contacts);
    }

    // (d dv_jump, dimpulse) of impulse_dynamics along the context's dq, after it gave dv_jump and
    // impulse on this context. The context's v_input and dv_input are zero; w is
    // dv_jump + (1 + e) v and dw is (1 + e) dv. tau, rhs, r, rhs_contacts are scratch.
    template <class Context, class Settings>
    ARTICULUS_HD ConstraintStatus<typename Context::value_type> impulse_dynamics_tangent(
        Context& context, const Settings& settings, const typename Context::scalar_type* dv_jump,
        const typename Context::scalar_type* impulse, const typename Context::scalar_type* w,
        const typename Context::scalar_type* dw, typename Context::scalar_type* tau,
        typename Context::scalar_type* rhs, typename Context::scalar_type* r,
        typename Context::scalar_type* rhs_contacts, typename Context::scalar_type* ddv_jump,
        typename Context::scalar_type* dimpulse)
    {
        impulse_dynamics_tangent_rhs(context, dv_jump, impulse, w, dw, tau, rhs, r, rhs_contacts);
        return constrained_solve(context, settings, rhs, rhs_contacts, ddv_jump, dimpulse);
    }

} // namespace articulus::detail::algorithm_core
