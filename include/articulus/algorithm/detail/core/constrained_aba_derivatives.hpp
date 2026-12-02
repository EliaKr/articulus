#pragma once

#include <articulus/algorithm/detail/core/constrained_aba_jvp.hpp>

// The dense derivatives of the constraint residual R2 = contact_acceleration + gamma in q and v, at
// fixed a, by one walk from each contact's body to the root. With S the column of a joint k on the
// walk, lambda the body before joint k and every quantity in the contact body's frame b:
//
//   dV_b/dq_k = V_lambda x S                 dV_b/dqd_k = S
//   dA_b/dq_k = A_lambda x S + (V_lambda x S) x (V_b - V_lambda)
//   dA_b/dqd_k = V_lambda x S + S x (V_b - V_k)
//
// (A gravity-free), and the frame's pose tangent along q_k is X_f S. Each column then goes through
// the contact's residual as contact_acceleration_tangent and add_baumgarte_jvp do, in the contact's
// frame: the dense solve works in the frames. The coordinates' turn along q multiplies the residual
// itself, which is zero at the solution, so in the frames it drops out.
namespace articulus::detail::algorithm_core
{

    // The tangent of contact c's residual in its frame, from the tangents dV, dA of its body's
    // velocity and acceleration and, along q, its body's pose tangent t (`turn`).
    template <class Context, class Settings>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> constraint_residual_column(
        Context& context, const Settings& settings, int contact,
        const SpatialMotion<typename Context::value_type>& dV_body,
        const SpatialMotion<typename Context::value_type>& dA_body,
        const SpatialMotion<typename Context::value_type>& t_body, bool turn)
    {
        using value_type = typename Context::value_type;
        const auto& set = *context.contact_set;
        const auto X = contact_placement(context, contact);
        const int body = set.body[contact];
        const auto V = X.apply_motion(context.velocity(body));
        const auto dV = X.apply_motion(dV_body);
        const auto dA = X.apply_motion(dA_body);
        const auto t = X.apply_motion(t_body);
        const ReferenceFrame coordinates = set.coordinates(contact);
        const bool classical
            = set.is_point(contact) || coordinates == ReferenceFrame::LocalWorldAligned;
        SpatialMotion<value_type> d = dA;
        if (classical) {
            d.linear += dV.angular.cross(V.linear) + V.angular.cross(dV.linear);
        }
        // Baumgarte's terms, in the frame.
        const bool position = settings.Kp != 0 && context.constraint_references != nullptr;
        if (settings.Kd != 0 || position) {
            SpatialMotion<value_type> g { };
            if (settings.Kd != 0) {
                g += dV * value_type(settings.Kd);
            }
            if (position && turn) {
                g += constraint_placement_error_tangent(context, contact, t)
                    * value_type(settings.Kp);
            }
            d += constraint_projection(context, contact, g);
        }
        return constraint_projection(context, contact, d);
    }

    // R2q, R2v (column-major, force_dimension x nv) += dR2/dq, dR2/dv in the contacts' frames,
    // and Jf (when given) += the frames' Jacobian, through the context's
    // add_contact_jacobian_entry. The bodies' velocities and gravity-free accelerations, and the
    // world transforms, are done.
    template <class Context, class Settings>
    ARTICULUS_HD void constraint_residual_derivatives(Context& context, const Settings& settings,
        typename Context::scalar_type* R2q, typename Context::scalar_type* R2v,
        typename Context::scalar_type* Jf = nullptr)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        const auto& set = *context.contact_set;
        for (int contact = 0; contact < set.count; ++contact) {
            const int b = set.body[contact];
            const motion Vb = context.velocity(b);
            const auto Xf = contact_placement(context, contact);
            // X: from body j to b, along the walk.
            SpatialTransform<value_type> X = SpatialTransform<value_type>::identity();
            for (int j = b; j >= 0; j = context.parent(j)) {
                const int parent = context.parent(j);
                const auto Xp = SpatialTransform<value_type>::compose(X, context.xup(j));
                const motion V_lambda
                    = parent >= 0 ? Xp.apply_motion(context.velocity(parent)) : motion { };
                const motion A_lambda
                    = parent >= 0 ? Xp.apply_motion(context.acceleration(parent)) : motion { };
                const motion V_k = X.apply_motion(context.velocity(j));
                for (int column = 0; column < context.vjp_dimension(j); ++column) {
                    const motion S = X.apply_motion(context.joint_subspace(j, column));
                    const motion VxS = cross_motion(V_lambda, S);
                    const motion dVq = VxS;
                    const motion dAq = cross_motion(A_lambda, S) + cross_motion(VxS, Vb - V_lambda);
                    const motion dAv = VxS + cross_motion(S, Vb - V_k);
                    add_contact_column(context, R2q, contact, j, column,
                        constraint_residual_column(context, settings, contact, dVq, dAq, S, true));
                    if (R2v != nullptr) {
                        add_contact_column(context, R2v, contact, j, column,
                            constraint_residual_column(
                                context, settings, contact, S, dAv, motion { }, false));
                    }
                    if (Jf != nullptr) {
                        add_contact_column(context, Jf, contact, j, column,
                            constraint_projection(context, contact, Xf.apply_motion(S)));
                    }
                }
                X = Xp;
            }
        }
    }

    // N_out (column-major, force_dimension x nv; zero on entry) += d(J_f u)/dq - (d T_c^T / dq)
    // lambda* in the contacts' frames, via add_contact_column. u is M^-1 J_f^T G_f^+ lambda_f*
    // (same layout as a) and lambda is in the contacts' coordinates. Uses acceleration() as
    // scratch.
    template <class Context>
    ARTICULUS_HD void redundant_multiplier_local_derivatives(Context& context,
        const typename Context::scalar_type* u, const typename Context::scalar_type* lambda,
        typename Context::scalar_type* N_out)
    {
        using value_type = typename Context::value_type;
        using motion = SpatialMotion<value_type>;
        using force = SpatialForce<value_type>;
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
        }
        for (int contact = 0; contact < set.count; ++contact) {
            const int b = set.body[contact];
            const auto Xf = contact_placement(context, contact);
            const ReferenceFrame coordinates = set.coordinates(contact);
            const bool is_point = set.is_point(contact);
            force lambda_f { };
            if (coordinates != ReferenceFrame::Local) {
                lambda_f = constraint_force_from_coordinates(
                    context, contact, contact_values(context, lambda, contact));
                if (is_point) {
                    lambda_f.torque = Vec3<value_type> { };
                }
            }
            SpatialTransform<value_type> X = SpatialTransform<value_type>::identity();
            for (int j = b; j >= 0; j = context.parent(j)) {
                const int parent = context.parent(j);
                const auto Xp = SpatialTransform<value_type>::compose(X, context.xup(j));
                const motion U_lambda
                    = parent >= 0 ? Xp.apply_motion(context.acceleration(parent)) : motion { };
                for (int column = 0; column < context.vjp_dimension(j); ++column) {
                    const motion S = X.apply_motion(context.joint_subspace(j, column));
                    motion col = constraint_projection(
                        context, contact, Xf.apply_motion(cross_motion(U_lambda, S)));
                    if (coordinates != ReferenceFrame::Local) {
                        const motion twist = Xf.apply_motion(S);
                        col += constraint_frame_turn_tangent(
                            coordinates, is_point, twist, lambda_f);
                    }
                    add_contact_column(context, N_out, contact, j, column, col);
                }
                X = Xp;
            }
        }
    }

} // namespace articulus::detail::algorithm_core
