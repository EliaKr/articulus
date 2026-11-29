#pragma once

#include <articulus/algorithm/detail/core/centroidal.hpp>

// The dense derivatives of core/centroidal.hpp.
namespace articulus::detail::algorithm_core
{

    // The dense derivatives of h and dh/dt, each array[column * 6 + component]: d h / d q and
    // d(dh/dt) / d(q, v, a), in one forward and one backward pass. A coordinate k of body b moves
    // only the subtree of b, rigidly along S_k, so with the subtree sums in b's frame of the
    // inertia Ic, its rate dIc, the momentum P and the gravity-free RNEA force F, u = X_b v_p and
    // a' = X_b a_p, the root sums change by X_b^T of
    //
    //   dP/dq_k = S_k x* P + Ic dv,                      dv = -S_k x u
    //   dF/dq_k = S_k x* F + Ic c0 + dIc dv + dv x* P,   c0 = -S_k x a' - dv x u
    //   dF/dv_k = dIc S_k + S_k x* P + Ic ((u + v_b) x S_k),   dF/da_k = Ic S_k
    //
    // the composite form of the world-frame terms in core/rnea_derivatives.hpp, where
    // Cc x = dIc x + x x* P. Shifting to the center moves it by dc = (X_b^T Ic S_k).linear / M in
    // q; dc x dl/dt does not enter, since dc/dt x l = 0 everywhere. Scratch: velocity(),
    // acceleration(), c(), force() = F, articulated_bias() = P, articulated_inertia() = Ic,
    // crba_composite_inertia() = dIc, minv_world_transform().
    template <class Context>
    ARTICULUS_HD void centroidal_dynamics_derivatives(Context& context,
        const typename Context::scalar_type* v, const typename Context::scalar_type* a,
        typename Context::scalar_type* dh_dq, typename Context::scalar_type* dhdot_dq,
        typename Context::scalar_type* dhdot_dv, typename Context::scalar_type* dhdot_da)
    {
        using value_type = typename Context::value_type;
        const auto center = composite_center(context, v);
        context.v_input = v;
        context.a_input = a;
        forward_velocities(context);
        forward_accelerations(context);
        initialize_rnea_forces(context);
        const Vec3<value_type> origin = world_frame_origin(context);
        SpatialForce<value_type> rate { };
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            if (parent < 0) {
                const auto& root = context.xup(body);
                context.minv_world_transform(body) = { root.E, root.r - origin };
            } else {
                context.minv_world_transform(body) = SpatialTransform<value_type>::compose(
                    context.xup(body), context.minv_world_transform(parent));
            }
            rate += context.minv_world_transform(body).apply_force_to_parent(context.force(body));
            const bool massive = body >= 1;
            context.articulated_bias(body) = massive
                ? context.inertia(body).mul(context.velocity(body))
                : SpatialForce<value_type> { };
            context.set_articulated_inertia(
                body, massive ? context.inertia_matrix(body) : SpatialMatrix6<value_type> { });
            context.set_crba_composite_inertia(body,
                massive ? inertia_rate_of_body(context.inertia(body), context.velocity(body))
                        : SpatialInertia<value_type> { });
        }
        const int nv = context.velocity_dimension();
        set_frame_array_size(context, nv);
        for (int k = 0; k < nv; ++k) {
            context.store_frame_motion(dh_dq, k, SpatialMotion<value_type> { });
            context.store_frame_motion(dhdot_dq, k, SpatialMotion<value_type> { });
            context.store_frame_motion(dhdot_dv, k, SpatialMotion<value_type> { });
            context.store_frame_motion(dhdot_da, k, SpatialMotion<value_type> { });
        }
        const value_type inverse_mass = value_type(typename Context::scalar_type(1)) / center.mass;
        const Vec3<value_type> c = shifted_center_of_mass(context, center.mass);
        const Vec3<value_type> momentum = center.rate * center.mass;
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto& world = context.minv_world_transform(body);
            const auto& composite = context.articulated_inertia(body);
            const auto& composite_rate = context.crba_composite_inertia(body);
            const auto& P = context.articulated_bias(body);
            const auto& F = context.force(body);
            const auto& velocity = context.velocity(body);
            const auto u = X.apply_motion(context.velocity(parent));
            const auto transported = X.apply_motion(context.acceleration(parent));
            const value_type weight = context.jacobian_weight(body);
            const int dimension = context.vjp_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto S = context.joint_subspace(body, column);
                const int coordinate = context.jacobian_coordinate(body, column);
                const auto dv = -cross_motion(S, u);
                const auto c0 = -cross_motion(S, transported) - cross_motion(dv, u);
                const auto map = world.apply_force_to_parent(composite.mul(S));
                const auto dc = map.force * inverse_mass;
                const auto dP = world.apply_force_to_parent(cross_force(S, P) + composite.mul(dv));
                const auto dF_dq = world.apply_force_to_parent(cross_force(S, F) + composite.mul(c0)
                    + inertia_rate_mul(composite_rate, dv) + cross_force(dv, P));
                const auto dF_dv = world.apply_force_to_parent(inertia_rate_mul(composite_rate, S)
                    + cross_force(S, P) + composite.mul(cross_motion(u + velocity, S)));
                const auto dh_dq_entry = SpatialMotion<value_type> {
                    dP.torque - dc.cross(momentum) - c.cross(dP.force), dP.force
                } * weight;
                const auto dhdot_dq_entry = SpatialMotion<value_type> {
                    dF_dq.torque - dc.cross(rate.force) - c.cross(dF_dq.force), dF_dq.force
                } * weight;
                const auto dhdot_dv_entry = as_motion(wrench_at_center(dF_dv, c)) * weight;
                const auto dhdot_da_entry = as_motion(wrench_at_center(map, c)) * weight;
                if constexpr (Context::has_mimic) {
                    context.add_frame_motion(dh_dq, coordinate, dh_dq_entry);
                    context.add_frame_motion(dhdot_dq, coordinate, dhdot_dq_entry);
                    context.add_frame_motion(dhdot_dv, coordinate, dhdot_dv_entry);
                    context.add_frame_motion(dhdot_da, coordinate, dhdot_da_entry);
                } else {
                    context.store_frame_motion(dh_dq, coordinate, dh_dq_entry);
                    context.store_frame_motion(dhdot_dq, coordinate, dhdot_dq_entry);
                    context.store_frame_motion(dhdot_dv, coordinate, dhdot_dv_entry);
                    context.store_frame_motion(dhdot_da, coordinate, dhdot_da_entry);
                }
            }
            context.articulated_inertia(parent) += composite.transform_symmetric_to_parent(X);
            add_inertia_rate_to_parent(context.crba_composite_inertia(parent), composite_rate, X);
            context.force(parent) += X.apply_force_to_parent(F);
            context.articulated_bias(parent) += X.apply_force_to_parent(P);
        }
    }

} // namespace articulus::detail::algorithm_core
