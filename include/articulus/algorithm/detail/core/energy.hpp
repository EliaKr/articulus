#pragma once

#include <articulus/algorithm/detail/core/centroidal.hpp>

// The generalized gravity and the energies. With a0 = (0, -g) the acceleration RNEA gives the root,
// the potential energy is V = M a0 . c and the gravity torque its gradient,
//
//   g(q) = A_W(q)^T a0,    dg = dA_W(q, dq)^T a0,    gbar . dg = dq . grad_q (a0 . H(q, gbar)),
//
// the world map of core/centroidal.hpp against a pure translation: each body's mass sees a0 through
// its own Jacobian. Bodies welded to the universe count in V and not in g. The kinetic energy is
// T = 1/2 sum_i V_i . I_i V_i + 1/2 sum_k A_k v_k^2, with the armature A, so that dT/dv = M v for
// the M that crba() reports. Its gradient in q at fixed v reverses the velocity recursion
// V_i = X_i V_p + S_i v_i with the cotangent I_i V_i: the subtree momentum P_i gives
// dT/dv_k = S_k . P_b(k) and, through the joint's transform, dT/dq_k = -S_k . (u x* P) with
// u = X_i V_p. In body velocities T does not depend on a floating base's pose, so this is not
// C(q, v)^T v there.
namespace articulus::detail::algorithm_core
{

    // y += g(q). Scratch: acceleration() and force().
    template <class Context>
    ARTICULUS_HD void generalized_gravity(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        typename Context::scalar_type* y)
    {
        add_world_map_transpose(context, root_acceleration, y);
    }

    // y += g(q) and dy += its tangent along dq.
    template <class Context>
    ARTICULUS_HD void generalized_gravity_jvp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const typename Context::scalar_type* dq, typename Context::scalar_type* y,
        typename Context::scalar_type* dy)
    {
        add_world_map_transpose(context, root_acceleration, y);
        add_world_rate_transpose(context, dq, root_acceleration, dy);
    }

    // y += g(q) and q_bar += the gradient of g_bar . g(q), in one pass.
    template <class Context>
    ARTICULUS_HD void generalized_gravity_vjp(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        const typename Context::scalar_type* g_bar, typename Context::scalar_type* y,
        typename Context::scalar_type* q_bar)
    {
        add_world_momentum_cotangent(context, g_bar, root_acceleration, q_bar, y);
    }

    // energy[0] = V(q), and q_bar += g(q) when not null.
    template <class Context>
    ARTICULUS_HD void potential_energy(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        typename Context::scalar_type* energy, typename Context::scalar_type* q_bar)
    {
        const auto center = composite_center(context, nullptr);
        context.store_frame_entry(
            energy, 0, 1, 0, root_acceleration.linear.dot(center.com) * center.mass);
        if (q_bar != nullptr) {
            add_world_map_transpose(context, root_acceleration, q_bar);
        }
    }

    // energy[0] = T(q, v), and q_bar += dT/dq, v_bar += dT/dv when not null. velocity() = V_i,
    // force() = I_i V_i, then the subtree momentum P_i.
    template <class Context>
    ARTICULUS_HD void kinetic_energy(Context& context, const typename Context::scalar_type* v,
        typename Context::scalar_type* energy, typename Context::scalar_type* q_bar,
        typename Context::scalar_type* v_bar)
    {
        using value_type = typename Context::value_type;
        const value_type half { typename Context::scalar_type(0.5) };
        value_type twice_energy { };
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            context.velocity(body)
                = (parent >= 0 ? context.xup(body).apply_motion(context.velocity(parent))
                               : SpatialMotion<value_type> { })
                + input_motion(context, body, v);
            context.force(body) = body >= 1 ? context.inertia(body).mul(context.velocity(body))
                                            : SpatialForce<value_type> { };
            twice_energy += motion_force_dot(context.velocity(body), context.force(body));
        }
        if (context.has_joint_dynamics()) {
            for (int body = 0; body < context.body_count(); ++body) {
                const int dimension = context.joint_dimension(body);
                for (int column = 0; column < dimension; ++column) {
                    const value_type rate = context.input_coordinate(v, body, column);
                    const value_type momentum = context.joint_armature(body, column) * rate;
                    twice_energy += momentum * rate;
                    if (v_bar != nullptr) {
                        context.accumulate_coordinate_cotangent(v_bar, body, column, momentum);
                    }
                }
            }
        }
        context.store_frame_entry(energy, 0, 1, 0, twice_energy * half);
        if (q_bar == nullptr && v_bar == nullptr) {
            return;
        }
        for (int body = context.body_count() - 1; body >= 1; --body) {
            const int parent = context.parent(body);
            const auto& X = context.xup(body);
            const auto& P = context.force(body);
            add_transport_cotangent(
                context, body, X.apply_motion(context.velocity(parent)), P, q_bar);
            add_column_products(context, body, P, v_bar);
            context.force(parent) += X.apply_force_to_parent(P);
        }
    }

} // namespace articulus::detail::algorithm_core
