#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/core/parameter_hooks.hpp>
#include <articulus/config.hpp>

// Pieces shared by the matrix-free Coriolis and centroidal products. Those recursions keep more
// per-body 6-vectors than any one workspace was built for, so they borrow the ABA arrays
// (articulated_bias) as well, and read their directions as pointers rather than through
// v_input/a_input, since one call may need several velocity fields at once.
namespace articulus::detail::algorithm_core
{

    template <class T> ARTICULUS_HD SpatialForce<T> as_force(const SpatialMotion<T>& motion)
    {
        return { motion.angular, motion.linear };
    }

    template <class T> ARTICULUS_HD SpatialMotion<T> as_motion(const SpatialForce<T>& force)
    {
        return { force.torque, force.force };
    }

    template <class T>
    ARTICULUS_HD SpatialForce<T> force_difference(
        const SpatialForce<T>& lhs, const SpatialForce<T>& rhs)
    {
        return { lhs.torque - rhs.torque, lhs.force - rhs.force };
    }

    template <class T> ARTICULUS_HD SpatialForce<T> force_negated(const SpatialForce<T>& force)
    {
        return { -force.torque, -force.force };
    }

    // S . input of one body, with a null input reading as zero. Mimic-aware through joint_motion.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> input_motion(
        const Context& context, int body, const typename Context::scalar_type* input)
    {
        return input != nullptr ? context.joint_motion(body, input)
                                : SpatialMotion<typename Context::value_type> { };
    }

    // output_k += S_k . force for the columns of `body`, a mimic joint's going to its source with
    // the multiplier. This is G^T of the tree coordinates; `output` must start at zero.
    template <class Context>
    ARTICULUS_HD void add_column_products(Context& context, int body,
        const SpatialForce<typename Context::value_type>& force,
        typename Context::scalar_type* output)
    {
        if (output == nullptr) {
            return;
        }
        const int dimension = context.vjp_dimension(body);
        for (int column = 0; column < dimension; ++column) {
            context.accumulate_coordinate_cotangent(output, body, column,
                motion_force_dot(context.joint_subspace(body, column), force));
        }
    }

    // The configuration part of a transform's adjoint: for a transported motion u = X m_p and a
    // cotangent g on it, output_k += -S_k . (u x* g).
    template <class Context>
    ARTICULUS_HD void add_transport_cotangent(Context& context, int body,
        const SpatialMotion<typename Context::value_type>& transported,
        const SpatialForce<typename Context::value_type>& cotangent,
        typename Context::scalar_type* output)
    {
        const auto wrench = force_negated(cross_force(transported, cotangent));
        if (output != nullptr) {
            add_column_products(context, body, wrench, output);
        }
        accumulate_placement_cotangent_hook(context, body, wrench);
    }

    // The unit motion along entry `index`, angular first.
    template <class T> ARTICULUS_HD SpatialMotion<T> unit_motion(int index)
    {
        SpatialMotion<T> result { };
        if (index < 3) {
            result.angular[index] = T(1);
        } else {
            result.linear[index - 3] = T(1);
        }
        return result;
    }

    // Whether some coordinate at or above `body` moves it; false for no body (-1).
    template <class Context> ARTICULUS_HD bool body_moves(Context& context, int body)
    {
        return body >= 0
            && context.ancestor_column_begin(body) != context.ancestor_column_end(body);
    }

    // sum_k s_k x_k over the columns of `body`, in the world frame.
    template <class Context>
    ARTICULUS_HD SpatialMotion<typename Context::value_type> world_joint_motion(
        Context& context, int body, const typename Context::scalar_type* input)
    {
        return context.minv_world_transform(body).apply_motion_to_parent(
            input_motion(context, body, input));
    }

    // RNEA's context with a = 0 and nothing to report on it, so nonlinear_effects neither needs a
    // buffer of zeros nor adds a test to the RNEA passes it shares.
    template <class Base> struct ZeroAccelerationContext : Base
    {
        ARTICULUS_HD explicit ZeroAccelerationContext(const Base& base) : Base(base) { }

        ARTICULUS_HD SpatialMotion<typename Base::value_type> joint_acceleration(int) const
        {
            return { };
        }

        ARTICULUS_HD void accumulate_a_bar(int, int, typename Base::value_type) const { }
    };

} // namespace articulus::detail::algorithm_core
