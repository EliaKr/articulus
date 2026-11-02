#pragma once

#include <articulus/algorithm/detail/core/joint_dynamics.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/mimic.hpp>

namespace articulus::detail::algorithm_core
{

    // M(q) . x without ever assembling M: CRBA's own defining recursion
    // (Featherstone's "unit generalized force" construction), generalized
    // from one basis column at a time to an arbitrary direction x, in one
    // forward+backward tree pass. Needs only q (through context.xup(), i.e.
    // compute_transforms()/compute_dynamics_kinematics() having already run)
    // and x itself -- no velocity, no primal rnea() pass, no bias, gravity,
    // or external-force machinery, since M(q) is purely a function of q.
    // This is exactly rnea_jvp's forward_accelerations_jvp/
    // initialize_rnea_forces_jvp/propagate_rnea_forces_jvp specialized to
    // dq = dv = 0: every "generator x (...)" term vanishes (the generator is
    // S . dq = 0) and every velocity-cross term vanishes (both the primal
    // velocity and its tangent are taken as zero, which forward_velocities_jvp
    // would confirm is self-consistent: with dq = dv = 0, its own tangent
    // velocity is identically zero at every body), leaving:
    //
    //   a_i = X_i . a_parent + S_i . x_i
    //   f_i = I_i . a_i
    //   (Mx)_i = S_i^T . f_i,   force(parent) += X_i^T . f_i

    template <class Context> ARTICULUS_HD void forward_mass_matrix_vector_product(Context& context)
    {
        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto parent_acceleration = parent >= 0
                ? context.tangent_acceleration(parent)
                : SpatialMotion<typename Context::value_type> { };
            context.tangent_acceleration(body) = context.xup(body).apply_motion(parent_acceleration)
                + context.joint_acceleration_tangent(body);
            context.tangent_force(body)
                = context.inertia(body).mul(context.tangent_acceleration(body));
        }
    }

    template <class Context> ARTICULUS_HD void backward_mass_matrix_vector_product(Context& context)
    {
        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int dimension = context.joint_dimension(body);
            for (int column = 0; column < dimension; ++column) {
                const auto value = motion_force_dot(
                    context.joint_subspace(body, column), context.tangent_force(body));
                context.store_torque_tangent(body, column, value);
            }

            const int parent = context.parent(body);
            if (parent >= 0) {
                context.tangent_force(parent)
                    += context.xup(body).apply_force_to_parent(context.tangent_force(body));
            }
        }
    }

    // See rnea.hpp's project_mimic_torques: a separate pass because a mimic
    // body is visited before its source.
    template <class Context>
    ARTICULUS_HD void project_mimic_mass_matrix_vector_product(Context& context)
    {
        if constexpr (context_supports_mimic<Context>::value) {
            for (int index = 0; index < context.mimic_count(); ++index) {
                context.accumulate_mimic_torque_tangent(index);
            }
        }
    }

    // Requires context.xup() already populated (compute_dynamics_kinematics()).
    template <class Context> ARTICULUS_HD void mass_matrix_vector_product(Context& context)
    {
        forward_mass_matrix_vector_product(context);
        backward_mass_matrix_vector_product(context);
        project_mimic_mass_matrix_vector_product(context);
        add_joint_dynamics_torque_tangent(context);
    }

} // namespace articulus::detail::algorithm_core
