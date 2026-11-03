#pragma once

#include <articulus/algorithm/detail/core/contacts.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/config.hpp>

namespace articulus::detail::algorithm_core
{

    template <class T> ARTICULUS_HD T force_component(const SpatialForce<T>& force, int row)
    {
        return row < 3 ? force.torque[row] : force.force[row - 3];
    }

    template <class T>
    ARTICULUS_HD void add_scaled_force(
        SpatialForce<T>& target, const SpatialForce<T>& value, T scale)
    {
        target.torque += value.torque * scale;
        target.force += value.force * scale;
    }

    template <class Context> ARTICULUS_HD void initialize_aba(Context& context)
    {
        contact_wrenches_hook(context);
        for (int body = 0; body < context.body_count(); ++body) {
            const auto velocity = context.velocity(body);
            auto bias = cross_force(velocity, context.inertia(body).momentum(velocity));
            const auto external = context.external_force(body);
            bias.torque -= external.torque;
            bias.force -= external.force;
            context.set_articulated_inertia(body, context.inertia_matrix(body));
            context.set_articulated_bias(body, bias);
            context.reset_aba_joint(body);
        }
    }

    template <class Context> ARTICULUS_HD bool backward_aba(Context& context)
    {
        using value_type = typename Context::value_type;

        for (int body = context.body_count() - 1; body >= 0; --body) {
            const int dimension = context.joint_dimension(body);
            auto reduced_inertia = context.articulated_inertia(body);
            value_type joint_inertia[36] { };
            value_type joint_bias[6] { };
            SpatialForce<value_type> reduced_bias;

            if (dimension == 1) {
                const auto subspace = context.joint_subspace(body, 0);
                const auto U = context.articulated_inertia(body).mul(subspace);
                context.set_articulated_U(body, 0, U);
                const value_type joint_inertia_scalar
                    = motion_force_dot(subspace, U) + context.joint_armature(body, 0);
                if (!context.valid_joint_inertia(body, joint_inertia_scalar)) {
                    context.handle_aba_failure(body);
                    return false;
                }
                const value_type inverse = value_type(1) / joint_inertia_scalar;
                context.set_articulated_D_inverse_scalar(body, inverse);
                const value_type bias = context.aba_torque(body, 0)
                    - motion_force_dot(subspace, context.articulated_bias(body));
                context.set_articulated_u(body, 0, bias);
                reduced_inertia.subtract_rank_one(U, inverse);
                reduced_bias
                    = context.articulated_bias(body) + reduced_inertia.mul(context.c(body));
                add_scaled_force(reduced_bias, U, inverse * bias);
            } else if (dimension > 1) {
                for (int column = 0; column < dimension; ++column) {
                    const auto subspace = context.joint_subspace(body, column);
                    const auto U = context.articulated_inertia(body).mul(subspace);
                    context.set_articulated_U(body, column, U);
                    for (int row = 0; row < dimension; ++row) {
                        joint_inertia[row * 6 + column]
                            = motion_force_dot(context.joint_subspace(body, row), U);
                    }
                }
                for (int column = 0; column < dimension; ++column) {
                    joint_inertia[column * 6 + column] += context.joint_armature(body, column);
                }

                value_type factor[36] { };
                if (!context.factor_joint_matrix(body, joint_inertia, dimension, factor)) {
                    context.handle_aba_failure(body);
                    return false;
                }
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        context.set_articulated_D_factor(
                            body, row, column, factor[row * 6 + column]);
                    }
                }

                for (int column = 0; column < dimension; ++column) {
                    const auto subspace = context.joint_subspace(body, column);
                    joint_bias[column] = context.aba_torque(body, column)
                        - motion_force_dot(subspace, context.articulated_bias(body));
                    context.set_articulated_u(body, column, joint_bias[column]);
                }

                value_type solved_U[6][6] { };
                for (int column = 0; column < 6; ++column) {
                    value_type rhs[6] { };
                    value_type solution[6] { };
                    for (int row = 0; row < dimension; ++row) {
                        rhs[row] = force_component(context.articulated_U(body, row), column);
                    }
                    detail::cholesky_solve(factor, dimension, rhs, solution);
                    for (int row = 0; row < dimension; ++row) {
                        solved_U[row][column] = solution[row];
                    }
                }
                for (int row = 0; row < 6; ++row) {
                    for (int column = 0; column < 6; ++column) {
                        value_type correction { };
                        for (int alpha = 0; alpha < dimension; ++alpha) {
                            correction += force_component(context.articulated_U(body, alpha), row)
                                * solved_U[alpha][column];
                        }
                        reduced_inertia(row, column) -= correction;
                    }
                }
                reduced_bias
                    = context.articulated_bias(body) + reduced_inertia.mul(context.c(body));
                value_type solved_bias[6] { };
                detail::cholesky_solve(factor, dimension, joint_bias, solved_bias);
                for (int alpha = 0; alpha < dimension; ++alpha) {
                    add_scaled_force(
                        reduced_bias, context.articulated_U(body, alpha), solved_bias[alpha]);
                }
            } else {
                reduced_bias
                    = context.articulated_bias(body) + reduced_inertia.mul(context.c(body));
            }

            context.set_articulated_inertia(body, reduced_inertia);
            context.set_articulated_bias(body, reduced_bias);

            const int parent = context.parent(body);
            if (parent >= 0) {
                context.articulated_inertia(parent)
                    += reduced_inertia.transform_symmetric_to_parent(context.xup(body));
                context.articulated_bias(parent)
                    += context.xup(body).apply_force_to_parent(reduced_bias);
            }
        }
        return true;
    }

    template <class Context>
    ARTICULUS_HD void forward_aba(
        Context& context, const SpatialMotion<typename Context::value_type>& root_acceleration)
    {
        using value_type = typename Context::value_type;

        for (int body = 0; body < context.body_count(); ++body) {
            const int parent = context.parent(body);
            const auto parent_acceleration
                = parent >= 0 ? context.acceleration(parent) : root_acceleration;
            context.acceleration(body)
                = context.xup(body).apply_motion(parent_acceleration) + context.c(body);

            const int dimension = context.joint_dimension(body);
            if (dimension == 0) {
                continue;
            }
            value_type solved[6] { };
            if (dimension == 1) {
                const value_type rhs = context.articulated_u(body, 0)
                    - motion_force_dot(context.acceleration(body), context.articulated_U(body, 0));
                solved[0] = context.articulated_D_inverse_scalar(body) * rhs;
            } else {
                value_type rhs[6] { };
                for (int column = 0; column < dimension; ++column) {
                    rhs[column] = context.articulated_u(body, column)
                        - motion_force_dot(
                            context.acceleration(body), context.articulated_U(body, column));
                }
                value_type factor[36] { };
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        factor[row * 6 + column] = context.articulated_D_factor(body, row, column);
                    }
                }
                detail::cholesky_solve(factor, dimension, rhs, solved);
            }
            for (int column = 0; column < dimension; ++column) {
                context.store_acceleration(body, column, solved[column]);
                context.acceleration(body) += context.joint_subspace(body, column) * solved[column];
            }
        }
    }

    // Failure contract, shared by every backend: a robot whose joint-space
    // inertia is not clearly positive (or not finite) ends with its whole
    // generalized-acceleration vector NaN, never stale or partly written, and
    // does not affect any other robot in a batch.
    //
    // A context reports a bad joint through valid_joint_inertia() and
    // factor_joint_matrix(). Returning false stops the pass and calls
    // handle_aba_failure() (one robot per thread: scalar and CUDA). A context
    // that runs several robots in lock-step (SIMD lanes) instead records the
    // failure per lane, returns true so the healthy lanes finish, and poisons
    // the failed lanes in finish_aba().
    template <class Context>
    ARTICULUS_HD void aba(
        Context& context, const SpatialMotion<typename Context::value_type>& root_acceleration)
    {
        initialize_aba(context);
        if (backward_aba(context)) {
            forward_aba(context, root_acceleration);
        }
        context.finish_aba();
    }

} // namespace articulus::detail::algorithm_core
