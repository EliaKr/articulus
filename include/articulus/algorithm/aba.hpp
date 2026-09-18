#pragma once

#include <articulus/algorithm/detail/joint_space.hpp>
#include <articulus/algorithm/kinematics.hpp>

#include <stdexcept>

namespace articulus
{
    namespace detail
    {

        template <class T> T aba_abs(T value) { return value < T(0) ? -value : value; }

        template <class T>
        T motion_force_dot(const SpatialMotion<T>& motion, const SpatialForce<T>& force)
        {
            return motion.angular.dot(force.torque) + motion.linear.dot(force.force);
        }

        template <class T> T force_component(const SpatialForce<T>& force, int row)
        {
            return row < 3 ? force.torque[row] : force.force[row - 3];
        }

        template <class T>
        void add_scaled_force(SpatialForce<T>& target, const SpatialForce<T>& value, T scale)
        {
            target.torque += value.torque * scale;
            target.force += value.force * scale;
        }

        // Factor a small SPD joint-space inertia block. The factor is lower
        // triangular and padded to the fixed six-DoF workspace stride.
        template <class T> void factor_joint_matrix(const T* matrix, int dimension, T* factor)
        {
            T scale = T(0);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    const T magnitude = aba_abs(matrix[row * 6 + column]);
                    if (magnitude > scale) {
                        scale = magnitude;
                    }
                }
            }

            const T tolerance
                = math::constants<T>::epsilon * (scale > T(1) ? scale : T(1)) * T(128);
            const bool valid = detail::cholesky_factor(
                matrix, dimension, factor, [](T value) { return math::sqrt(value); },
                [tolerance](T value) { return value > tolerance; });
            if (!valid) {
                throw std::domain_error("ABA joint-space inertia is not positive definite");
            }
        }

        template <class T>
        void compute_aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
            const T* tau, const SpatialForce<T>* external_forces, T* a)
        {
            detail::compute_dynamics_kinematics(model, q, workspace);
            detail::compute_velocities(model, workspace, v);

            for (int i = 0; i < model.njoints; ++i) {
                workspace.articulated_inertia[i] = model.inertia_matrix[i];
                workspace.articulated_bias[i]
                    = cross_force(workspace.v[i], model.inertia[i].momentum(workspace.v[i]));
                if (external_forces != nullptr) {
                    workspace.articulated_bias[i].torque -= external_forces[i].torque;
                    workspace.articulated_bias[i].force -= external_forces[i].force;
                }
                const int dimension = model.joint_nv[i];
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        workspace.articulated_D_factor_block(i)[row * 6 + column] = T(0);
                    }
                }
                workspace.articulated_D_inverse_scalar_value(i) = T(0);
                for (int entry = 0; entry < dimension; ++entry) {
                    workspace.articulated_u_block(i)[entry] = T(0);
                    workspace.articulated_U_columns(i)[entry] = SpatialForce<T> { };
                }
            }

            // Backward pass: eliminate each joint's acceleration and fold its
            // articulated body into the parent.
            for (int i = model.njoints - 1; i >= 0; --i) {
                const int vi = model.v_index[i];
                const int dimension = model.joint_nv[i];
                const SpatialMotion<T>* subspaces = model.joint_subspaces + i * 6;
                SpatialMatrix6<T> reduced_inertia = workspace.articulated_inertia[i];

                T joint_inertia[36] { };
                T joint_bias[6] { };
                SpatialForce<T> reduced_bias;
                if (dimension == 1) {
                    const SpatialMotion<T> S = subspaces[0];
                    workspace.articulated_U_columns(i)[0] = workspace.articulated_inertia[i].mul(S);
                    const T joint_inertia_scalar
                        = motion_force_dot(S, workspace.articulated_U_columns(i)[0]);
                    const T magnitude = aba_abs(joint_inertia_scalar);
                    const T tolerance = math::constants<T>::epsilon
                        * (magnitude > T(1) ? magnitude : T(1)) * T(128);
                    if (!(joint_inertia_scalar > tolerance)) {
                        throw std::domain_error("ABA joint-space inertia is not positive definite");
                    }
                    const T inverse = T(1) / joint_inertia_scalar;
                    workspace.articulated_D_inverse_scalar_value(i) = inverse;
                    const T bias = vi >= 0
                        ? tau[vi] - motion_force_dot(S, workspace.articulated_bias[i])
                        : -motion_force_dot(S, workspace.articulated_bias[i]);
                    workspace.articulated_u_block(i)[0] = bias;
                    reduced_inertia.subtract_rank_one(
                        workspace.articulated_U_columns(i)[0], inverse);
                    reduced_bias
                        = workspace.articulated_bias[i] + reduced_inertia.mul(workspace.c[i]);
                    add_scaled_force(
                        reduced_bias, workspace.articulated_U_columns(i)[0], inverse * bias);
                } else if (dimension > 0) {
                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<T> S = subspaces[column];
                        workspace.articulated_U_columns(i)[column]
                            = workspace.articulated_inertia[i].mul(S);
                        for (int row = 0; row < dimension; ++row) {
                            const SpatialMotion<T> row_S = subspaces[row];
                            joint_inertia[row * 6 + column] = motion_force_dot(
                                row_S, workspace.articulated_U_columns(i)[column]);
                        }
                    }
                    factor_joint_matrix(
                        joint_inertia, dimension, workspace.articulated_D_factor_block(i));

                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<T> S = subspaces[column];
                        joint_bias[column] = vi >= 0
                            ? tau[vi + column] - motion_force_dot(S, workspace.articulated_bias[i])
                            : -motion_force_dot(S, workspace.articulated_bias[i]);
                        workspace.articulated_u_block(i)[column] = joint_bias[column];
                    }

                    T solved_U[6][6] { };
                    for (int column = 0; column < 6; ++column) {
                        T rhs[6] { };
                        T solution[6] { };
                        for (int alpha = 0; alpha < dimension; ++alpha) {
                            rhs[alpha] = force_component(
                                workspace.articulated_U_columns(i)[alpha], column);
                        }
                        detail::cholesky_solve(
                            workspace.articulated_D_factor_block(i), dimension, rhs, solution);
                        for (int alpha = 0; alpha < dimension; ++alpha) {
                            solved_U[alpha][column] = solution[alpha];
                        }
                    }
                    for (int row = 0; row < 6; ++row) {
                        for (int column = 0; column < 6; ++column) {
                            T correction = T(0);
                            for (int alpha = 0; alpha < dimension; ++alpha) {
                                correction += force_component(
                                                  workspace.articulated_U_columns(i)[alpha], row)
                                    * solved_U[alpha][column];
                            }
                            reduced_inertia(row, column) -= correction;
                        }
                    }
                    reduced_bias
                        = workspace.articulated_bias[i] + reduced_inertia.mul(workspace.c[i]);
                    T solved_bias[6] { };
                    detail::cholesky_solve(workspace.articulated_D_factor_block(i), dimension,
                        joint_bias, solved_bias);
                    for (int alpha = 0; alpha < dimension; ++alpha) {
                        add_scaled_force(reduced_bias, workspace.articulated_U_columns(i)[alpha],
                            solved_bias[alpha]);
                    }
                } else {
                    reduced_bias
                        = workspace.articulated_bias[i] + reduced_inertia.mul(workspace.c[i]);
                }

                workspace.articulated_inertia[i] = reduced_inertia;
                workspace.articulated_bias[i] = reduced_bias;

                const int parent = model.parent[i];
                if (parent >= 0) {
                    workspace.articulated_inertia[parent]
                        += reduced_inertia.transform_symmetric_to_parent(workspace.Xup[i]);
                    workspace.articulated_bias[parent]
                        += workspace.Xup[i].apply_force_to_parent(reduced_bias);
                }
            }

            // Forward pass: solve each joint acceleration after its parent
            // acceleration is known. The root acceleration is the gravity
            // offset used by inverse dynamics, so the returned generalized
            // acceleration vector satisfies the same equations as rnea.
            for (int i = 0; i < model.njoints; ++i) {
                const int parent = model.parent[i];
                const SpatialMotion<T> parent_a = parent >= 0
                    ? workspace.a[parent]
                    : SpatialMotion<T> { Vec3<T> { }, -model.gravity };
                workspace.a[i] = workspace.Xup[i].apply_motion(parent_a) + workspace.c[i];

                const int vi = model.v_index[i];
                const int dimension = model.joint_nv[i];
                if (dimension == 0) {
                    continue;
                }
                T rhs[6] { };
                T solved[6] { };
                const SpatialMotion<T>* subspaces = model.joint_subspaces + i * 6;
                if (dimension == 1) {
                    rhs[0] = workspace.articulated_u_block(i)[0]
                        - motion_force_dot(workspace.a[i], workspace.articulated_U_columns(i)[0]);
                    solved[0] = workspace.articulated_D_inverse_scalar_value(i) * rhs[0];
                } else {
                    for (int column = 0; column < dimension; ++column) {
                        rhs[column] = workspace.articulated_u_block(i)[column]
                            - motion_force_dot(
                                workspace.a[i], workspace.articulated_U_columns(i)[column]);
                    }
                    detail::cholesky_solve(
                        workspace.articulated_D_factor_block(i), dimension, rhs, solved);
                }
                if (vi >= 0) {
                    for (int column = 0; column < dimension; ++column) {
                        a[vi + column] = solved[column];
                    }
                }
                for (int column = 0; column < dimension; ++column) {
                    workspace.a[i] += subspaces[column] * solved[column];
                }
            }
        }

    } // namespace detail

    // Compute generalized accelerations from q, v, and applied generalized
    // forces tau. External forces are body-aligned and expressed in body
    // coordinates, matching the RNEA interface.
    template <class T>
    void aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv), "tau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv), "a output");
#endif
        workspace.invalidate_body_state();
        detail::compute_aba(model, workspace, q, v, tau, external_forces, a);
    }

    template <class T>
    void aba(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* a)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        detail::require_buffer(q, static_cast<std::size_t>(model.nq()), "q input");
        detail::require_buffer(v, static_cast<std::size_t>(model.nv()), "v input");
        detail::require_buffer(tau, static_cast<std::size_t>(model.nv()), "tau input");
        detail::require_buffer(a, static_cast<std::size_t>(model.nv()), "a output");
#endif
        workspace.invalidate_body_state();
        detail::compute_aba(model.view(), workspace, q, v, tau, external_forces, a);
    }

    template <class T>
    void aba(const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v,
        const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

    template <class T>
    void aba(
        const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

} // namespace articulus
