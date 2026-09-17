#pragma once

#include <articulus/algorithm/kinematics.hpp>

#include <stdexcept>

namespace articulus
{
    namespace detail
    {

        inline constexpr int aba_max_joint_dofs = 6;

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

        template <class T>
        ARTICULUS_FORCEINLINE void subtract_rank_one(
            SpatialMatrix6<T>& matrix, const SpatialForce<T>& column, T scale)
        {
            const T values[6] = { column.torque.x, column.torque.y, column.torque.z, column.force.x,
                column.force.y, column.force.z };
            for (int row = 0; row < 6; ++row) {
                for (int column_index = 0; column_index < 6; ++column_index) {
                    matrix.v[row * 6 + column_index] -= values[row] * scale * values[column_index];
                }
            }
        }

        // Invert the small joint-space inertia block with scaled partial
        // pivoting. Joint models currently have at most six velocity dofs.
        template <class T> void invert_joint_matrix(const T* matrix, int dimension, T* inverse)
        {
            if (dimension == 1) {
                const T magnitude = aba_abs(matrix[0]);
                const T tolerance
                    = math::constants<T>::epsilon * (magnitude > T(1) ? magnitude : T(1)) * T(128);
                if (magnitude <= tolerance) {
                    throw std::runtime_error("ABA joint-space inertia is singular");
                }
                inverse[0] = T(1) / matrix[0];
                return;
            }

            T augmented[aba_max_joint_dofs][2 * aba_max_joint_dofs] { };
            T scale = T(0);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    augmented[row][column] = matrix[row * 6 + column];
                    const T magnitude = aba_abs(augmented[row][column]);
                    if (magnitude > scale) {
                        scale = magnitude;
                    }
                }
                augmented[row][dimension + row] = T(1);
            }

            const T tolerance
                = math::constants<T>::epsilon * (scale > T(1) ? scale : T(1)) * T(128);
            for (int column = 0; column < dimension; ++column) {
                int pivot = column;
                for (int row = column + 1; row < dimension; ++row) {
                    if (aba_abs(augmented[row][column]) > aba_abs(augmented[pivot][column])) {
                        pivot = row;
                    }
                }
                if (aba_abs(augmented[pivot][column]) <= tolerance) {
                    throw std::runtime_error("ABA joint-space inertia is singular");
                }
                if (pivot != column) {
                    for (int entry = 0; entry < 2 * dimension; ++entry) {
                        const T value = augmented[column][entry];
                        augmented[column][entry] = augmented[pivot][entry];
                        augmented[pivot][entry] = value;
                    }
                }

                const T pivot_value = augmented[column][column];
                for (int entry = 0; entry < 2 * dimension; ++entry) {
                    augmented[column][entry] /= pivot_value;
                }
                for (int row = 0; row < dimension; ++row) {
                    if (row == column) {
                        continue;
                    }
                    const T factor = augmented[row][column];
                    for (int entry = 0; entry < 2 * dimension; ++entry) {
                        augmented[row][entry] -= factor * augmented[column][entry];
                    }
                }
            }

            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    inverse[row * 6 + column] = augmented[row][dimension + column];
                }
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
                        workspace.articulated_D_inverse_block(i)[row * 6 + column] = T(0);
                    }
                }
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
                    if (magnitude <= tolerance) {
                        throw std::runtime_error("ABA joint-space inertia is singular");
                    }
                    const T inverse = T(1) / joint_inertia_scalar;
                    workspace.articulated_D_inverse_block(i)[0] = inverse;
                    const T bias = vi >= 0
                        ? tau[vi] - motion_force_dot(S, workspace.articulated_bias[i])
                        : -motion_force_dot(S, workspace.articulated_bias[i]);
                    workspace.articulated_u_block(i)[0] = bias;
                    subtract_rank_one(
                        reduced_inertia, workspace.articulated_U_columns(i)[0], inverse);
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
                    invert_joint_matrix(
                        joint_inertia, dimension, workspace.articulated_D_inverse_block(i));

                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<T> S = subspaces[column];
                        joint_bias[column] = vi >= 0
                            ? tau[vi + column] - motion_force_dot(S, workspace.articulated_bias[i])
                            : -motion_force_dot(S, workspace.articulated_bias[i]);
                        workspace.articulated_u_block(i)[column] = joint_bias[column];
                    }

                    for (int row = 0; row < 6; ++row) {
                        for (int column = 0; column < 6; ++column) {
                            T correction = T(0);
                            for (int alpha = 0; alpha < dimension; ++alpha) {
                                for (int beta = 0; beta < dimension; ++beta) {
                                    correction
                                        += force_component(
                                               workspace.articulated_U_columns(i)[alpha], row)
                                        * workspace.articulated_D_inverse_block(i)[alpha * 6 + beta]
                                        * force_component(
                                            workspace.articulated_U_columns(i)[beta], column);
                                }
                            }
                            reduced_inertia(row, column) -= correction;
                        }
                    }
                    reduced_bias
                        = workspace.articulated_bias[i] + reduced_inertia.mul(workspace.c[i]);
                    for (int alpha = 0; alpha < dimension; ++alpha) {
                        T coefficient = T(0);
                        for (int beta = 0; beta < dimension; ++beta) {
                            coefficient
                                += workspace.articulated_D_inverse_block(i)[alpha * 6 + beta]
                                * joint_bias[beta];
                        }
                        add_scaled_force(
                            reduced_bias, workspace.articulated_U_columns(i)[alpha], coefficient);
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
                    solved[0] = workspace.articulated_D_inverse_block(i)[0] * rhs[0];
                } else {
                    for (int column = 0; column < dimension; ++column) {
                        rhs[column] = workspace.articulated_u_block(i)[column]
                            - motion_force_dot(
                                workspace.a[i], workspace.articulated_U_columns(i)[column]);
                    }
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            solved[row]
                                += workspace.articulated_D_inverse_block(i)[row * 6 + column]
                                * rhs[column];
                        }
                    }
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
        if (model.nv > 0 && a == nullptr) {
            throw std::invalid_argument("ABA requires a generalized acceleration output");
        }
        detail::compute_aba(model, workspace, q, v, tau, external_forces, a);
    }

    template <class T>
    void aba(const Model<T>& model, Workspace<T>& workspace, const T* q, const T* v, const T* tau,
        const SpatialForce<T>* external_forces, T* a)
    {
        aba(model.view(), workspace, q, v, tau, external_forces, a);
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
        aba(model.view(), workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

} // namespace articulus
