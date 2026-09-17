#pragma once

#include <articulus/algorithm/simd/rnea.hpp>

namespace articulus::simd
{

    // Compute forward dynamics for every robot in the batch. Generalized
    // vectors use coordinate-major, robot-fastest storage. External forces
    // use body-major, robot-fastest storage and are expressed in body frames.
    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const SpatialForce<T>* external_forces, T* a)
    {
        detail::validate_aba_buffers(model, workspace, q, v, tau, a);
        detail::compute_dynamics_kinematics(model, workspace, q);

        using P = Pack<T, Width>;
        const int batch_size = workspace.batch_size();
        const int packed_batch_size = workspace.packed_batch_size();
        const P gravity_x(model.gravity().x);
        const P gravity_y(model.gravity().y);
        const P gravity_z(model.gravity().z);
        for (int packed_robot = 0; packed_robot < packed_batch_size; ++packed_robot) {
            const int base = packed_robot * Width;
            for (int body = 0; body < model.num_bodies(); ++body) {
                const std::size_t index = workspace.body_index(body, packed_robot);
                P joint_v[6] { };
                const int vi = model.v_index()[body];
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < workspace.joint_nv_data()[body];
                        ++coordinate) {
                        joint_v[coordinate] = detail::load_coordinate<T, Width>(
                            v, vi + coordinate, batch_size, base);
                    }
                }
                const SpatialMotion<P> joint_velocity = detail::packed_joint_motion<T, Width>(
                    workspace.joint_subspace_data(body), joint_v, workspace.joint_nv_data()[body]);
                const int parent = model.parent()[body];
                const SpatialMotion<P> parent_velocity = parent >= 0
                    ? workspace.v_data()[workspace.body_index(parent, packed_robot)]
                    : SpatialMotion<P> { };
                workspace.v_data()[index]
                    = workspace.Xup_data()[index].apply_motion(parent_velocity) + joint_velocity;
                workspace.c_data()[index] = cross_motion(workspace.v_data()[index], joint_velocity);
                workspace.articulated_inertia_data()[index] = workspace.inertia_data()[body];
                workspace.articulated_bias_data()[index] = cross_force(workspace.v_data()[index],
                    workspace.spatial_inertia_data()[body].momentum(workspace.v_data()[index]));
                if (external_forces != nullptr) {
                    const SpatialForce<P> external = detail::load_external_force<T, Width>(
                        external_forces, body, batch_size, base);
                    workspace.articulated_bias_data()[index].torque -= external.torque;
                    workspace.articulated_bias_data()[index].force -= external.force;
                }
                const int dimension = workspace.joint_nv_data()[body];
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        workspace.articulated_D_inverse_data()[index * 36 + row * 6 + column]
                            = P(T(0));
                    }
                }
                for (int entry = 0; entry < dimension; ++entry) {
                    workspace.articulated_u_data()[index * 6 + entry] = P(T(0));
                    workspace.articulated_U_data()[index * 6 + entry] = SpatialForce<P> { };
                }
            }

            // Backward pass: eliminate each joint's acceleration and fold its
            // articulated body into the parent.
            for (int body = model.num_bodies() - 1; body >= 0; --body) {
                const std::size_t index = workspace.body_index(body, packed_robot);
                const int vi = model.v_index()[body];
                const int dimension = workspace.joint_nv_data()[body];
                SpatialMatrix6<P> reduced_inertia = workspace.articulated_inertia_data()[index];
                P joint_inertia[36] { };
                P joint_bias[6] { };
                SpatialForce<P> reduced_bias;
                if (dimension == 1) {
                    const SpatialMotion<P> subspace = workspace.joint_subspace_data(body)[0];
                    const SpatialForce<P> U
                        = workspace.articulated_inertia_data()[index].mul(subspace);
                    workspace.articulated_U_data()[index * 6] = U;
                    const P joint_inertia_scalar = detail::motion_force_dot<T, Width>(subspace, U);
                    const P magnitude = detail::packed_abs(joint_inertia_scalar);
                    const P tolerance = P(math::constants<T>::epsilon * T(128))
                        * select(magnitude > P(T(1)), magnitude, P(T(1)));
                    if (detail::any_mask(!(magnitude > tolerance))) {
                        throw std::runtime_error("SIMD ABA joint-space inertia is singular");
                    }
                    const P inverse = P(T(1)) / joint_inertia_scalar;
                    workspace.articulated_D_inverse_data()[index * 36] = inverse;
                    const P bias = vi >= 0
                        ? detail::load_coordinate<T, Width>(tau, vi, batch_size, base)
                            - detail::motion_force_dot<T, Width>(
                                subspace, workspace.articulated_bias_data()[index])
                        : -detail::motion_force_dot<T, Width>(
                              subspace, workspace.articulated_bias_data()[index]);
                    workspace.articulated_u_data()[index * 6] = bias;
                    detail::subtract_rank_one<T, Width>(reduced_inertia, U, inverse);
                    reduced_bias = workspace.articulated_bias_data()[index]
                        + reduced_inertia.mul(workspace.c_data()[index]);
                    detail::add_scaled_force<T, Width>(reduced_bias, U, inverse * bias);
                } else if (dimension > 1) {
                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<P> subspace
                            = workspace.joint_subspace_data(body)[column];
                        workspace.articulated_U_data()[index * 6 + column]
                            = workspace.articulated_inertia_data()[index].mul(subspace);
                        for (int row = 0; row < dimension; ++row) {
                            const SpatialMotion<P> row_subspace
                                = workspace.joint_subspace_data(body)[row];
                            joint_inertia[row * 6 + column] = detail::motion_force_dot<T, Width>(
                                row_subspace, workspace.articulated_U_data()[index * 6 + column]);
                        }
                    }
                    detail::invert_joint_matrix<T, Width>(joint_inertia, dimension,
                        workspace.articulated_D_inverse_data() + index * 36);

                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<P> subspace
                            = workspace.joint_subspace_data(body)[column];
                        joint_bias[column] = vi >= 0
                            ? detail::load_coordinate<T, Width>(tau, vi + column, batch_size, base)
                                - detail::motion_force_dot<T, Width>(
                                    subspace, workspace.articulated_bias_data()[index])
                            : -detail::motion_force_dot<T, Width>(
                                  subspace, workspace.articulated_bias_data()[index]);
                        workspace.articulated_u_data()[index * 6 + column] = joint_bias[column];
                    }

                    for (int row = 0; row < 6; ++row) {
                        for (int column = 0; column < 6; ++column) {
                            P correction(T(0));
                            for (int alpha = 0; alpha < dimension; ++alpha) {
                                for (int beta = 0; beta < dimension; ++beta) {
                                    correction
                                        += detail::force_component<T, Width>(
                                               workspace.articulated_U_data()[index * 6 + alpha],
                                               row)
                                        * workspace.articulated_D_inverse_data()[index * 36
                                            + alpha * 6 + beta]
                                        * detail::force_component<T, Width>(
                                            workspace.articulated_U_data()[index * 6 + beta],
                                            column);
                                }
                            }
                            reduced_inertia(row, column) -= correction;
                        }
                    }
                    reduced_bias = workspace.articulated_bias_data()[index]
                        + reduced_inertia.mul(workspace.c_data()[index]);
                    for (int alpha = 0; alpha < dimension; ++alpha) {
                        P coefficient(T(0));
                        for (int beta = 0; beta < dimension; ++beta) {
                            coefficient
                                += workspace
                                       .articulated_D_inverse_data()[index * 36 + alpha * 6 + beta]
                                * joint_bias[beta];
                        }
                        detail::add_scaled_force<T, Width>(reduced_bias,
                            workspace.articulated_U_data()[index * 6 + alpha], coefficient);
                    }
                } else {
                    reduced_bias = workspace.articulated_bias_data()[index]
                        + reduced_inertia.mul(workspace.c_data()[index]);
                }
                workspace.articulated_inertia_data()[index] = reduced_inertia;
                workspace.articulated_bias_data()[index] = reduced_bias;

                const int parent = model.parent()[body];
                if (parent >= 0) {
                    const std::size_t parent_index = workspace.body_index(parent, packed_robot);
                    workspace.articulated_inertia_data()[parent_index]
                        += reduced_inertia.transform_symmetric_to_parent(
                            workspace.Xup_data()[index]);
                    workspace.articulated_bias_data()[parent_index]
                        += workspace.Xup_data()[index].apply_force_to_parent(reduced_bias);
                }
            }

            // Forward pass: solve each joint acceleration after its parent
            // acceleration is known.
            for (int body = 0; body < model.num_bodies(); ++body) {
                const std::size_t index = workspace.body_index(body, packed_robot);
                const int parent = model.parent()[body];
                const SpatialMotion<P> parent_acceleration = parent >= 0
                    ? workspace.a_data()[workspace.body_index(parent, packed_robot)]
                    : SpatialMotion<P> { { }, { -gravity_x, -gravity_y, -gravity_z } };
                workspace.a_data()[index]
                    = workspace.Xup_data()[index].apply_motion(parent_acceleration)
                    + workspace.c_data()[index];

                const int vi = model.v_index()[body];
                const int dimension = workspace.joint_nv_data()[body];
                if (dimension == 0) {
                    continue;
                }
                P solved[6] { };
                if (dimension == 1) {
                    const P rhs = workspace.articulated_u_data()[index * 6]
                        - detail::motion_force_dot<T, Width>(
                            workspace.a_data()[index], workspace.articulated_U_data()[index * 6]);
                    solved[0] = workspace.articulated_D_inverse_data()[index * 36] * rhs;
                } else {
                    P rhs[6] { };
                    for (int column = 0; column < dimension; ++column) {
                        rhs[column] = workspace.articulated_u_data()[index * 6 + column]
                            - detail::motion_force_dot<T, Width>(workspace.a_data()[index],
                                workspace.articulated_U_data()[index * 6 + column]);
                    }
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            solved[row]
                                += workspace
                                       .articulated_D_inverse_data()[index * 36 + row * 6 + column]
                                * rhs[column];
                        }
                    }
                }
                if (vi >= 0) {
                    for (int column = 0; column < dimension; ++column) {
                        detail::store_coordinate<T, Width>(
                            solved[column], a, vi + column, batch_size, base);
                    }
                }
                for (int column = 0; column < dimension; ++column) {
                    workspace.a_data()[index]
                        += workspace.joint_subspace_data(body)[column] * solved[column];
                }
            }
        }
    }

    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T* a)
    {
        aba(model, workspace, q, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a);
    }

    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, Batch<T, Width>& batch)
    {
        aba(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.tau_data(),
            batch.external_forces_data(), batch.a_data());
    }

    template <class T, int Width = native_width_v<T>>
    void aba(const Model<T>& model, BatchView<T, Width>& batch)
    {
        aba(model, batch.workspace(), batch.q_data(), batch.v_data(), batch.tau_data(),
            batch.external_forces_data(), batch.a_data());
    }

} // namespace articulus::simd
