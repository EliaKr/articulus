#include <articulus/algorithm/cuda/aba.hpp>

#include "detail/dynamics.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

        constexpr int max_joint_dofs = 6;

        template <class T> __device__ T absolute(T value) { return value < T(0) ? -value : value; }

        template <class T>
        __device__ T motion_force_dot(const SpatialMotion<T>& motion, const SpatialForce<T>& force)
        {
            return motion.angular.dot(force.torque) + motion.linear.dot(force.force);
        }

        template <class T> __device__ T force_component(const SpatialForce<T>& force, int row)
        {
            return row < 3 ? force.torque[row] : force.force[row - 3];
        }

        template <class T>
        __device__ void add_scaled_force(
            SpatialForce<T>& target, const SpatialForce<T>& value, T scale)
        {
            target.torque += value.torque * scale;
            target.force += value.force * scale;
        }

        template <class T>
        __device__ bool invert_joint_matrix(const T* matrix, int dimension, T* inverse)
        {
            if (dimension == 1) {
                const T magnitude = absolute(matrix[0]);
                const T tolerance
                    = math::constants<T>::epsilon * (magnitude > T(1) ? magnitude : T(1)) * T(128);
                if (!(magnitude > tolerance)) {
                    return false;
                }
                inverse[0] = T(1) / matrix[0];
                return true;
            }

            T augmented[max_joint_dofs][2 * max_joint_dofs] { };
            T scale = T(0);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    augmented[row][column] = matrix[row * 6 + column];
                    const T magnitude = absolute(augmented[row][column]);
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
                    if (absolute(augmented[row][column]) > absolute(augmented[pivot][column])) {
                        pivot = row;
                    }
                }
                if (!(absolute(augmented[pivot][column]) > tolerance)) {
                    return false;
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
            return true;
        }

        template <class T>
        __global__ void aba_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* v, const T* tau, const SpatialForce<T>* external_forces, T* a)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            for (int i = 0; i < model.njoints; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const int qi = model.q_index[i];
                T joint_q[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nq[i]; ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                workspace.Xup[index] = SpatialTransform<T>::compose(
                    model.Xtree[i], model.joint_models[i].pose(joint_q));
                const int parent = model.parent[i];

                T joint_v[6] { };
                const int vi = model.v_index[i];
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nv[i]; ++coordinate) {
                        joint_v[coordinate] = v[(vi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SpatialMotion<T> vj = detail::joint_motion(model, i, joint_v);
                const SpatialMotion<T> parent_v = parent >= 0
                    ? workspace.v[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { };
                workspace.v[index] = workspace.Xup[index].apply_motion(parent_v) + vj;
                workspace.c[index] = cross_motion(workspace.v[index], vj);

                workspace.articulated_inertia[index] = model.inertia_matrix[i];
                workspace.articulated_bias[index] = cross_force(
                    workspace.v[index], model.inertia[i].momentum(workspace.v[index]));
                if (external_forces != nullptr) {
                    workspace.articulated_bias[index].torque -= external_forces[index].torque;
                    workspace.articulated_bias[index].force -= external_forces[index].force;
                }
                const int dimension = model.joint_nv[i];
                for (int row = 0; row < dimension; ++row) {
                    for (int column = 0; column < dimension; ++column) {
                        workspace.articulated_D_inverse[(i * 36 + row * 6 + column)
                                * workspace.batch_size
                            + env] = T(0);
                    }
                }
                for (int entry = 0; entry < dimension; ++entry) {
                    workspace.articulated_u[(i * 6 + entry) * workspace.batch_size + env] = T(0);
                    workspace.articulated_U[(i * 6 + entry) * workspace.batch_size + env]
                        = SpatialForce<T> { };
                }
            }

            for (int i = model.njoints - 1; i >= 0; --i) {
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const int vi = model.v_index[i];
                const int dimension = model.joint_nv[i];
                const SpatialMotion<T>* subspaces = model.joint_subspaces + i * 6;
                SpatialMatrix6<T> reduced_inertia = workspace.articulated_inertia[index];
                T joint_inertia[36] { };
                T joint_bias[6] { };
                SpatialForce<T> reduced_bias;
                if (dimension == 1) {
                    const SpatialMotion<T> S = subspaces[0];
                    const SpatialForce<T> U = workspace.articulated_inertia[index].mul(S);
                    workspace.articulated_U[(i * 6) * workspace.batch_size + env] = U;
                    const T joint_inertia_scalar = motion_force_dot(S, U);
                    const T magnitude = absolute(joint_inertia_scalar);
                    const T tolerance = math::constants<T>::epsilon
                        * (magnitude > T(1) ? magnitude : T(1)) * T(128);
                    if (!(magnitude > tolerance)) {
                        if (vi >= 0) {
                            a[vi * workspace.batch_size + env] = T(0) / T(0);
                        }
                        return;
                    }
                    const T inverse = T(1) / joint_inertia_scalar;
                    workspace.articulated_D_inverse[i * 36 * workspace.batch_size + env] = inverse;
                    const T bias = vi >= 0
                        ? tau[vi * workspace.batch_size + env]
                            - motion_force_dot(S, workspace.articulated_bias[index])
                        : -motion_force_dot(S, workspace.articulated_bias[index]);
                    workspace.articulated_u[(i * 6) * workspace.batch_size + env] = bias;
                    reduced_inertia.subtract_rank_one(U, inverse);
                    reduced_bias = workspace.articulated_bias[index]
                        + reduced_inertia.mul(workspace.c[index]);
                    add_scaled_force(reduced_bias, U, inverse * bias);
                    workspace.articulated_inertia[index] = reduced_inertia;
                    workspace.articulated_bias[index] = reduced_bias;
                } else if (dimension > 1) {
                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<T> S = subspaces[column];
                        workspace.articulated_U[(i * 6 + column) * workspace.batch_size + env]
                            = workspace.articulated_inertia[index].mul(S);
                        for (int row = 0; row < dimension; ++row) {
                            const SpatialMotion<T> row_S = subspaces[row];
                            joint_inertia[row * 6 + column] = motion_force_dot(row_S,
                                workspace
                                    .articulated_U[(i * 6 + column) * workspace.batch_size + env]);
                        }
                    }
                    T inverse_block[36] { };
                    if (!invert_joint_matrix(joint_inertia, dimension, inverse_block)) {
                        for (int column = 0; column < dimension; ++column) {
                            a[(vi + column) * workspace.batch_size + env] = T(0) / T(0);
                        }
                        return;
                    }
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            workspace.articulated_D_inverse[(i * 36 + row * 6 + column)
                                    * workspace.batch_size
                                + env] = inverse_block[row * 6 + column];
                        }
                    }

                    for (int column = 0; column < dimension; ++column) {
                        const SpatialMotion<T> S = subspaces[column];
                        joint_bias[column] = vi >= 0
                            ? tau[(vi + column) * workspace.batch_size + env]
                                - motion_force_dot(S, workspace.articulated_bias[index])
                            : -motion_force_dot(S, workspace.articulated_bias[index]);
                        workspace.articulated_u[(i * 6 + column) * workspace.batch_size + env]
                            = joint_bias[column];
                    }

                    for (int row = 0; row < 6; ++row) {
                        for (int column = 0; column < 6; ++column) {
                            T correction = T(0);
                            for (int alpha = 0; alpha < dimension; ++alpha) {
                                for (int beta = 0; beta < dimension; ++beta) {
                                    correction
                                        += force_component(workspace.articulated_U[(i * 6 + alpha)
                                                                   * workspace.batch_size
                                                               + env],
                                               row)
                                        * workspace
                                              .articulated_D_inverse[(i * 36 + alpha * 6 + beta)
                                                      * workspace.batch_size
                                                  + env]
                                        * force_component(
                                            workspace
                                                .articulated_U[(i * 6 + beta) * workspace.batch_size
                                                    + env],
                                            column);
                                }
                            }
                            reduced_inertia(row, column) -= correction;
                        }
                    }
                    reduced_bias = workspace.articulated_bias[index]
                        + reduced_inertia.mul(workspace.c[index]);
                    for (int alpha = 0; alpha < dimension; ++alpha) {
                        T coefficient = T(0);
                        for (int beta = 0; beta < dimension; ++beta) {
                            coefficient
                                += workspace.articulated_D_inverse[(i * 36 + alpha * 6 + beta)
                                           * workspace.batch_size
                                       + env]
                                * joint_bias[beta];
                        }
                        add_scaled_force(reduced_bias,
                            workspace.articulated_U[(i * 6 + alpha) * workspace.batch_size + env],
                            coefficient);
                    }
                    workspace.articulated_inertia[index] = reduced_inertia;
                    workspace.articulated_bias[index] = reduced_bias;
                } else {
                    reduced_bias = workspace.articulated_bias[index]
                        + reduced_inertia.mul(workspace.c[index]);
                    workspace.articulated_inertia[index] = reduced_inertia;
                    workspace.articulated_bias[index] = reduced_bias;
                }

                const int parent = model.parent[i];
                if (parent >= 0) {
                    const std::size_t parent_index
                        = static_cast<std::size_t>(parent) * workspace.batch_size + env;
                    workspace.articulated_inertia[parent_index]
                        += reduced_inertia.transform_symmetric_to_parent(workspace.Xup[index]);
                    workspace.articulated_bias[parent_index]
                        += workspace.Xup[index].apply_force_to_parent(reduced_bias);
                }
            }

            for (int i = 0; i < model.njoints; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const int parent = model.parent[i];
                const SpatialMotion<T> parent_a = parent >= 0
                    ? workspace.a[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { Vec3<T> { }, -model.gravity };
                workspace.a[index]
                    = workspace.Xup[index].apply_motion(parent_a) + workspace.c[index];
                const int vi = model.v_index[i];
                const int dimension = model.joint_nv[i];
                if (dimension == 0) {
                    continue;
                }
                const SpatialMotion<T>* subspaces = model.joint_subspaces + i * 6;
                T solved[6] { };
                if (dimension == 1) {
                    const T rhs = workspace.articulated_u[(i * 6) * workspace.batch_size + env]
                        - motion_force_dot(workspace.a[index],
                            workspace.articulated_U[(i * 6) * workspace.batch_size + env]);
                    solved[0] = workspace.articulated_D_inverse[i * 36 * workspace.batch_size + env]
                        * rhs;
                } else {
                    T rhs[6] { };
                    for (int column = 0; column < dimension; ++column) {
                        rhs[column]
                            = workspace.articulated_u[(i * 6 + column) * workspace.batch_size + env]
                            - motion_force_dot(workspace.a[index],
                                workspace
                                    .articulated_U[(i * 6 + column) * workspace.batch_size + env]);
                    }
                    for (int row = 0; row < dimension; ++row) {
                        for (int column = 0; column < dimension; ++column) {
                            solved[row]
                                += workspace.articulated_D_inverse[(i * 36 + row * 6 + column)
                                           * workspace.batch_size
                                       + env]
                                * rhs[column];
                        }
                    }
                }
                for (int column = 0; column < dimension; ++column) {
                    a[(vi + column) * workspace.batch_size + env] = solved[column];
                    workspace.a[index] += subspaces[column] * solved[column];
                }
            }
        }

    } // namespace

    template <class T> void aba(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        if (batch.batch_size() == 0) {
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_aba_threads_ == 0) {
                batch.automatic_aba_threads_ = detail::automatic_threads_per_block(aba_kernel<T>);
            }
            block_size = batch.automatic_aba_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        aba_kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.tau_data(), batch.external_forces_device(),
            batch.a_data());
        detail::check(cudaGetLastError(), "aba kernel launch");
    }

    template void aba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
