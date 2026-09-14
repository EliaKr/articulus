#include <articulus/algorithm/fk.hpp>
#include <articulus/cuda/batch.hpp>

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __global__ void forward_kinematics_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            for (int i = 0; i < model.njoints; ++i) {
                const int qi = model.q_index[i];
                T configuration[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_models[i].nq();
                        ++coordinate) {
                        configuration[coordinate]
                            = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> motion = model.joint_models[i].pose(configuration);
                const SE3<T> local = model.Xtree[i].to_pose() * motion;
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                workspace.Xup[index] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[index] = parent >= 0
                    ? workspace.pose[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        * local
                    : local;
            }
        }

        template <class T>
        __global__ void rnea_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* qd, const T* qdd, T* tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            for (int i = 0; i < model.njoints; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const int qi = model.q_index[i];
                T configuration[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_models[i].nq();
                        ++coordinate) {
                        configuration[coordinate]
                            = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> motion = model.joint_models[i].pose(configuration);
                const SE3<T> local = model.Xtree[i].to_pose() * motion;
                workspace.Xup[index] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[index] = parent >= 0
                    ? workspace.pose[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        * local
                    : local;

                const int vi = model.v_index[i];
                T velocity[6] { };
                T acceleration[6] { };
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_models[i].nv();
                        ++coordinate) {
                        velocity[coordinate] = qd[(vi + coordinate) * workspace.batch_size + env];
                        acceleration[coordinate]
                            = qdd[(vi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SpatialMotion<T> vj = model.joint_models[i].motion(velocity);
                const SpatialMotion<T> qdd_motion = model.joint_models[i].motion(acceleration);
                const SpatialMotion<T> parent_velocity = parent >= 0
                    ? workspace.v[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { };
                const SpatialMotion<T> parent_acceleration = parent >= 0
                    ? workspace.a[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { Vec3<T> { }, -model.gravity };

                workspace.v[index] = workspace.Xup[index].apply_motion(parent_velocity) + vj;
                workspace.c[index] = cross_motion(workspace.v[index], vj);
                workspace.a[index] = workspace.Xup[index].apply_motion(parent_acceleration)
                    + qdd_motion + workspace.c[index];
                const SpatialForce<T> momentum = model.inertia[i].momentum(workspace.v[index]);
                workspace.f[index] = model.inertia[i].mul(workspace.a[index])
                    + cross_force(workspace.v[index], momentum);
            }

            for (int i = model.njoints - 1; i >= 0; --i) {
                const std::size_t index = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const int vi = model.v_index[i];
                if (vi >= 0) {
                    for (int column = 0; column < model.joint_models[i].nv(); ++column) {
                        const SpatialMotion<T> S = model.joint_models[i].motion_subspace(column);
                        tau[(vi + column) * workspace.batch_size + env]
                            = S.angular.dot(workspace.f[index].torque)
                            + S.linear.dot(workspace.f[index].force);
                    }
                }
                const int parent = model.parent[i];
                if (parent >= 0) {
                    workspace.f[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        += workspace.Xup[index].apply_force_to_parent(workspace.f[index]);
                }
            }
        }

    } // namespace

    template <class T>
    void forward_kinematics(cudaStream_t stream, const DeviceModel<T>& model, Batch<T>& batch)
    {
        const int threads = 128;
        const int blocks = (batch.batch_size() + threads - 1) / threads;
        forward_kinematics_kernel<<<blocks, threads, 0, stream>>>(
            model.view(), batch.workspace_view(), batch.q_device());
        detail::check(cudaGetLastError(), "forward_kinematics kernel launch");
    }

    template <class T> void rnea(cudaStream_t stream, const DeviceModel<T>& model, Batch<T>& batch)
    {
        const int threads = 128;
        const int blocks = (batch.batch_size() + threads - 1) / threads;
        rnea_kernel<<<blocks, threads, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_device(), batch.qd_device(), batch.qdd_device(), batch.tau_device());
        detail::check(cudaGetLastError(), "rnea kernel launch");
    }

    template class DeviceModel<float>;
    template class DeviceModel<double>;
    template class Batch<float>;
    template class Batch<double>;
    template void forward_kinematics<float>(cudaStream_t, const DeviceModel<float>&, Batch<float>&);
    template void forward_kinematics<double>(
        cudaStream_t, const DeviceModel<double>&, Batch<double>&);
    template void rnea<float>(cudaStream_t, const DeviceModel<float>&, Batch<float>&);
    template void rnea<double>(cudaStream_t, const DeviceModel<double>&, Batch<double>&);

} // namespace articulus::cuda
