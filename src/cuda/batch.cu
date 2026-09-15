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
                T joint_q[7] { };
                if (qi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_models[i].nq();
                        ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> motion = model.joint_models[i].pose(joint_q);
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
        __global__ void update_frames_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            for (int i = 0; i < model.nframes; ++i) {
                const FrameModelView<T>& frame = model.frames[i];
                const std::size_t frame_index
                    = static_cast<std::size_t>(i) * workspace.batch_size + env;
                const std::size_t body_index
                    = static_cast<std::size_t>(frame.parent_body) * workspace.batch_size + env;
                workspace.frame_pose[frame_index]
                    = workspace.pose[body_index] * frame.Xframe.to_pose();
            }
        }

        template <class T>
        __global__ void jacobian_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            int target_body, int target_frame, ReferenceFrame reference, T* output)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            for (int i = 0; i < model.njoints; ++i) {
                const int parent = model.parent[i];
                for (int column = 0; column < model.nv; ++column) {
                    const std::size_t index
                        = (static_cast<std::size_t>(i) * model.nv + column) * workspace.batch_size
                        + env;
                    SpatialMotion<T> value { };
                    if (parent >= 0) {
                        const std::size_t parent_index
                            = (static_cast<std::size_t>(parent) * model.nv + column)
                                * workspace.batch_size
                            + env;
                        value = workspace
                                    .Xup[static_cast<std::size_t>(i) * workspace.batch_size + env]
                                    .apply_motion(workspace.body_jacobian[parent_index]);
                    }
                    workspace.body_jacobian[index] = value;
                }

                const int vi = model.v_index[i];
                if (vi >= 0) {
                    for (int column = 0; column < model.joint_models[i].nv(); ++column) {
                        const std::size_t index
                            = (static_cast<std::size_t>(i) * model.nv + vi + column)
                                * workspace.batch_size
                            + env;
                        workspace.body_jacobian[index]
                            += model.joint_models[i].motion_subspace(column);
                    }
                }
            }

            const bool write_frame = target_frame >= 0;
            const int body = write_frame ? model.frames[target_frame].parent_body : target_body;
            for (int column = 0; column < model.nv; ++column) {
                const std::size_t index
                    = (static_cast<std::size_t>(body) * model.nv + column) * workspace.batch_size
                    + env;
                const SpatialMotion<T> local_value = write_frame
                    ? model.frames[target_frame].Xframe.apply_motion(workspace.body_jacobian[index])
                    : workspace.body_jacobian[index];
                SpatialMotion<T> value = local_value;
                if (reference == ReferenceFrame::World) {
                    const SE3<T> target_pose = write_frame
                        ? workspace
                                .pose[static_cast<std::size_t>(body) * workspace.batch_size + env]
                            * model.frames[target_frame].Xframe.to_pose()
                        : workspace
                              .pose[static_cast<std::size_t>(body) * workspace.batch_size + env];
                    value = { target_pose.rotation.act(local_value.angular),
                        target_pose.rotation.act(local_value.linear) };
                }
                const std::size_t output_index
                    = (static_cast<std::size_t>(6) * column) * workspace.batch_size + env;
                output[output_index + 0 * workspace.batch_size] = value.angular.x;
                output[output_index + 1 * workspace.batch_size] = value.angular.y;
                output[output_index + 2 * workspace.batch_size] = value.angular.z;
                output[output_index + 3 * workspace.batch_size] = value.linear.x;
                output[output_index + 4 * workspace.batch_size] = value.linear.y;
                output[output_index + 5 * workspace.batch_size] = value.linear.z;
            }
        }

        template <class T>
        __global__ void rnea_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            const T* v, const T* a, const SpatialForce<T>* external_forces, T* tau)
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
                    for (int coordinate = 0; coordinate < model.joint_models[i].nq();
                        ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> motion = model.joint_models[i].pose(joint_q);
                const SE3<T> local = model.Xtree[i].to_pose() * motion;
                workspace.Xup[index] = SpatialTransform<T>::from_pose(local);
                const int parent = model.parent[i];
                workspace.pose[index] = parent >= 0
                    ? workspace.pose[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                        * local
                    : local;

                const int vi = model.v_index[i];
                T joint_v[6] { };
                T joint_a[6] { };
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_models[i].nv();
                        ++coordinate) {
                        joint_v[coordinate] = v[(vi + coordinate) * workspace.batch_size + env];
                        joint_a[coordinate] = a[(vi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SpatialMotion<T> vj = model.joint_models[i].motion(joint_v);
                const SpatialMotion<T> a_motion = model.joint_models[i].motion(joint_a);
                const SpatialMotion<T> parent_v = parent >= 0
                    ? workspace.v[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { };
                const SpatialMotion<T> parent_a = parent >= 0
                    ? workspace.a[static_cast<std::size_t>(parent) * workspace.batch_size + env]
                    : SpatialMotion<T> { Vec3<T> { }, -model.gravity };

                workspace.v[index] = workspace.Xup[index].apply_motion(parent_v) + vj;
                workspace.c[index] = cross_motion(workspace.v[index], vj);
                workspace.a[index]
                    = workspace.Xup[index].apply_motion(parent_a) + a_motion + workspace.c[index];
                const SpatialForce<T> momentum = model.inertia[i].momentum(workspace.v[index]);
                workspace.f[index] = model.inertia[i].mul(workspace.a[index])
                    + cross_force(workspace.v[index], momentum);
                if (external_forces != nullptr) {
                    workspace.f[index].torque -= external_forces[index].torque;
                    workspace.f[index].force -= external_forces[index].force;
                }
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
    void forward_kinematics(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        const int threads = 128;
        const int blocks = (batch.batch_size() + threads - 1) / threads;
        forward_kinematics_kernel<<<blocks, threads, 0, stream>>>(
            model.view(), batch.workspace_view(), batch.q_device());
        detail::check(cudaGetLastError(), "forward_kinematics kernel launch");
    }

    template <class T>
    void update_frames(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        batch.ensure_frame_pose_storage();
        const int threads = 128;
        const int blocks = (batch.batch_size() + threads - 1) / threads;
        update_frames_kernel<<<blocks, threads, 0, stream>>>(model.view(), batch.workspace_view());
        detail::check(cudaGetLastError(), "update_frames kernel launch");
    }

    template <class T>
    void forward_frame_kinematics(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        forward_kinematics(model, batch, stream);
        update_frames(model, batch, stream);
    }

    template <class T>
    void body_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int body,
        ReferenceFrame reference, cudaStream_t stream)
    {
        if (body < 0 || body >= model.view().njoints) {
            throw std::out_of_range("Articulus body Jacobian index is out of range");
        }
        batch.ensure_jacobian_storage();
        forward_kinematics(model, batch, stream);
        const int threads = 128;
        const int blocks = (batch.batch_size() + threads - 1) / threads;
        jacobian_kernel<<<blocks, threads, 0, stream>>>(
            model.view(), batch.workspace_view(), body, -1, reference, batch.jacobian_device());
        detail::check(cudaGetLastError(), "body_jacobian kernel launch");
    }

    template <class T>
    void frame_jacobian(const DeviceModel<T>& model, Batch<T>& batch, int frame,
        ReferenceFrame reference, cudaStream_t stream)
    {
        if (frame < 0 || frame >= model.view().nframes) {
            throw std::out_of_range("Articulus frame Jacobian index is out of range");
        }
        batch.ensure_jacobian_storage();
        forward_kinematics(model, batch, stream);
        const int threads = 128;
        const int blocks = (batch.batch_size() + threads - 1) / threads;
        jacobian_kernel<<<blocks, threads, 0, stream>>>(
            model.view(), batch.workspace_view(), -1, frame, reference, batch.jacobian_device());
        detail::check(cudaGetLastError(), "frame_jacobian kernel launch");
    }

    template <class T> void rnea(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        const int threads = 128;
        const int blocks = (batch.batch_size() + threads - 1) / threads;
        rnea_kernel<<<blocks, threads, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_device(), batch.v_device(), batch.a_device(), batch.external_forces_device(),
            batch.tau_device());
        detail::check(cudaGetLastError(), "rnea kernel launch");
    }

    template class DeviceModel<float>;
    template class DeviceModel<double>;
    template class Batch<float>;
    template class Batch<double>;
    template void forward_kinematics<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_kinematics<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void update_frames<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void update_frames<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void forward_frame_kinematics<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void forward_frame_kinematics<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void body_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void body_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    template void frame_jacobian<float>(
        const DeviceModel<float>&, Batch<float>&, int, ReferenceFrame, cudaStream_t);
    template void frame_jacobian<double>(
        const DeviceModel<double>&, Batch<double>&, int, ReferenceFrame, cudaStream_t);
    template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
