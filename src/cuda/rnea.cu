#include <articulus/algorithm/cuda/rnea.hpp>

#include "detail/dynamics.hpp"
#include "detail/launch.hpp"

namespace articulus::cuda
{
    namespace
    {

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
                    for (int coordinate = 0; coordinate < model.joint_nq[i]; ++coordinate) {
                        joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SE3<T> motion = model.joint_models[i].pose(joint_q);
                workspace.Xup[index] = SpatialTransform<T>::compose(model.Xtree[i], motion);
                const int parent = model.parent[i];

                const int vi = model.v_index[i];
                T joint_v[6] { };
                T joint_a[6] { };
                if (vi >= 0) {
                    for (int coordinate = 0; coordinate < model.joint_nv[i]; ++coordinate) {
                        joint_v[coordinate] = v[(vi + coordinate) * workspace.batch_size + env];
                        joint_a[coordinate] = a[(vi + coordinate) * workspace.batch_size + env];
                    }
                }
                const SpatialMotion<T> vj = detail::joint_motion(model, i, joint_v);
                const SpatialMotion<T> a_motion = detail::joint_motion(model, i, joint_a);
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
                    for (int column = 0; column < model.joint_nv[i]; ++column) {
                        const SpatialMotion<T> S = model.joint_subspaces[i * 6 + column];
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

    template <class T> void rnea(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        int block_size = batch.launch_config().threads_per_block;
        if (block_size == LaunchConfig::automatic) {
            if (batch.automatic_rnea_threads_ == 0) {
                batch.automatic_rnea_threads_
                    = detail::automatic_threads_per_block(rnea_kernel<T>, batch.batch_size());
            }
            block_size = batch.automatic_rnea_threads_;
        }
        const int blocks = detail::blocks_for(batch.batch_size(), block_size);
        rnea_kernel<<<blocks, block_size, 0, stream>>>(model.view(), batch.workspace_view(),
            batch.q_data(), batch.v_data(), batch.a_data(), batch.external_forces_device(),
            batch.tau_data());
        detail::check(cudaGetLastError(), "rnea kernel launch");
        batch.invalidate_computed_state();
    }

    template void rnea<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
