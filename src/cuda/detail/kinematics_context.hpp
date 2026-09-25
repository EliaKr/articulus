#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/batch/batch.hpp>

namespace articulus::cuda::detail
{

    // HasMimic == false compiles the mimic branch away for kernels that never see a mimic model.
    template <class T, bool HasMimic = false> struct KinematicsContext
    {
        using value_type = T;

        ModelView<T> model;
        BatchWorkspaceView<T> workspace;
        const T* q;
        int environment;

        __device__ int body_count() const { return model.njoints; }
        __device__ int frame_count() const { return model.nframes; }
        __device__ int parent(int body) const { return model.parent[body]; }
        __device__ int frame_parent(int frame) const { return model.frames[frame].parent_body; }

        __device__ SpatialTransform<T> compose_joint_transform(int body) const
        {
            const int qi = model.q_index[body];
            T joint_q[7] { };
            if constexpr (HasMimic) {
                if (model.nmimic > 0 && model.mimic_source[body] >= 0) {
                    joint_q[0] = model.mimic_multiplier[body]
                            * q[model.q_index[model.mimic_source[body]] * workspace.batch_size
                                + environment]
                        + model.mimic_offset[body];
                    return model.joint_models[body].compose_transform(model.Xtree[body], joint_q);
                }
            }
            if (qi >= 0) {
                for (int coordinate = 0; coordinate < model.joint_nq[body]; ++coordinate) {
                    joint_q[coordinate] = q[(qi + coordinate) * workspace.batch_size + environment];
                }
            }
            return model.joint_models[body].compose_transform(model.Xtree[body], joint_q);
        }

        __device__ SpatialTransform<T>& xup(int body)
        {
            return workspace
                .Xup[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SE3<T>& pose(int body)
        {
            return workspace
                .pose[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SE3<T>& frame_pose(int frame)
        {
            return workspace
                .frame_pose[static_cast<std::size_t>(frame) * workspace.batch_size + environment];
        }

        __device__ SpatialTransform<T> frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }
    };

} // namespace articulus::cuda::detail
