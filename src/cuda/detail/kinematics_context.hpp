#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/batch/batch.hpp>

#include "scratch_arrays.hpp"

#include <cstddef>
#include <type_traits>

namespace articulus::cuda::detail
{

    // HasMimic == false compiles the mimic branch away for kernels that never see a mimic model.
    // WorkspaceScratch: see DynamicsContext.
    template <class T, bool HasMimic = false, bool WorkspaceScratch = false>
    struct KinematicsContext
    {
        using value_type = T;

        ModelView<T> model;
        BatchWorkspaceView<T> workspace;
        const T* q;
        int environment;

        // This robot's per-body scratch: the workspace's arrays, or a block's shared memory.
        using Scratch = std::conditional_t<WorkspaceScratch, NoScratchArrays<T>, ScratchArrays<T>>;
        Scratch scratch { Scratch::of(workspace, environment) };

        // Entry i of a workspace array (WorkspaceScratch).
        __device__ std::size_t workspace_entry(std::size_t entry) const
        {
            return entry * static_cast<std::size_t>(workspace.batch_size) + environment;
        }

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
                            * q[static_cast<std::size_t>(environment) * model.nq
                                + model.q_index[model.mimic_source[body]]]
                        + model.mimic_offset[body];
                    return model.joint_models[body].compose_transform(
                        model.xtree_of(body, environment), joint_q);
                }
            }
            if (qi >= 0) {
                for (int coordinate = 0; coordinate < model.joint_nq[body]; ++coordinate) {
                    joint_q[coordinate]
                        = q[static_cast<std::size_t>(environment) * model.nq + qi + coordinate];
                }
            }
            return model.joint_models[body].compose_transform(
                model.xtree_of(body, environment), joint_q);
        }

        __device__ SpatialTransform<T>& xup(int body)
        {
            if constexpr (WorkspaceScratch) {
                return workspace.Xup[workspace_entry(static_cast<std::size_t>(body))];
            } else {
                return scratch.Xup[scratch.index(static_cast<std::size_t>(body))];
            }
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
