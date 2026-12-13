#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/simd/detail/kinematics.hpp>

namespace articulus::simd::detail
{

    // WorkerScratch writes the transforms to the worker's block of the workspace (see
    // DynamicsContext) instead of the pack's, for dynamics that reads them in the same job.
    template <class T, int Width, bool HasMimic, bool WorkerScratch> struct KinematicsContext
    {
        static constexpr bool has_mimic = HasMimic;
        using value_type = Pack<T, Width>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* q;
        int packed_robot;
        int slot { 0 };

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int parent(int body) const { return model.parent()[body]; }
        int frame_parent(int frame) const { return model.frames()[frame].parent_body; }

        ARTICULUS_FORCEINLINE SpatialTransform<Pack<T, Width>> compose_joint_transform(
            int body) const
        {
            return packed_joint_transform<HasMimic, T, Width>(
                model, q, workspace.xtree_transform(body, packed_robot), body);
        }

        SpatialTransform<Pack<T, Width>>& xup(int body)
        {
            return workspace
                .Xup_data()[workspace.body_index(body, WorkerScratch ? slot : packed_robot)];
        }

        SE3<Pack<T, Width>>& pose(int body)
        {
            return workspace.pose_data()[workspace.body_index(body, packed_robot)];
        }

        SE3<Pack<T, Width>>& frame_pose(int frame)
        {
            return workspace.frame_pose_data()[workspace.frame_index(frame, packed_robot)];
        }

        SpatialTransform<Pack<T, Width>> frame_transform(int frame) const
        {
            return SpatialTransform<Pack<T, Width>>::from_pose(
                workspace.frame_transform_data()[frame]);
        }
    };

} // namespace articulus::simd::detail
