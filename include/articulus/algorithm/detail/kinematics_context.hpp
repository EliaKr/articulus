#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/algorithm/workspace.hpp>

namespace articulus::detail
{

    template <class T, bool HasMimic = false> struct KinematicsContext
    {
        static constexpr bool has_mimic = HasMimic;
        using value_type = T;

        const ModelView<T>& model;
        const T* q;
        SpatialTransform<T>* xup_data;
        SE3<T>* pose_data;
        SE3<T>* frame_pose_data;

        ARTICULUS_HD int body_count() const { return model.njoints; }
        ARTICULUS_HD int frame_count() const { return model.nframes; }
        ARTICULUS_HD int parent(int body) const { return model.parent[body]; }
        ARTICULUS_HD int frame_parent(int frame) const { return model.frames[frame].parent_body; }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialTransform<T> compose_joint_transform(
            int body) const
        {
            return joint_transform<HasMimic>(model, q, body);
        }

        ARTICULUS_HD SpatialTransform<T>& xup(int body) { return xup_data[body]; }
        ARTICULUS_HD SE3<T>& pose(int body) { return pose_data[body]; }
        ARTICULUS_HD SE3<T>& frame_pose(int frame) { return frame_pose_data[frame]; }

        ARTICULUS_HD const SpatialTransform<T>& frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }
    };

} // namespace articulus::detail
