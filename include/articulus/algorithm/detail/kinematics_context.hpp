#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/workspace.hpp>

namespace articulus::detail
{

    template <class T> struct KinematicsContext
    {
        using value_type = T;

        ModelView<T> model;
        const T* q;
        SpatialTransform<T>* xup_data;
        SE3<T>* pose_data;
        SE3<T>* frame_pose_data;

        ARTICULUS_HD int body_count() const { return model.njoints; }
        ARTICULUS_HD int frame_count() const { return model.nframes; }
        ARTICULUS_HD int parent(int body) const { return model.parent[body]; }
        ARTICULUS_HD int frame_parent(int frame) const { return model.frames[frame].parent_body; }

        ARTICULUS_HD SpatialTransform<T> compose_joint_transform(int body) const
        {
            const int qi = model.q_index[body];
            const SE3<T> motion
                = qi >= 0 ? model.joint_models[body].pose(q + qi) : SE3<T>::identity();
            return SpatialTransform<T>::compose(model.Xtree[body], motion);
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
