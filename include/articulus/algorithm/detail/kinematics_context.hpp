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
            if constexpr (HasMimic) {
                if (is_mimic(model, body)) {
                    T mimic_q[7] { };
                    mimic_q[0] = mimic_position(model, body, q);
                    return model.joint_models[body].compose_transform(model.Xtree[body], mimic_q);
                }
            }
            const int qi = model.q_index[body];
            if (qi < 0) {
                return model.Xtree[body];
            }

            // The model topology is fixed for the lifetime of the context.
            // Avoid the out-of-line std::visit call for the common URDF joint
            // cases, but keep the general visitor for less common joints so
            // their code does not inflate this hot loop's instruction footprint.
            const auto& joint_model = model.joint_models[body];
            const T* joint_q = q + qi;
            if (std::holds_alternative<RevoluteJoint<T>>(joint_model.model)) {
                return std::get<RevoluteJoint<T>>(joint_model.model)
                    .compose(model.Xtree[body], joint_q);
            }
            if (std::holds_alternative<ContinuousRotationJoint<T>>(joint_model.model)) {
                return std::get<ContinuousRotationJoint<T>>(joint_model.model)
                    .compose(model.Xtree[body], joint_q);
            }
            if (std::holds_alternative<PrismaticJoint<T>>(joint_model.model)) {
                return SpatialTransform<T>::compose_joint(model.Xtree[body],
                    std::get<PrismaticJoint<T>>(joint_model.model).pose(joint_q));
            }
            return joint_model.compose_transform(model.Xtree[body], joint_q);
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
