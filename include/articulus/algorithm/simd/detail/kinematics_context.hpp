#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/simd/detail/kinematics.hpp>

namespace articulus::simd::detail
{

    template <class T, int Width> struct KinematicsContext
    {
        using value_type = Pack<T, Width>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* q;
        int packed_robot;

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int parent(int body) const { return model.parent()[body]; }
        int frame_parent(int frame) const { return model.frames()[frame].parent_body; }

        ARTICULUS_FORCEINLINE SpatialTransform<Pack<T, Width>> compose_joint_transform(
            int body) const
        {
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const int qi = model.q_index()[body];
            const auto& xtree = workspace.Xtree_transform_data()[body];
            if (qi < 0) {
                return xtree;
            }

            Pack<T, Width> joint_q[7] { };
            for (int coordinate = 0; coordinate < model.joint_models()[body].nq(); ++coordinate) {
                joint_q[coordinate]
                    = load_coordinate<T, Width>(q, qi + coordinate, batch_size, base);
            }

            const auto& joint_model = model.joint_models()[body];
            if (std::holds_alternative<RevoluteJoint<T>>(joint_model.model)) {
                return packed_joint_xup<T, Width>(
                    std::get<RevoluteJoint<T>>(joint_model.model), xtree, joint_q);
            }
            if (std::holds_alternative<ContinuousRotationJoint<T>>(joint_model.model)) {
                return packed_joint_xup<T, Width>(
                    std::get<ContinuousRotationJoint<T>>(joint_model.model), xtree, joint_q);
            }
            if (std::holds_alternative<PrismaticJoint<T>>(joint_model.model)) {
                return packed_joint_xup<T, Width>(
                    std::get<PrismaticJoint<T>>(joint_model.model), xtree, joint_q);
            }
            return std::visit(
                [&](const auto& joint) {
                    return packed_joint_xup<T, Width>(joint, xtree, joint_q);
                },
                joint_model.model);
        }

        SpatialTransform<Pack<T, Width>>& xup(int body)
        {
            return workspace.Xup_data()[workspace.body_index(body, packed_robot)];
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
