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
        int io_batch_size { workspace.batch_size() };
        int io_base { packed_robot * Width };

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int parent(int body) const { return model.parent()[body]; }
        int frame_parent(int frame) const { return model.frames()[frame].parent_body; }

        ARTICULUS_FORCEINLINE SpatialTransform<Pack<T, Width>> compose_joint_transform(
            int body) const
        {
            const int batch_size = io_batch_size;
            const int base = io_base;
            const int qi = model.q_index()[body];
            const auto& xtree = workspace.Xtree_transform_data()[body];
            if constexpr (HasMimic) {
                const int source = model.mimic_source()[body];
                if (source >= 0) {
                    Pack<T, Width> mimic_q[7] { };
                    mimic_q[0] = Pack<T, Width>(model.mimic_multiplier()[body])
                            * load_coordinate<T, Width>(
                                q, model.q_index()[source], batch_size, base)
                        + Pack<T, Width>(model.mimic_offset()[body]);
                    return joint_xup(body, xtree, mimic_q);
                }
            }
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

        // The joint's Xup for coordinates `joint_q` (mimic bodies only).
        SpatialTransform<Pack<T, Width>> joint_xup(int body,
            const SpatialTransform<Pack<T, Width>>& xtree, const Pack<T, Width>* joint_q) const
        {
            return std::visit(
                [&](const auto& joint) {
                    return packed_joint_xup<T, Width>(joint, xtree, joint_q);
                },
                model.joint_models()[body].model);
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
