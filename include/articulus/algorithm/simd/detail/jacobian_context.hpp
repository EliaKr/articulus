#pragma once

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/simd/detail/kinematics.hpp>

namespace articulus::simd::detail
{

    template <class T, int Width, bool HasMimic = false> struct JacobianContext
    {
        static constexpr bool has_mimic = HasMimic;
        using value_type = Pack<T, Width>;
        using scalar_type = T;
        using motion_type = SpatialMotion<value_type>;
        using transform_type = SpatialTransform<value_type>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* q;
        int packed_robot;
        // Where q is: the pack's block (PackBlock::attach sets Width and 0).
        int io_batch_size { workspace.batch_size() };
        int io_base { packed_robot * Width };
        // Where the Jacobian output is: a worker's tile (OutputTile).
        int out_batch_size { workspace.batch_size() };
        int out_base { packed_robot * Width };

        // The pack's robots; the lanes past the batch's end are never written.
        int output_lanes() const
        {
            const int remaining = workspace.batch_size() - packed_robot * Width;
            return remaining < Width ? remaining : Width;
        }

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int velocity_dimension() const { return model.nv(); }
        int parent(int body) const { return model.parent()[body]; }
        int frame_parent(int frame) const { return model.frames()[frame].parent_body; }
        int joint_dimension(int body) const { return workspace.joint_nv_data()[body]; }
        int velocity_index(int body) const { return model.v_index()[body]; }

        ARTICULUS_FORCEINLINE transform_type compose_joint_transform(int body) const
        {
            const int batch_size = io_batch_size;
            const int base = io_base;
            const int qi = model.q_index()[body];
            Pack<T, Width> joint_q[7] { };
            bool mimic_body = false;
            if constexpr (HasMimic) {
                const int source = model.mimic_source()[body];
                if (source >= 0) {
                    mimic_body = true;
                    joint_q[0] = Pack<T, Width>(model.mimic_multiplier()[body])
                            * load_coordinate<T, Width>(
                                q, model.q_index()[source], batch_size, base)
                        + Pack<T, Width>(model.mimic_offset()[body]);
                }
            }
            if (qi >= 0 && !mimic_body) {
                for (int coordinate = 0; coordinate < model.joint_models()[body].nq();
                    ++coordinate) {
                    joint_q[coordinate]
                        = load_coordinate<T, Width>(q, qi + coordinate, batch_size, base);
                }
            }

            const auto& xtree = workspace.Xtree_transform_data()[body];
            const auto& joint_model = model.joint_models()[body];
            // Same fast path as KinematicsContext::compose_joint_transform (see
            // simd/detail/kinematics_context.hpp): avoid the out-of-line std::visit call for the
            // common URDF joint cases.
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

        transform_type& xup(int body)
        {
            return workspace.Xup_data()[workspace.body_index(body, packed_robot)];
        }

        typename Workspace<T, Width>::packed_pose_type& pose(int body)
        {
            return workspace.pose_data()[workspace.body_index(body, packed_robot)];
        }

        const typename Workspace<T, Width>::packed_pose_type& pose(int body) const
        {
            return workspace.pose_data()[workspace.body_index(body, packed_robot)];
        }

        transform_type frame_transform(int frame) const
        {
            return transform_type::from_pose(workspace.frame_transform_data()[frame]);
        }

        bool has_jacobians() const { return workspace.has_jacobians(); }

        motion_type& joint_jacobian(int body, int column)
        {
            return workspace
                .joint_jacobian_data()[workspace.joint_jacobian_index(body, column, packed_robot)];
        }

        motion_type joint_jacobian(int body, int column) const
        {
            return workspace
                .joint_jacobian_data()[workspace.joint_jacobian_index(body, column, packed_robot)];
        }

        motion_type joint_subspace(int body, int column) const
        {
            return workspace.joint_subspace_data(body)[column];
        }

        void clear_jacobian_column(T* output, int column) const
        {
            const int batch_size = out_batch_size;
            const int base = out_base;
            const int lanes = output_lanes();
            const std::size_t output_index
                = static_cast<std::size_t>(6 * column) * batch_size + base;
            for (int row = 0; row < 6; ++row) {
                store_lanes<T, Width>(value_type { }, output,
                    output_index + static_cast<std::size_t>(row) * batch_size, lanes);
            }
        }

        // Mimic hooks (see core/jacobian.hpp): a mimic body's column, scaled by its multiplier,
        // adds to its source's column.
        int mimic_count() const { return model.num_mimic_joints(); }
        bool body_is_mimic(int body) const { return model.mimic_source()[body] >= 0; }

        int mimic_source_velocity_index(int body) const
        {
            return model.v_index()[model.mimic_source()[body]];
        }

        value_type mimic_multiplier(int body) const
        {
            return value_type(model.mimic_multiplier()[body]);
        }

        void add_jacobian(T* output, int column, const motion_type& value) const
        {
            const int batch_size = out_batch_size;
            const int base = out_base;
            const int lanes = output_lanes();
            const std::size_t output_index
                = static_cast<std::size_t>(6 * column) * batch_size + base;
            const value_type rows[6] { value.angular.x, value.angular.y, value.angular.z,
                value.linear.x, value.linear.y, value.linear.z };
            for (int row = 0; row < 6; ++row) {
                const std::size_t index = output_index + static_cast<std::size_t>(row) * batch_size;
                store_lanes<T, Width>(
                    load_lanes<T, Width>(output, index, lanes) + rows[row], output, index, lanes);
            }
        }

        void store_jacobian(T* output, int column, const motion_type& value) const
        {
            const int batch_size = out_batch_size;
            const int base = out_base;
            const int lanes = output_lanes();
            const std::size_t output_index
                = static_cast<std::size_t>(6 * column) * batch_size + base;
            const value_type rows[6] { value.angular.x, value.angular.y, value.angular.z,
                value.linear.x, value.linear.y, value.linear.z };
            for (int row = 0; row < 6; ++row) {
                store_lanes<T, Width>(rows[row], output,
                    output_index + static_cast<std::size_t>(row) * batch_size, lanes);
            }
        }
    };

} // namespace articulus::simd::detail
