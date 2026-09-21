#pragma once

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/simd/detail/kinematics.hpp>

namespace articulus::simd::detail
{

    template <class T, int Width> struct JacobianContext
    {
        using value_type = Pack<T, Width>;
        using scalar_type = T;
        using motion_type = SpatialMotion<value_type>;
        using transform_type = SpatialTransform<value_type>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* q;
        int packed_robot;

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int velocity_dimension() const { return model.nv(); }
        int parent(int body) const { return model.parent()[body]; }
        int frame_parent(int frame) const { return model.frames()[frame].parent_body; }
        int joint_dimension(int body) const { return workspace.joint_nv_data()[body]; }
        int velocity_index(int body) const { return model.v_index()[body]; }

        transform_type compose_joint_transform(int body) const
        {
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const int qi = model.q_index()[body];
            Pack<T, Width> joint_q[7] { };
            if (qi >= 0) {
                for (int coordinate = 0; coordinate < model.joint_models()[body].nq();
                    ++coordinate) {
                    joint_q[coordinate]
                        = load_coordinate<T, Width>(q, qi + coordinate, batch_size, base);
                }
            }

            const auto joint_pose = std::visit(
                [&](const auto& joint) { return packed_joint_pose<T, Width>(joint, joint_q); },
                model.joint_models()[body].model);
            return transform_type::compose(workspace.Xtree_transform_data()[body], joint_pose);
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
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const std::size_t output_index
                = static_cast<std::size_t>(6 * column) * batch_size + base;
            for (int row = 0; row < 6; ++row) {
                for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                    output[output_index + static_cast<std::size_t>(row) * batch_size + lane] = T(0);
                }
            }
        }

        void store_jacobian(T* output, int column, const motion_type& value) const
        {
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const std::size_t output_index
                = static_cast<std::size_t>(6 * column) * batch_size + base;
            for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                output[output_index + 0 * batch_size + lane] = value.angular.x.lane(lane);
                output[output_index + 1 * batch_size + lane] = value.angular.y.lane(lane);
                output[output_index + 2 * batch_size + lane] = value.angular.z.lane(lane);
                output[output_index + 3 * batch_size + lane] = value.linear.x.lane(lane);
                output[output_index + 4 * batch_size + lane] = value.linear.y.lane(lane);
                output[output_index + 5 * batch_size + lane] = value.linear.z.lane(lane);
            }
        }
    };

} // namespace articulus::simd::detail
