#pragma once

#include <articulus/algorithm/simd/detail/dynamics.hpp>

namespace articulus::simd::detail
{

    template <class T, int Width> struct DynamicsContext
    {
        using value_type = Pack<T, Width>;
        using motion_type = SpatialMotion<value_type>;
        using transform_type = SpatialTransform<value_type>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* v_input;
        const T* a_input;
        int packed_robot;
        const SpatialForce<T>* external_forces;
        T* tau_output;

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int parent(int body) const { return model.parent()[body]; }
        int frame_parent(int frame) const { return model.frames()[frame].parent_body; }

        transform_type& xup(int body)
        {
            return workspace.Xup_data()[workspace.body_index(body, packed_robot)];
        }

        motion_type& velocity(int body)
        {
            return workspace.v_data()[workspace.body_index(body, packed_robot)];
        }

        motion_type& acceleration(int body)
        {
            return workspace.a_data()[workspace.body_index(body, packed_robot)];
        }

        motion_type& c(int body)
        {
            return workspace.c_data()[workspace.body_index(body, packed_robot)];
        }

        SpatialForce<value_type>& force(int body)
        {
            return workspace.f_data()[workspace.body_index(body, packed_robot)];
        }

        SpatialInertia<value_type> inertia(int body) const
        {
            return workspace.spatial_inertia_data()[body];
        }

        int joint_dimension(int body) const { return workspace.joint_nv_data()[body]; }
        int velocity_index(int body) const { return model.v_index()[body]; }

        motion_type joint_subspace(int body, int column) const
        {
            return workspace.joint_subspace_data(body)[column];
        }

        motion_type joint_motion(int body, const T* input) const
        {
            const int vi = model.v_index()[body];
            Pack<T, Width> coordinates[6] { };
            if (vi >= 0) {
                for (int column = 0; column < workspace.joint_nv_data()[body]; ++column) {
                    coordinates[column] = load_coordinate<T, Width>(
                        input, vi + column, workspace.batch_size(), packed_robot * Width);
                }
            }
            return packed_joint_motion<T, Width>(
                workspace.joint_subspace_data(body), coordinates, workspace.joint_nv_data()[body]);
        }

        motion_type joint_velocity(int body) const { return joint_motion(body, v_input); }
        motion_type joint_acceleration(int body) const { return joint_motion(body, a_input); }

        SpatialForce<value_type> external_force(int body) const
        {
            return external_forces == nullptr ? SpatialForce<value_type> { }
                                              : load_external_force<T, Width>(external_forces, body,
                                                    workspace.batch_size(), packed_robot * Width);
        }

        void store_torque(int body, int column, value_type value)
        {
            store_coordinate<T, Width>(value, tau_output, model.v_index()[body] + column,
                workspace.batch_size(), packed_robot * Width);
        }

        transform_type frame_transform(int frame) const
        {
            return transform_type::from_pose(workspace.frame_transform_data()[frame]);
        }

        motion_type& frame_velocity(int frame)
        {
            return workspace.frame_v_data()[workspace.frame_index(frame, packed_robot)];
        }

        motion_type& frame_acceleration(int frame)
        {
            return workspace.frame_a_data()[workspace.frame_index(frame, packed_robot)];
        }
    };

} // namespace articulus::simd::detail
