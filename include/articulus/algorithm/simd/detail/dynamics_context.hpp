#pragma once

#include <articulus/algorithm/simd/detail/dynamics.hpp>

#include <limits>

namespace articulus::simd::detail
{

    template <class T, int Width> struct DynamicsContext
    {
        using value_type = Pack<T, Width>;
        using scalar_type = T;
        using motion_type = SpatialMotion<value_type>;
        using transform_type = SpatialTransform<value_type>;

        const Model<T>& model;
        Workspace<T, Width>& workspace;
        const T* v_input;
        const T* a_input;
        int packed_robot;
        const SpatialForce<T>* external_forces;
        T* tau_output;
        const T* tau_input;
        T* acceleration_output;
        // Lanes whose joint-space inertia was not clearly positive (ABA only).
        Mask<T, Width> aba_failed { };

        int body_count() const { return model.num_bodies(); }
        int frame_count() const { return model.num_frames(); }
        int velocity_dimension() const { return model.nv(); }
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

        SpatialMatrix6<value_type> inertia_matrix(int body) const
        {
            return workspace.inertia_data()[body];
        }

        SpatialMatrix6<value_type>& articulated_inertia(int body)
        {
            return workspace.articulated_inertia_data()[workspace.body_index(body, packed_robot)];
        }

        void set_articulated_inertia(int body, const SpatialMatrix6<value_type>& value)
        {
            articulated_inertia(body) = value;
        }

        SpatialInertia<value_type>& crba_composite_inertia(int body)
        {
            return workspace.crba_composite_inertia(body, packed_robot);
        }

        void set_crba_composite_inertia(int body, const SpatialInertia<value_type>& value)
        {
            crba_composite_inertia(body) = value;
        }

        SpatialForce<value_type>& articulated_bias(int body)
        {
            return workspace.articulated_bias_data()[workspace.body_index(body, packed_robot)];
        }

        void set_articulated_bias(int body, const SpatialForce<value_type>& value)
        {
            articulated_bias(body) = value;
        }

        SpatialForce<value_type>& articulated_U(int body, int column)
        {
            return workspace
                .articulated_U_data()[workspace.articulated_U_index(body, column, packed_robot)];
        }

        void set_articulated_U(int body, int column, const SpatialForce<value_type>& value)
        {
            articulated_U(body, column) = value;
        }

        value_type articulated_u(int body, int column) const
        {
            return workspace
                .articulated_u_data()[workspace.articulated_U_index(body, column, packed_robot)];
        }

        void set_articulated_u(int body, int column, value_type value)
        {
            workspace
                .articulated_u_data()[workspace.articulated_U_index(body, column, packed_robot)]
                = value;
        }

        value_type articulated_D_factor(int body, int row, int column) const
        {
            return workspace.articulated_D_factor_data()[workspace.articulated_D_index(
                body, row, column, packed_robot)];
        }

        void set_articulated_D_factor(int body, int row, int column, value_type value)
        {
            workspace.articulated_D_factor_data()[workspace.articulated_D_index(
                body, row, column, packed_robot)] = value;
        }

        value_type articulated_D_inverse_scalar(int body) const
        {
            return workspace
                .articulated_D_inverse_scalar_data()[workspace.body_index(body, packed_robot)];
        }

        void set_articulated_D_inverse_scalar(int body, value_type value)
        {
            workspace.articulated_D_inverse_scalar_data()[workspace.body_index(body, packed_robot)]
                = value;
        }

        int joint_dimension(int body) const { return workspace.joint_nv_data()[body]; }
        int velocity_index(int body) const { return model.v_index()[body]; }

        // See the scalar context: the parent's own v_index/dimension,
        // indexed by the child body, for CRBA's ancestor walk.
        int parent_v_index(int body) const { return model.parent_v_index()[body]; }
        int parent_dimension(int body) const { return model.parent_dimension()[body]; }

        int ancestor_column_begin(int body) const { return model.ancestor_column_offset()[body]; }
        int ancestor_column_end(int body) const { return model.ancestor_column_offset()[body + 1]; }
        int ancestor_column(int index) const { return model.ancestor_columns()[index]; }

        transform_type& minv_world_transform(int body)
        {
            return workspace.world_transform(body, packed_robot);
        }

        motion_type& world_subspace(int velocity_index)
        {
            return workspace.world_subspace(velocity_index, packed_robot);
        }

        // CRBA's dense mass-matrix output. Row-major per robot (matching the
        // scalar backend), entry-major with a batch-fastest dimension across
        // robots: M[(row * nv + column) * batch_size + environment].
        void clear_mass_matrix(T* M) const
        {
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const int nv = model.nv();
            for (int entry = 0; entry < nv * nv; ++entry) {
                for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                    M[static_cast<std::size_t>(entry) * batch_size + base + lane] = T(0);
                }
            }
        }

        void store_mass_matrix_entry(T* M, int row, int column, value_type value) const
        {
            const int batch_size = workspace.batch_size();
            const int base = packed_robot * Width;
            const int nv = model.nv();
            const std::size_t index
                = static_cast<std::size_t>(row * nv + column) * batch_size + base;
            for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
                M[index + lane] = value.lane(lane);
            }
        }

        value_type tau(int body, int column) const
        {
            const int vi = model.v_index()[body];
            return vi >= 0 ? load_coordinate<T, Width>(tau_input, vi + column,
                                 workspace.batch_size(), packed_robot * Width)
                           : value_type { };
        }

        void store_acceleration(int body, int column, value_type value)
        {
            const int vi = model.v_index()[body];
            if (vi >= 0) {
                store_coordinate<T, Width>(value, acceleration_output, vi + column,
                    workspace.batch_size(), packed_robot * Width);
            }
        }

        void reset_aba_joint(int body)
        {
            const int dimension = joint_dimension(body);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < dimension; ++column) {
                    set_articulated_D_factor(body, row, column, value_type { });
                }
                set_articulated_U(body, row, SpatialForce<value_type> { });
                set_articulated_u(body, row, value_type { });
            }
            set_articulated_D_inverse_scalar(body, value_type { });
        }

        // The tolerance is a per-body, subtree-scaled scalar computed by
        // Model and shared by every lane. A lane that is not clearly positive
        // (including NaN) is recorded in aba_failed. Lanes are independent
        // robots, so the pass keeps going (returns true) and the healthy lanes
        // finish; finish_aba() then poisons the failed lanes.
        bool valid_joint_inertia(int body, value_type value)
        {
            // Failures are rare, so the common case is one compare-and-test and
            // one predictable branch; the running mask is only built on failure.
            const value_type tolerance(model.joint_inertia_tolerance()[body]);
            if (any_not_greater(value, tolerance)) {
                aba_failed = aba_failed || !(value > tolerance);
            }
            return true;
        }

        bool factor_joint_matrix(
            int body, const value_type* matrix, int dimension, value_type* factor)
        {
            articulus::simd::detail::factor_joint_matrix<T, Width>(
                model.joint_inertia_tolerance()[body], matrix, dimension, factor, aba_failed);
            return true;
        }

        // Never reached: the checks above never stop the pass.
        void handle_aba_failure(int) const { }

        // Overwrite every generalized acceleration of each failed lane with NaN,
        // so a robot's output is either fully valid or entirely NaN. Only
        // lanes that failed are changed, and nothing runs when none failed.
        void finish_aba()
        {
            if (!any_mask(aba_failed)) {
                return;
            }
            const value_type nan(std::numeric_limits<T>::quiet_NaN());
            const int base = packed_robot * Width;
            for (int dof = 0; dof < model.nv(); ++dof) {
                const value_type value = load_coordinate<T, Width>(
                    acceleration_output, dof, workspace.batch_size(), base);
                store_coordinate<T, Width>(select(aba_failed, nan, value), acceleration_output, dof,
                    workspace.batch_size(), base);
            }
        }

        motion_type joint_subspace(int body, int column) const
        {
            return workspace.joint_subspace_data(body)[column];
        }

        SubspaceKind subspace_kind(int body, int column) const
        {
            return model.joint_subspace_kind()[static_cast<std::size_t>(body) * 6 + column];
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
