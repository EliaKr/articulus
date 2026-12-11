#pragma once

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda::detail
{

    // HasMimic == false compiles the mimic branches away for kernels that never see a mimic model.
    template <class T, bool HasMimic = false> struct JacobianContext
    {
        static constexpr bool has_mimic = HasMimic;
        using value_type = T;
        using scalar_type = T;
        using motion_type = SpatialMotion<T>;

        ModelView<T> model;
        BatchWorkspaceView<T> workspace;
        const T* q;
        int environment;
        bool cached_jacobians;
        int column_stride { model.nv };

        __device__ int body_count() const { return model.njoints; }
        __device__ int frame_count() const { return model.nframes; }
        __device__ int velocity_dimension() const { return model.nv; }
        __device__ int parent(int body) const { return model.parent[body]; }
        __device__ int frame_parent(int frame) const { return model.frames[frame].parent_body; }
        __device__ int joint_dimension(int body) const { return model.joint_nv[body]; }
        __device__ int velocity_index(int body) const { return model.v_index[body]; }

        __device__ SpatialTransform<T> compose_joint_transform(int body) const
        {
            const int qi = model.q_index[body];
            T joint_q[7] { };
            if constexpr (HasMimic) {
                if (model.nmimic > 0 && model.mimic_source[body] >= 0) {
                    joint_q[0] = model.mimic_multiplier[body]
                            * q[static_cast<std::size_t>(environment) * model.nq
                                + model.q_index[model.mimic_source[body]]]
                        + model.mimic_offset[body];
                    return model.joint_models[body].compose_transform(
                        model.xtree_of(body, environment), joint_q);
                }
            }
            if (qi >= 0) {
                for (int coordinate = 0; coordinate < model.joint_nq[body]; ++coordinate) {
                    joint_q[coordinate]
                        = q[static_cast<std::size_t>(environment) * model.nq + qi + coordinate];
                }
            }
            return model.joint_models[body].compose_transform(
                model.xtree_of(body, environment), joint_q);
        }

        __device__ SpatialTransform<T>& xup(int body)
        {
            return workspace
                .Xup[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SE3<T>& pose(int body)
        {
            return workspace
                .pose[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ const SE3<T>& pose(int body) const
        {
            return workspace
                .pose[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SpatialTransform<T> frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }

        __device__ bool has_jacobians() const { return cached_jacobians; }

        __device__ motion_type& joint_jacobian(int body, int column)
        {
            return workspace
                .joint_jacobian[(static_cast<std::size_t>(body) * 6 + column) * workspace.batch_size
                    + environment];
        }

        __device__ motion_type joint_jacobian(int body, int column) const
        {
            return workspace
                .joint_jacobian[(static_cast<std::size_t>(body) * 6 + column) * workspace.batch_size
                    + environment];
        }

        __device__ motion_type joint_subspace(int body, int column) const
        {
            return model.joint_subspaces[body * 6 + column];
        }

        __device__ void clear_jacobian_column(T* output, int column) const
        {
            // The caller's Jacobians: robot-major, each robot's column-major 6 x column_stride.
            const std::size_t output_index
                = (static_cast<std::size_t>(environment) * column_stride + column) * 6;
            for (int row = 0; row < 6; ++row) {
                output[output_index + static_cast<std::size_t>(row)] = T(0);
            }
        }

        // Mimic hooks (see core/jacobian.hpp): a mimic body's column, scaled by its multiplier,
        // adds to its source's column.
        __device__ bool body_is_mimic(int body) const
        {
            return model.nmimic > 0 && model.mimic_source[body] >= 0;
        }

        __device__ int mimic_source_velocity_index(int body) const
        {
            return model.v_index[model.mimic_source[body]];
        }

        __device__ T mimic_multiplier(int body) const { return model.mimic_multiplier[body]; }

        __device__ void add_jacobian(T* output, int column, const motion_type& value) const
        {
            // The caller's Jacobians: robot-major, each robot's column-major 6 x column_stride.
            const std::size_t output_index
                = (static_cast<std::size_t>(environment) * column_stride + column) * 6;
            output[output_index + 0] += value.angular.x;
            output[output_index + 1] += value.angular.y;
            output[output_index + 2] += value.angular.z;
            output[output_index + 3] += value.linear.x;
            output[output_index + 4] += value.linear.y;
            output[output_index + 5] += value.linear.z;
        }

        __device__ void store_jacobian(T* output, int column, const motion_type& value) const
        {
            // The caller's Jacobians: robot-major, each robot's column-major 6 x column_stride.
            const std::size_t output_index
                = (static_cast<std::size_t>(environment) * column_stride + column) * 6;
            output[output_index + 0] = value.angular.x;
            output[output_index + 1] = value.angular.y;
            output[output_index + 2] = value.angular.z;
            output[output_index + 3] = value.linear.x;
            output[output_index + 4] = value.linear.y;
            output[output_index + 5] = value.linear.z;
        }
    };

} // namespace articulus::cuda::detail
