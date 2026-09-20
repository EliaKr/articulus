#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/batch/batch.hpp>

namespace articulus::cuda::detail
{

    template <class T> struct DynamicsContext
    {
        using value_type = T;

        ModelView<T> model;
        BatchWorkspaceView<T> workspace;
        const T* v_input;
        const T* a_input;
        int environment;
        const SpatialForce<T>* external_forces;
        T* tau_output;

        __device__ int body_count() const { return model.njoints; }
        __device__ int frame_count() const { return model.nframes; }
        __device__ int parent(int body) const { return model.parent[body]; }
        __device__ int frame_parent(int frame) const { return model.frames[frame].parent_body; }

        __device__ SpatialTransform<T>& xup(int body)
        {
            return workspace
                .Xup[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SpatialMotion<T>& velocity(int body)
        {
            return workspace.v[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SpatialMotion<T>& acceleration(int body)
        {
            return workspace.a[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SpatialMotion<T>& c(int body)
        {
            return workspace.c[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SpatialForce<T>& force(int body)
        {
            return workspace.f[static_cast<std::size_t>(body) * workspace.batch_size + environment];
        }

        __device__ SpatialInertia<T> inertia(int body) const { return model.inertia[body]; }

        __device__ int joint_dimension(int body) const { return model.joint_nv[body]; }
        __device__ int velocity_index(int body) const { return model.v_index[body]; }

        __device__ SpatialMotion<T> joint_subspace(int body, int column) const
        {
            return model.joint_subspaces[body * 6 + column];
        }

        __device__ SpatialMotion<T> joint_motion(int body, const T* input) const
        {
            SpatialMotion<T> result;
            const int vi = model.v_index[body];
            if (vi >= 0) {
                const SpatialMotion<T>* subspaces = model.joint_subspaces + body * 6;
                for (int column = 0; column < model.joint_nv[body]; ++column) {
                    result += subspaces[column]
                        * input[(vi + column) * workspace.batch_size + environment];
                }
            }
            return result;
        }

        __device__ SpatialMotion<T> joint_velocity(int body) const
        {
            return joint_motion(body, v_input);
        }

        __device__ SpatialMotion<T> joint_acceleration(int body) const
        {
            return joint_motion(body, a_input);
        }

        __device__ SpatialForce<T> external_force(int body) const
        {
            return external_forces != nullptr
                ? external_forces[static_cast<std::size_t>(body) * workspace.batch_size
                      + environment]
                : SpatialForce<T> { };
        }

        __device__ void store_torque(int body, int column, T value)
        {
            tau_output[(model.v_index[body] + column) * workspace.batch_size + environment] = value;
        }

        __device__ SpatialTransform<T> frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }

        __device__ SpatialMotion<T>& frame_velocity(int frame)
        {
            return workspace
                .frame_v[static_cast<std::size_t>(frame) * workspace.batch_size + environment];
        }

        __device__ SpatialMotion<T>& frame_acceleration(int frame)
        {
            return workspace
                .frame_a[static_cast<std::size_t>(frame) * workspace.batch_size + environment];
        }
    };

} // namespace articulus::cuda::detail
