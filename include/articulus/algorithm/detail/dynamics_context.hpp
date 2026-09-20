#pragma once

#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/workspace.hpp>

namespace articulus::detail
{

    template <class T> struct DynamicsContext
    {
        using value_type = T;

        ModelView<T> model;
        const T* v_input;
        const T* a_input;
        SpatialTransform<T>* xup_data;
        SpatialMotion<T>* velocity_data;
        SpatialMotion<T>* acceleration_data;
        SpatialMotion<T>* c_data;
        SpatialMotion<T>* frame_velocity_data;
        SpatialMotion<T>* frame_acceleration_data;
        SpatialForce<T>* force_data;
        const SpatialForce<T>* external_forces;
        T* tau_output;

        ARTICULUS_HD int body_count() const { return model.njoints; }
        ARTICULUS_HD int frame_count() const { return model.nframes; }
        ARTICULUS_HD int parent(int body) const { return model.parent[body]; }
        ARTICULUS_HD int frame_parent(int frame) const { return model.frames[frame].parent_body; }

        ARTICULUS_HD SpatialTransform<T>& xup(int body) { return xup_data[body]; }
        ARTICULUS_HD SpatialMotion<T>& velocity(int body) { return velocity_data[body]; }
        ARTICULUS_HD SpatialMotion<T>& acceleration(int body) { return acceleration_data[body]; }
        ARTICULUS_HD SpatialMotion<T>& c(int body) { return c_data[body]; }
        ARTICULUS_HD SpatialForce<T>& force(int body) { return force_data[body]; }

        ARTICULUS_HD SpatialInertia<T> inertia(int body) const { return model.inertia[body]; }

        ARTICULUS_HD int joint_dimension(int body) const { return model.joint_nv[body]; }
        ARTICULUS_HD int velocity_index(int body) const { return model.v_index[body]; }

        ARTICULUS_HD SpatialMotion<T> joint_subspace(int body, int column) const
        {
            return model.joint_subspaces[body * 6 + column];
        }

        ARTICULUS_HD SpatialMotion<T> joint_motion(int body, const T* input) const
        {
            SpatialMotion<T> result;
            const int vi = model.v_index[body];
            if (vi >= 0) {
                const SpatialMotion<T>* subspaces = model.joint_subspaces + body * 6;
                for (int column = 0; column < model.joint_nv[body]; ++column) {
                    result += subspaces[column] * input[vi + column];
                }
            }
            return result;
        }

        ARTICULUS_HD SpatialMotion<T> joint_velocity(int body) const
        {
            return joint_motion(body, v_input);
        }

        ARTICULUS_HD SpatialMotion<T> joint_acceleration(int body) const
        {
            return joint_motion(body, a_input);
        }

        ARTICULUS_HD SpatialForce<T> external_force(int body) const
        {
            return external_forces != nullptr ? external_forces[body] : SpatialForce<T> { };
        }

        ARTICULUS_HD void store_torque(int body, int column, T value)
        {
            tau_output[model.v_index[body] + column] = value;
        }

        ARTICULUS_HD SpatialTransform<T> frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }

        ARTICULUS_HD SpatialMotion<T>& frame_velocity(int frame)
        {
            return frame_velocity_data[frame];
        }

        ARTICULUS_HD SpatialMotion<T>& frame_acceleration(int frame)
        {
            return frame_acceleration_data[frame];
        }
    };

} // namespace articulus::detail
