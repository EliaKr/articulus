#pragma once

#include <articulus/algorithm/detail/core/jacobian.hpp>
#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/detail/mimic.hpp>
#include <articulus/algorithm/workspace.hpp>

namespace articulus::detail
{

    template <class T, bool HasMimic = false> struct JacobianContext
    {
        static constexpr bool has_mimic = HasMimic;
        using value_type = T;
        using scalar_type = T;
        using motion_type = SpatialMotion<T>;

        const ModelView<T>& model;
        const T* q;
        SpatialTransform<T>* xup_data;
        SE3<T>* pose_data;
        SpatialMotion<T>* joint_jacobian_data;
        bool cached_jacobians;

        ARTICULUS_HD int body_count() const { return model.njoints; }
        ARTICULUS_HD int frame_count() const { return model.nframes; }
        ARTICULUS_HD int velocity_dimension() const { return model.nv; }
        ARTICULUS_HD int parent(int body) const { return model.parent[body]; }
        ARTICULUS_HD int frame_parent(int frame) const { return model.frames[frame].parent_body; }
        ARTICULUS_HD int joint_dimension(int body) const { return model.joint_nv[body]; }
        ARTICULUS_HD int velocity_index(int body) const { return model.v_index[body]; }

        ARTICULUS_HD SpatialTransform<T> compose_joint_transform(int body) const
        {
            if constexpr (HasMimic) {
                if (is_mimic(model, body)) {
                    const T mimic_q = mimic_position(model, body, q);
                    return model.joint_models[body].compose_transform(model.Xtree[body], &mimic_q);
                }
            }
            const int qi = model.q_index[body];
            if (qi < 0) {
                return model.Xtree[body];
            }
            return model.joint_models[body].compose_transform(model.Xtree[body], q + qi);
        }

        ARTICULUS_HD SpatialTransform<T>& xup(int body) { return xup_data[body]; }
        ARTICULUS_HD SE3<T>& pose(int body) { return pose_data[body]; }
        ARTICULUS_HD const SE3<T>& pose(int body) const { return pose_data[body]; }

        ARTICULUS_HD SpatialTransform<T> frame_transform(int frame) const
        {
            return model.frames[frame].Xframe;
        }

        ARTICULUS_HD bool has_jacobians() const { return cached_jacobians; }

        // Mimic hooks: a mimic body's single motion-subspace column is added,
        // scaled by the multiplier, to its independent source's Jacobian column.
        ARTICULUS_HD int mimic_count() const { return model.nmimic; }
        ARTICULUS_HD bool body_is_mimic(int body) const { return is_mimic(model, body); }

        ARTICULUS_HD int mimic_source_velocity_index(int body) const
        {
            return model.v_index[model.mimic_source[body]];
        }

        ARTICULUS_HD T mimic_multiplier(int body) const { return model.mimic_multiplier[body]; }

        ARTICULUS_HD void add_jacobian(T* output, int column, const motion_type& value) const
        {
            T* target = output + 6 * column;
            target[0] += value.angular.x;
            target[1] += value.angular.y;
            target[2] += value.angular.z;
            target[3] += value.linear.x;
            target[4] += value.linear.y;
            target[5] += value.linear.z;
        }

        ARTICULUS_HD motion_type& joint_jacobian(int body, int column)
        {
            return joint_jacobian_data[body * 6 + column];
        }

        ARTICULUS_HD motion_type joint_jacobian(int body, int column) const
        {
            return joint_jacobian_data[body * 6 + column];
        }

        ARTICULUS_HD motion_type joint_subspace(int body, int column) const
        {
            return model.joint_subspaces[body * 6 + column];
        }

        ARTICULUS_HD void clear_jacobian_column(T* output, int column) const
        {
            T* target = output + 6 * column;
            for (int row = 0; row < 6; ++row) {
                target[row] = T(0);
            }
        }

        ARTICULUS_HD void store_jacobian(T* output, int column, const motion_type& value) const
        {
            T* target = output + 6 * column;
            target[0] = value.angular.x;
            target[1] = value.angular.y;
            target[2] = value.angular.z;
            target[3] = value.linear.x;
            target[4] = value.linear.y;
            target[5] = value.linear.z;
        }
    };

} // namespace articulus::detail
