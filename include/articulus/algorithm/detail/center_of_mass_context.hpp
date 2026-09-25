#pragma once

#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/detail/jacobian_time_derivative_context.hpp>

namespace articulus::detail
{

    // Scalar context of the center-of-mass algorithms: the Jacobian-derivative context plus the
    // cached accelerations, the link masses and the per-body subtree scratch.
    template <class T, bool HasMimic = false>
    struct CenterOfMassContext : JacobianDerivativeContext<T, HasMimic>
    {
        using base = JacobianDerivativeContext<T, HasMimic>;

        const SpatialMotion<T>* a_data;
        T* subtree_mass_data;
        Vec3<T>* subtree_moment_data;
        Vec3<T>* subtree_moment_rate_data;

        CenterOfMassContext(const ModelView<T>& model, const T* q, SpatialTransform<T>* xup,
            SE3<T>* pose, SpatialMotion<T>* joint_jacobian, bool cached_jacobians,
            const SpatialMotion<T>* v, SpatialMotion<T>* joint_rates, bool cached_joint_rates,
            const SpatialMotion<T>* a, T* subtree_mass, Vec3<T>* subtree_moment,
            Vec3<T>* subtree_moment_rate) :
            base { model, q, xup, pose, joint_jacobian, cached_jacobians, v, joint_rates,
                cached_joint_rates },
            a_data(a),
            subtree_mass_data(subtree_mass),
            subtree_moment_data(subtree_moment),
            subtree_moment_rate_data(subtree_moment_rate)
        {
        }

        ARTICULUS_HD T mass(int body) const { return this->model.inertia[body].mass; }
        ARTICULUS_HD Vec3<T> center(int body) const { return this->model.inertia[body].center; }
        ARTICULUS_HD SpatialMotion<T> acceleration(int body) const { return a_data[body]; }
        ARTICULUS_HD T& subtree_mass(int body) { return subtree_mass_data[body]; }
        ARTICULUS_HD Vec3<T>& subtree_moment(int body) { return subtree_moment_data[body]; }
        ARTICULUS_HD Vec3<T>& subtree_moment_rate(int body)
        {
            return subtree_moment_rate_data[body];
        }

        ARTICULUS_HD void clear_com_jacobian(T* output) const
        {
            for (int i = 0; i < 3 * this->model.nv; ++i) {
                output[i] = T(0);
            }
        }

        ARTICULUS_HD void add_com_column(T* output, int column, const Vec3<T>& value) const
        {
            T* target = output + 3 * column;
            target[0] += value.x;
            target[1] += value.y;
            target[2] += value.z;
        }
    };

} // namespace articulus::detail
