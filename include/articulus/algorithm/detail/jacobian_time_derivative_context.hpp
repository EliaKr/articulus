#pragma once

#include <articulus/algorithm/detail/core/jacobian_time_derivative.hpp>
#include <articulus/algorithm/detail/jacobian_context.hpp>

namespace articulus::detail
{

    // Scalar context of the Jacobian time derivatives: the Jacobian context plus the cached
    // body-local velocities.
    template <class T, bool HasMimic = false>
    struct JacobianDerivativeContext : JacobianContext<T, HasMimic>
    {
        using base = JacobianContext<T, HasMimic>;

        const SpatialMotion<T>* v_data;
        SpatialMotion<T>* rate_data;
        bool cached_rates;

        JacobianDerivativeContext(const ModelView<T>& model, const T* q, SpatialTransform<T>* xup,
            SE3<T>* pose, SpatialMotion<T>* joint_jacobian, bool cached_jacobians,
            const SpatialMotion<T>* v, SpatialMotion<T>* joint_rates, bool cached_joint_rates) :
            base { model, q, xup, pose, joint_jacobian, cached_jacobians },
            v_data(v),
            rate_data(joint_rates),
            cached_rates(cached_joint_rates)
        {
        }

        ARTICULUS_HD bool has_jacobian_rates() const { return cached_rates; }

        ARTICULUS_HD SpatialMotion<T>& joint_jacobian_rate(int body, int column)
        {
            return rate_data[body * 6 + column];
        }

        ARTICULUS_HD SpatialMotion<T> joint_jacobian_rate(int body, int column) const
        {
            return rate_data[body * 6 + column];
        }

        ARTICULUS_HD SpatialMotion<T> velocity(int body) const { return v_data[body]; }
    };

} // namespace articulus::detail
