#pragma once

#include <articulus/algorithm/detail/core/jacobian_time_derivative.hpp>

#include "jacobian_context.hpp"

namespace articulus::cuda::detail
{

    // Device context of the Jacobian time derivatives: the Jacobian context plus the cached
    // body-local velocities.
    template <class T, bool HasMimic = true>
    struct JacobianDerivativeContext : JacobianContext<T, HasMimic>
    {
        using base = JacobianContext<T, HasMimic>;

        __device__ JacobianDerivativeContext(const ModelView<T>& model_view,
            const BatchWorkspaceView<T>& workspace_view, const T* q_input, int env,
            bool cached_jacobians_input, bool cached_rates_input) :
            base { model_view, workspace_view, q_input, env, cached_jacobians_input },
            cached_rates(cached_rates_input)
        {
        }

        bool cached_rates;

        __device__ bool has_jacobian_rates() const { return cached_rates; }

        __device__ SpatialMotion<T>& joint_jacobian_rate(int body, int column)
        {
            return this->workspace
                .joint_jacobian_rate[(static_cast<std::size_t>(body) * 6 + column)
                        * this->workspace.batch_size
                    + this->environment];
        }

        __device__ SpatialMotion<T> joint_jacobian_rate(int body, int column) const
        {
            return this->workspace
                .joint_jacobian_rate[(static_cast<std::size_t>(body) * 6 + column)
                        * this->workspace.batch_size
                    + this->environment];
        }

        __device__ std::size_t at(int body) const
        {
            return static_cast<std::size_t>(body) * this->workspace.batch_size + this->environment;
        }

        __device__ SpatialMotion<T> velocity(int body) const { return this->workspace.v[at(body)]; }
    };

} // namespace articulus::cuda::detail
