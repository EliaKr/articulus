#pragma once

#include <articulus/algorithm/detail/core/center_of_mass.hpp>

#include "jacobian_time_derivative_context.hpp"

namespace articulus::cuda::detail
{

    // Device context of the center-of-mass algorithms: the Jacobian-derivative context plus the
    // cached accelerations, the link masses and the subtree scratch.
    template <class T, bool HasMimic = true>
    struct CenterOfMassContext : JacobianDerivativeContext<T, HasMimic>
    {
        using base = JacobianDerivativeContext<T, HasMimic>;

        __device__ CenterOfMassContext(const ModelView<T>& model_view,
            const BatchWorkspaceView<T>& workspace_view, const T* q_input, int env,
            bool cached_jacobians_input, bool cached_rates_input) :
            base { model_view, workspace_view, q_input, env, cached_jacobians_input,
                cached_rates_input }

        { }

        __device__ T mass(int body) const
        {
            return this->model.compact_inertia[this->model.inertia_index(body, this->environment)]
                .mass;
        }

        __device__ Vec3<T> center(int body) const
        {
            return this->model.compact_inertia[this->model.inertia_index(body, this->environment)]
                .center;
        }

        __device__ SpatialMotion<T> acceleration(int body) const
        {
            return this->workspace.a[this->at(body)];
        }

        __device__ T& subtree_mass(int body)
        {
            return this->workspace.com_subtree_mass[this->at(body)];
        }

        __device__ Vec3<T>& subtree_moment(int body)
        {
            return this->workspace.com_subtree_moment[this->at(body)];
        }

        __device__ Vec3<T>& subtree_moment_rate(int body)
        {
            return this->workspace.com_subtree_moment_rate[this->at(body)];
        }

        __device__ void clear_com_jacobian(T* output) const
        {
            for (int i = 0; i < 3 * this->model.nv; ++i) {
                output[static_cast<std::size_t>(i) * this->workspace.batch_size + this->environment]
                    = T(0);
            }
        }

        __device__ void add_com_column(T* output, int column, const Vec3<T>& value) const
        {
            const std::size_t index
                = static_cast<std::size_t>(3 * column) * this->workspace.batch_size
                + this->environment;
            output[index] += value.x;
            output[index + this->workspace.batch_size] += value.y;
            output[index + 2 * static_cast<std::size_t>(this->workspace.batch_size)] += value.z;
        }
    };

} // namespace articulus::cuda::detail
