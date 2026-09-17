#pragma once

#include <articulus/model/model.hpp>

namespace articulus::cuda::detail
{

    template <class T>
    __device__ SpatialMotion<T> joint_motion(
        const ModelView<T>& model, int joint, const T* coordinates)
    {
        SpatialMotion<T> result;
        const SpatialMotion<T>* subspaces = model.joint_subspaces + joint * 6;
        for (int column = 0; column < model.joint_nv[joint]; ++column) {
            result += subspaces[column] * coordinates[column];
        }
        return result;
    }

} // namespace articulus::cuda::detail
