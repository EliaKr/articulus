#pragma once

#include <articulus/model/model.hpp>

#include <cstddef>

namespace articulus::cuda::detail
{

    // A body's Xup, Xtree g(q), for robot `environment` of a robot-major q, at the body's own
    // coordinates or (for a mimic body) the implied one.
    template <bool HasMimic, class T>
    __device__ __forceinline__ SpatialTransform<T> joint_transform(
        const ModelView<T>& model, const T* q, int environment, int body)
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

} // namespace articulus::cuda::detail
