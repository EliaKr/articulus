#pragma once

#include <articulus/algorithm/detail/core/kinematics.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/detail/exec.hpp>

#include "dynamics_context.hpp"
#include "kinematics_context.hpp"

namespace articulus::cuda::detail
{

    // Recompute what the batch does not already hold: poses, then velocities, then
    // accelerations (each pass reads the previous one's cached result). HasMimic selects
    // whether mimic-joint resolution is compiled in, same as the other kernel families.
    template <class T, bool HasMimic, class Exec = articulus::detail::SerialExec>
    __device__ void prepare_motion_state(const ModelView<T>& model,
        BatchWorkspaceView<T>& workspace, const T* q, const T* v, const T* a, int env, bool poses,
        bool velocities, bool accelerations, const Exec& exec = { })
    {
        if (poses) {
            KinematicsContext<T, HasMimic> context { model, workspace, q, env };
            articulus::detail::algorithm_core::forward_kinematics(context, exec);
        }
        if (velocities || accelerations) {
            DynamicsContext<T, HasMimic> motion { model, workspace, v, a, env };
            if (velocities) {
                articulus::detail::algorithm_core::forward_velocities(motion, exec);
            }
            if (accelerations) {
                articulus::detail::algorithm_core::forward_accelerations(
                    motion, SpatialMotion<T> { }, exec);
            }
        }
    }

} // namespace articulus::cuda::detail
