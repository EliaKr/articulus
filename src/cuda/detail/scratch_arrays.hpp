#pragma once

#include <articulus/batch/batch.hpp>

#include <cstddef>

namespace articulus::cuda::detail
{

    // Where a robot's per-body scratch lives (transforms, motions and forces, the articulated-body
    // quantities, the per-body JVP tangents and VJP cotangents): entry i of each array at
    // i * stride + lane. The workspace's own arrays by default (of()); the small-batch kernels
    // point them at their block's shared memory (block_scratch.hpp). The contexts keep these few
    // pointers apart from their BatchWorkspaceView copy so that the compiler still sees shared
    // memory pointers as such (shared loads, not generic ones).
    template <class T> struct ScratchArrays
    {
        SpatialTransform<T>* Xup { };
        SpatialMotion<T>* v { };
        SpatialMotion<T>* a { };
        SpatialMotion<T>* c { };
        SpatialForce<T>* f { };
        SpatialMatrix6<T>* articulated_inertia { };
        SpatialForce<T>* articulated_bias { };
        SpatialForce<T>* articulated_U { };
        T* articulated_u { };
        T* articulated_D_factor { };
        T* articulated_D_inverse_scalar { };
        SpatialMotion<T>* jvp_tangent_velocity { };
        SpatialMotion<T>* jvp_tangent_acceleration { };
        SpatialForce<T>* jvp_tangent_force { };
        SpatialMotion<T>* vjp_force_cotangent { };
        SpatialForce<T>* vjp_velocity_cotangent { };
        SpatialForce<T>* vjp_acceleration_cotangent { };
        int stride { };
        int lane { };

        __host__ __device__ static ScratchArrays of(
            const BatchWorkspaceView<T>& workspace, int environment)
        {
            return { workspace.Xup, workspace.v, workspace.a, workspace.c, workspace.f,
                workspace.articulated_inertia, workspace.articulated_bias, workspace.articulated_U,
                workspace.articulated_u, workspace.articulated_D_factor,
                workspace.articulated_D_inverse_scalar, workspace.jvp_tangent_velocity,
                workspace.jvp_tangent_acceleration, workspace.jvp_tangent_force,
                workspace.vjp_force_cotangent, workspace.vjp_velocity_cotangent,
                workspace.vjp_acceleration_cotangent, workspace.batch_size, environment };
        }

        __device__ std::size_t index(std::size_t entry) const
        {
            return entry * static_cast<std::size_t>(stride) + lane;
        }
    };

    // The scratch member of a context that keeps no copy of these pointers and reads the
    // workspace's arrays through its BatchWorkspaceView (contexts' WorkspaceScratch).
    template <class T> struct NoScratchArrays
    {
        __host__ __device__ static NoScratchArrays of(const BatchWorkspaceView<T>&, int)
        {
            return { };
        }
    };

} // namespace articulus::cuda::detail
