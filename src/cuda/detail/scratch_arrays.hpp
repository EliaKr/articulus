#pragma once

#include <articulus/batch/batch.hpp>

#include <cstddef>

namespace articulus::cuda::detail
{

    // Upper-triangle storage of a symmetric 6x6 articulated inertia (21 scalars instead of 36),
    // used in BlockScratch to shrink per-robot shared memory and cut shared loads/stores.
    template <class T> struct SymmetricMatrix6
    {
        T v[21];

        __device__ static SymmetricMatrix6 from_matrix(const SpatialMatrix6<T>& m)
        {
            SymmetricMatrix6 out;
            int k = 0;
#pragma unroll
            for (int r = 0; r < 6; ++r) {
#pragma unroll
                for (int c = r; c < 6; ++c) {
                    out.v[k++] = m(r, c);
                }
            }
            return out;
        }

        __device__ SpatialMatrix6<T> to_matrix() const
        {
            SpatialMatrix6<T> m;
            int k = 0;
#pragma unroll
            for (int r = 0; r < 6; ++r) {
                m(r, r) = v[k++];
#pragma unroll
                for (int c = r + 1; c < 6; ++c) {
                    const T entry = v[k++];
                    m(r, c) = entry;
                    m(c, r) = entry;
                }
            }
            return m;
        }

        __device__ void add_matrix(const SpatialMatrix6<T>& delta)
        {
            int k = 0;
#pragma unroll
            for (int r = 0; r < 6; ++r) {
#pragma unroll
                for (int c = r; c < 6; ++c) {
                    v[k++] += delta(r, c);
                }
            }
        }
    };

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
        SpatialTransform<T>* world_transform { };
        SpatialMotion<T>* world_subspace { };
        SpatialInertia<T>* crba_composite_inertia { };
        SpatialMotion<T>* world_v { };
        SpatialMotion<T>* world_a { };
        SpatialMatrix6<T>* inertia6 { };
        SpatialMatrix6<T>* coriolis6 { };
        SpatialMotion<T>* coord_c0 { };
        SpatialMotion<T>* coord_dv { };
        SpatialMotion<T>* coord_e { };
        SpatialForce<T>* subtree_force { };
        SpatialForce<T>* minv_u { };
        SpatialForce<T>* minv_udinv { };
        SpatialForce<T>* minv_fcrb { };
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
                workspace.vjp_acceleration_cotangent, workspace.world_transform,
                workspace.world_subspace, workspace.crba_composite_inertia, workspace.world_v,
                workspace.world_a, workspace.inertia6, workspace.coriolis6, workspace.coord_c0,
                workspace.coord_dv, workspace.coord_e, workspace.subtree_force, workspace.minv_u,
                workspace.minv_udinv, workspace.minv_fcrb, workspace.batch_size, environment };
        }

        __device__ SymmetricMatrix6<T>* articulated_inertia_sym() const
        {
            return reinterpret_cast<SymmetricMatrix6<T>*>(articulated_inertia);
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
