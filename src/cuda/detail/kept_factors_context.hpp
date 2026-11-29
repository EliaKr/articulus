#pragma once

// The CUDA dynamics context with only ABA's factorization in a caller-owned kept array
// (algorithm/cuda/detail/aba_factors.hpp), for the kernels that keep it and those that start
// from it.

#include <articulus/algorithm/cuda/detail/aba_factors.hpp>

#include "dynamics_context.hpp"

#include <cstddef>

namespace articulus::cuda::detail
{

    // The dynamics context with only the factors (and the factor accessors' own reset) in the
    // kept array.
    template <class T, bool HasMimic, bool PrecomputedInertia, bool CompactBlockScratch = false,
        bool HasMultiDof = true>
    struct KeptFactorsContext : DynamicsContext<T, HasMimic, PrecomputedInertia, false, false,
                                    CompactBlockScratch, HasMultiDof>
    {
        using Base = DynamicsContext<T, HasMimic, PrecomputedInertia, false, false,
            CompactBlockScratch, HasMultiDof>;

        AbaFactorLayout<T> layout { };
        T* kept { nullptr };

        __device__ std::size_t entry(std::size_t index) const
        {
            return index * static_cast<std::size_t>(layout.batch) + this->environment;
        }

        // A joint's coordinates are v_index .. v_index + dimension; its U columns and D rows
        // are kept per coordinate.
        __device__ std::size_t coordinate(int body, int index) const
        {
            return static_cast<std::size_t>(this->model.v_index[body] + index);
        }

        __device__ SpatialForce<T>& articulated_U(int body, int column)
        {
            return layout.U(kept)[entry(coordinate(body, column))];
        }

        __device__ void set_articulated_U(int body, int column, const SpatialForce<T>& value)
        {
            articulated_U(body, column) = value;
        }

        __device__ T articulated_D_factor(int body, int row, int column) const
        {
            return layout.D_factor(kept)[entry(coordinate(body, row) * 6 + column)];
        }

        __device__ void set_articulated_D_factor(int body, int row, int column, T value)
        {
            layout.D_factor(kept)[entry(coordinate(body, row) * 6 + column)] = value;
        }

        __device__ T articulated_D_inverse_scalar(int body) const
        {
            return layout.D_inverse_scalar(kept)[entry(static_cast<std::size_t>(body))];
        }

        __device__ void set_articulated_D_inverse_scalar(int body, T value)
        {
            layout.D_inverse_scalar(kept)[entry(static_cast<std::size_t>(body))] = value;
        }

        // The base's reset_aba_joint, through the accessors above; it also clears the D rows'
        // columns past the joint's dimension, which the factor leaves unwritten.
        __device__ void reset_aba_joint(int body)
        {
            const int dimension = this->joint_dimension(body);
            for (int row = 0; row < dimension; ++row) {
                for (int column = 0; column < 6; ++column) {
                    set_articulated_D_factor(body, row, column, T(0));
                }
                set_articulated_U(body, row, SpatialForce<T> { });
                this->set_articulated_u(body, row, T(0));
            }
            set_articulated_D_inverse_scalar(body, T(0));
        }

        __device__ SpatialForce<T>* mimic_ub() const
        {
            return layout.mimic_forces(kept)
                + static_cast<std::size_t>(this->environment) * 2 * layout.k;
        }

        __device__ SpatialForce<T>* mimic_ustar() const { return mimic_ub() + layout.k; }

        __device__ T* mimic_dstar() const
        {
            return layout.mimic_dstar(kept)
                + static_cast<std::size_t>(this->environment) * layout.k2;
        }
    };

} // namespace articulus::cuda::detail
