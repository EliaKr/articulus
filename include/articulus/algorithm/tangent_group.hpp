#pragma once

// clang-format off
/**
 * @file tangent_group.hpp
 * @brief Descriptor for evaluating multiple tangent directions at one primal state per robot.
 *
 * @details
 * A `TangentGroup<T>` describes `count` tangent directions per robot sharing one primal state
 * (the robot's `q`, `v`, `tau`/`a`/`x`/`f`, primal external/contact forces, and per-robot
 * parameters). Every non-null tangent input and output array is robot-major with shape
 * `(batch, count, dim)`: `array[(robot * count + tangent) * dim + coordinate]` (for the scalar
 * backend, `batch == 1` so `array[tangent * dim + coordinate]`). Any null input pointer is
 * treated as zero.
 */
// clang-format on

#include <articulus/algorithm/parameter_derivatives.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace articulus
{

    template <class T> struct TangentGroup
    {
        int count { 1 };
        const T* dq { nullptr };
        const T* dv { nullptr };
        const T* da { nullptr };
        const T* dtau { nullptr };
        const T* dx { nullptr };
        const T* df { nullptr };
        const T* dq_from { nullptr };
        const T* dq_to { nullptr };
        T dalpha { T(0) };
        const T* d_external_forces { nullptr };
        const T* d_contact_forces { nullptr };
        ParameterTangents<T> parameters { };

        TangentGroup() = default;
        explicit TangentGroup(int count_) : count(count_) { }
        TangentGroup(int count_, const T* dq_, const T* dv_, const T* dtau_) :
            count(count_), dq(dq_), dv(dv_), dtau(dtau_)
        { }

        TangentGroup& with_dq(const T* value)
        {
            dq = value;
            return *this;
        }

        TangentGroup& with_dv(const T* value)
        {
            dv = value;
            return *this;
        }

        TangentGroup& with_da(const T* value)
        {
            da = value;
            return *this;
        }

        TangentGroup& with_dtau(const T* value)
        {
            dtau = value;
            return *this;
        }

        TangentGroup& with_dx(const T* value)
        {
            dx = value;
            return *this;
        }

        TangentGroup& with_df(const T* value)
        {
            df = value;
            return *this;
        }

        TangentGroup& with_dq_from(const T* value)
        {
            dq_from = value;
            return *this;
        }

        TangentGroup& with_dq_to(const T* value)
        {
            dq_to = value;
            return *this;
        }

        TangentGroup& with_dalpha(T value)
        {
            dalpha = value;
            return *this;
        }

        TangentGroup& with_external_forces(const T* value)
        {
            d_external_forces = value;
            return *this;
        }

        TangentGroup& with_contact_forces(const T* value)
        {
            d_contact_forces = value;
            return *this;
        }

        TangentGroup& with_parameters(const ParameterTangents<T>& value)
        {
            parameters = value;
            return *this;
        }

        ParameterTangents<T> parameters_at(int tangent, int bodies, int nv) const
        {
            return parameters.at(tangent, bodies, nv);
        }

        const T* dq_at(int tangent, int stride) const
        {
            return dq != nullptr ? dq + static_cast<std::size_t>(tangent) * stride : nullptr;
        }

        const T* dv_at(int tangent, int stride) const
        {
            return dv != nullptr ? dv + static_cast<std::size_t>(tangent) * stride : nullptr;
        }

        const T* da_at(int tangent, int stride) const
        {
            return da != nullptr ? da + static_cast<std::size_t>(tangent) * stride : nullptr;
        }

        const T* dtau_at(int tangent, int stride) const
        {
            return dtau != nullptr ? dtau + static_cast<std::size_t>(tangent) * stride : nullptr;
        }
    };

    namespace detail
    {
        inline void require_tangent_count(int count, const char* what)
        {
            if (count < 1) {
                throw std::invalid_argument(std::string(what) + ": the tangent count must be >= 1");
            }
        }
    } // namespace detail

    namespace simd
    {
        using articulus::TangentGroup;
    }

    namespace cuda
    {
        using articulus::TangentGroup;
    }

} // namespace articulus
