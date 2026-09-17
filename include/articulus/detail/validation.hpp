#pragma once

#include <articulus/spatial/reference.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace articulus::detail
{

    inline void require_valid_reference_frame(ReferenceFrame reference)
    {
        if (reference != ReferenceFrame::Local && reference != ReferenceFrame::World) {
            throw std::invalid_argument("Unknown reference frame");
        }
    }

    template <class Pointer>
    void require_buffer(Pointer pointer, std::size_t count, const char* name)
    {
        if (count != 0 && pointer == nullptr) {
            throw std::invalid_argument(std::string(name) + " must not be null");
        }
    }

    template <class T> void require_finite_nonnegative(T value, const char* name)
    {
        if (!(value >= T(0)) || !std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
        }
    }

    template <class T> void require_finite(T value, const char* name)
    {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must be finite");
        }
    }

    template <class Vector> void require_finite_vector(const Vector& value, const char* name)
    {
        if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
            throw std::invalid_argument(std::string(name) + " must be finite");
        }
    }

    template <class T> void require_finite_positive(T value, const char* name)
    {
        if (!(value > T(0)) || !std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must be finite and positive");
        }
    }

} // namespace articulus::detail
