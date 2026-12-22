#pragma once

#include <articulus/config.hpp>
#include <articulus/spatial/reference.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace articulus::detail
{

    // Two tiers of validation.
    //
    // check_*   Structural checks. They guard the shape of the model or of an
    //           object being built (topology, names, limits, sizes, storage
    //           pointers) and run once at set-up time, so they are always on:
    //           a mistake there corrupts every later call, and there is nothing
    //           to gain by skipping a test that runs once.
    // require_* Per-call checks on the arguments of an algorithm or a data
    //           transfer. They sit on the hot path and are compiled in only
    //           when ARTICULUS_ENABLE_RUNTIME_VALIDATION is set; with it off
    //           the caller is responsible for the documented preconditions.

    template <class Pointer> void check_buffer(Pointer pointer, std::size_t count, const char* name)
    {
        if (count != 0 && pointer == nullptr) {
            throw std::invalid_argument(std::string(name) + " must not be null");
        }
    }

    template <class Vector> void check_finite_vector(const Vector& value, const char* name)
    {
        if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
            throw std::invalid_argument(std::string(name) + " must be finite");
        }
    }

    inline void require_valid_reference_frame(ReferenceFrame reference)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (reference != ReferenceFrame::Local && reference != ReferenceFrame::LocalWorldAligned
            && reference != ReferenceFrame::World) {
            throw std::invalid_argument("Unknown reference frame");
        }
#else
        (void)reference;
#endif
    }

    template <class Pointer>
    void require_buffer(Pointer pointer, std::size_t count, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        check_buffer(pointer, count, name);
#else
        (void)pointer;
        (void)count;
        (void)name;
#endif
    }

    template <class T> void require_finite_nonnegative(T value, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!(value >= T(0)) || !std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
        }
#else
        (void)value;
        (void)name;
#endif
    }

    template <class T> void require_finite(T value, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must be finite");
        }
#else
        (void)value;
        (void)name;
#endif
    }

    template <class Vector> void require_finite_vector(const Vector& value, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        check_finite_vector(value, name);
#else
        (void)value;
        (void)name;
#endif
    }

    template <class T> void require_finite_positive(T value, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!(value > T(0)) || !std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must be finite and positive");
        }
#else
        (void)value;
        (void)name;
#endif
    }

    template <class T> void require_restitution(T value, const char* name = "restitution")
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!std::isfinite(value) || value < T(0) || value > T(1)) {
            throw std::invalid_argument(std::string(name) + " must be finite and in [0, 1]");
        }
#else
        (void)value;
        (void)name;
#endif
    }

    template <class T>
    void require_finite_buffer(const T* pointer, std::size_t count, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        check_buffer(pointer, count, name);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(pointer[i])) {
                throw std::invalid_argument(std::string(name) + " must be finite");
            }
        }
#else
        (void)pointer;
        (void)count;
        (void)name;
#endif
    }

} // namespace articulus::detail
