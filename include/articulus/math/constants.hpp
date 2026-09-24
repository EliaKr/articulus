#pragma once

/**
 * @file constants.hpp
 * @brief Scalar-type-dependent numerical tolerances and constants.
 */

#include <articulus/config.hpp>

#include <limits>

namespace articulus::math
{
    namespace detail
    {

        template <class T> constexpr T constexpr_sqrt(T value)
        {
            T estimate = T(1);
            for (int iteration = 0; iteration < 32; ++iteration) {
                estimate = (estimate + value / estimate) * T(0.5);
            }
            return estimate;
        }

    } // namespace detail

    // Numerical constants shared by the host and device implementations.
    // The thresholds are expressed in terms of the scalar's precision instead
    // of using a double-sized literal for every scalar type.
    /**
     * @brief Shared numerical policy for a scalar type.
     *
     * Manifold branches and validity defaults derive from `T` so float and
     * double paths do not accidentally share thresholds.
     */
    template <class T> struct constants
    {
        static constexpr T pi = static_cast<T>(3.141592653589793238462643383279502884L);
        static constexpr T epsilon = std::numeric_limits<T>::epsilon();
        static constexpr T sqrt_epsilon = detail::constexpr_sqrt(epsilon);

        // These thresholds are compared with squared angles or squared sine
        // values. Using sqrt(epsilon) keeps cancellation under control while
        // retaining substantially more resolution for double than a fixed
        // 1e-4 threshold would.
        static constexpr T small_angle_squared = sqrt_epsilon;
        static constexpr T near_pi_squared = T(32) * epsilon;

        // Standard central-difference step for scalar-valued numerical checks.
        static constexpr T finite_difference_step = sqrt_epsilon;
    };

} // namespace articulus::math
