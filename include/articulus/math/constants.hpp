#pragma once

// clang-format off
/**
 * @file constants.hpp
 * @brief Scalar-type-dependent numerical tolerances and constants.
 */
// clang-format on

#include <articulus/config.hpp>

#include <limits>

namespace articulus::math
{
    namespace detail
    {

        // Newton's iteration for sqrt(value), value >= 0, from max(value, 1), which is above the
        // root: the iterates fall until rounding stops them, and the last one is the result.
        template <class T> constexpr T constexpr_sqrt(T value)
        {
            if (!(value > T(0))) {
                return T(0);
            }
            T estimate = value > T(1) ? value : T(1);
            for (;;) {
                const T next = (estimate + value / estimate) * T(0.5);
                if (!(next < estimate)) {
                    return estimate;
                }
                estimate = next;
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Shared numerical policy for a scalar type.
     *
     * Manifold branches and validity defaults derive from `T` so float and
     * double paths do not accidentally share thresholds. The constants are shared by the host
     * and device implementations, and are expressed through the scalar's precision instead of a
     * double-sized literal for every type.
     *
     * @details
     * | member | value | used for |
     * | --- | --- | --- |
     * | `epsilon` | @f$\epsilon@f$ (machine epsilon of `T`) | tolerances, ABA pivot floors (@f$128\epsilon@f$) |
     * | `sqrt_epsilon` | @f$\sqrt\epsilon@f$ | default configuration-validity tolerance (@f$10\sqrt\epsilon@f$) |
     * | `small_angle_squared` | @f$\sqrt\epsilon@f$ (compared with @f$\theta^2@f$) | switch to Taylor series in @f$\mathrm{Exp}/\log@f$ and the SO(3)/SE(3) Jacobians |
     * | `near_pi_squared` | @f$32\epsilon@f$ | near-@f$\pi@f$ branch of the rotation logarithm |
     * | `finite_difference_step` | @f$\sqrt\epsilon@f$ | default step for numerical checks |
     *
     * @hint The small-angle cutoff is on @f$\theta^2@f$, so the Taylor branch is used for
     * @f$\theta<\epsilon^{1/4}@f$ (about @f$1.2\times10^{-4}@f$ in double and @f$1.9\times10^{-2}@f$ in
     * float), where the truncated series is far more accurate than @f$\epsilon@f$ while the direct
     * formulas would lose about @f$\epsilon/\theta^2@f$. `finite_difference_step` is the optimal step
     * for a *one-sided* difference; a central difference is more accurate with
     * @f$h\approx\epsilon^{1/3}@f$ (about @f$6\times10^{-6}@f$ in double), while the derivative tests use
     * the default step with a correspondingly loose tolerance (@f$\sim10^{-5}@f$).
     */
    // clang-format on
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
