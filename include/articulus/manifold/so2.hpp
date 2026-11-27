#pragma once

// clang-format off
/**
 * @file so2.hpp
 * @brief Principal-angle SO(2) manifold value.
 */
// clang-format on

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>

namespace articulus
{

    // clang-format off
    /**
     * @brief SO(2) represented by a wrapped scalar angle.
     *
     * `log()` returns the principal angle in @f$[-\pi,\pi]@f$.
     *
     * @math @f$R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}@f$,
     * @f$R(\theta_1)R(\theta_2)=R(\theta_1+\theta_2)@f$, @f$\log R(\theta)=\mathrm{atan2}(\sin\theta,\cos\theta)@f$.
     * Adding a multiple of @f$2\pi@f$ leaves the rotation unchanged, so continuous joints store the
     * principal representative after each update.
     */
    // clang-format on
    template <class T> struct SO2
    {
        T angle { };

        constexpr SO2() = default;
        ARTICULUS_HD explicit constexpr SO2(T angle_) : angle(angle_) { }

        ARTICULUS_HD static constexpr SO2 identity() { return SO2 { }; }
        ARTICULUS_HD static constexpr SO2 exp(T tangent) { return SO2 { tangent }; }

        ARTICULUS_HD T log() const
        {
            T sine;
            T cosine;
            math::sincos(angle, sine, cosine);
            return math::atan2(sine, cosine);
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO2 inverse() const { return SO2 { -angle }; }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO2 operator*(const SO2& other) const
        {
            return SO2 { angle + other.angle };
        }
    };

} // namespace articulus
