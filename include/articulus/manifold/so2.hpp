#pragma once

#include <articulus/config.hpp>
#include <articulus/math/detail/functions.hpp>

namespace articulus
{

    template <class T> struct SO2
    {
        T angle { };

        ARTICULUS_HD constexpr SO2() = default;
        ARTICULUS_HD explicit constexpr SO2(T angle_) : angle(angle_) { }

        ARTICULUS_HD static constexpr SO2 identity() { return SO2 { }; }
        ARTICULUS_HD static constexpr SO2 exp(T tangent) { return SO2 { tangent }; }

        ARTICULUS_HD T log() const { return math::atan2(math::sin(angle), math::cos(angle)); }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO2 inverse() const { return SO2 { -angle }; }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO2 operator*(const SO2& other) const
        {
            return SO2 { angle + other.angle };
        }
    };

} // namespace articulus
