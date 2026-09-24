#pragma once

#include <cstdint>

namespace articulus
{

    /**
     * @brief Coordinate axes used when returning body/frame motions or Jacobians.
     *
     * `World` changes axes to world coordinates but keeps the value at the
     * target body's or frame's origin; it does not transport the value to the
     * world origin.
     */
    enum class ReferenceFrame : std::uint8_t
    {
        Local,
        World,
    };

} // namespace articulus
