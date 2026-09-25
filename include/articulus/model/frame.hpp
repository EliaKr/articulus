#pragma once

#include <articulus/spatial/transform.hpp>

#include <cstdint>

namespace articulus
{

    // clang-format off
    /**
     * @brief Static description of a named frame attached to a body.
     *
     * A frame contributes no configuration or tangent coordinates. `Xframe`
     * maps spatial quantities from body coordinates into frame coordinates;
     * its associated pose is the frame-to-body transform. Instances are owned
     * by `Model` and are normally accessed by frame index.
     */
    // clang-format on
    template <class T> struct FrameModelView
    {
        std::int32_t parent_body { -1 };
        SpatialTransform<T> Xframe { };
    };

} // namespace articulus
