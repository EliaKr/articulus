#pragma once

#include <articulus/spatial/transform.hpp>

#include <cstdint>

namespace articulus
{

    // A frame is a fixed coordinate system attached to a body.  Xframe maps
    // spatial quantities from the body coordinates into the frame coordinates;
    // its associated pose is therefore the frame-to-body transform.
    template <class T> struct FrameModelView
    {
        std::int32_t parent_body { -1 };
        SpatialTransform<T> Xframe { };
    };

} // namespace articulus
