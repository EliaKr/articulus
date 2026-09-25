#pragma once

#include <articulus/spatial/motion.hpp>

#include <cstdint>

namespace articulus
{

    // clang-format off
    /**
     * @brief Coordinate axes used when returning body/frame motions or Jacobians.
     *
     * `Local` uses the target's own axes and origin. `LocalWorldAligned` changes axes to world
     * coordinates but keeps the value at the target body's or frame's origin; it does not
     * transport the value to the world origin. `World` uses world axes *and* the world origin:
     * the linear part is the velocity (or acceleration) of the target-fixed point currently
     * coincident with the world origin.
     */
    // clang-format on
    enum class ReferenceFrame : std::uint8_t
    {
        Local,
        LocalWorldAligned,
        World,
    };

    // clang-format off
    /**
     * @brief Re-express a target-local spatial motion in the requested reference frame.
     *
     * @param local Motion in the target's axes, referenced at the target origin.
     * @param pose Pose of the target in the world (`translation` is the target origin).
     * @param reference Output convention.
     *
     * @math With @f${}^{W}R@f$ and @f${}^{W}p@f$ the target pose and @f$(\omega,v)@f$ the local
     * motion, `LocalWorldAligned` returns @f$({}^{W}R\omega,\ {}^{W}Rv)@f$ and `World` returns
     * @f$({}^{W}R\omega,\ {}^{W}Rv+{}^{W}p\times{}^{W}R\omega)@f$, i.e. the same motion
     * transported to the world origin.
     */
    // clang-format on
    template <class Motion, class Pose>
    ARTICULUS_HD inline Motion express_motion(
        const Motion& local, const Pose& pose, ReferenceFrame reference)
    {
        if (reference == ReferenceFrame::Local) {
            return local;
        }
        const auto angular = pose.rotation.act(local.angular);
        const auto linear = pose.rotation.act(local.linear);
        if (reference == ReferenceFrame::LocalWorldAligned) {
            return { angular, linear };
        }
        return { angular, linear + pose.translation.cross(angular) };
    }

} // namespace articulus
