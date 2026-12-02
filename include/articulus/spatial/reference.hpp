#pragma once

#include <articulus/spatial/force.hpp>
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

    // clang-format off
    /**
     * @brief Directional derivative of `express_motion(local, pose, reference)` along `local_tangent`
     * and the target frame's local twist `twist`.
     *
     * @math With @f$\dot R = R[\omega_t]_\times@f$ and @f$\dot p = R v_t@f$ for @f$(\omega_t,v_t)@f$
     * the frame's local twist, `LocalWorldAligned` differentiates @f$(R\omega, Rv)@f$ to
     * @f$(R(\omega_t\times\omega + \dot\omega), R(\omega_t\times v + \dot v))@f$, and `World` adds
     * @f$\dot p\times(R\omega) + p\times\dot\omega_W@f$ to the linear part.
     */
    // clang-format on
    template <class Motion, class Pose>
    ARTICULUS_HD inline Motion express_motion_tangent(const Motion& local,
        const Motion& local_tangent, const Motion& twist, const Pose& pose,
        ReferenceFrame reference)
    {
        if (reference == ReferenceFrame::Local) {
            return local_tangent;
        }
        const auto d_angular
            = pose.rotation.act(twist.angular.cross(local.angular) + local_tangent.angular);
        const auto d_linear
            = pose.rotation.act(twist.angular.cross(local.linear) + local_tangent.linear);
        if (reference == ReferenceFrame::LocalWorldAligned) {
            return { d_angular, d_linear };
        }
        const auto w_world = pose.rotation.act(local.angular);
        const auto dp_world = pose.rotation.act(twist.linear);
        return { d_angular,
            d_linear + dp_world.cross(w_world) + pose.translation.cross(d_angular) };
    }

    /** @brief Local-motion and frame-twist cotangents returned by `express_motion_cotangent`. */
    template <class Force> struct ExpressedCotangent
    {
        Force local { };
        Force twist { };
    };

    // clang-format off
    /**
     * @brief Adjoint of `express_motion_tangent`: map a cotangent on an expressed motion in
     * `reference` back to `(local_bar, twist_bar)` on the target-local motion and body twist.
     *
     * @math For @f$g=(g_\omega,g_v)@f$, `World` shifts @f$g_\omega' = g_\omega + g_v\times p@f$,
     * both `LocalWorldAligned` and `World` rotate @f$\bar m = (R^{\mathsf T}g_\omega', R^{\mathsf T}g_v)@f$,
     * and the body-twist cotangent is @f$(\omega\times\bar\omega + v\times\bar v,\ 0)@f$ for
     * `LocalWorldAligned` and @f$(\omega\times\bar\omega + v\times\bar v,\ \omega\times\bar v)@f$
     * for `World`.
     */
    // clang-format on
    template <class Motion, class Force, class Pose>
    ARTICULUS_HD inline ExpressedCotangent<Force> express_motion_cotangent(
        const Motion& local, const Force& cotangent, const Pose& pose, ReferenceFrame reference)
    {
        if (reference == ReferenceFrame::Local) {
            return { cotangent, Force { } };
        }
        const auto torque_world = (reference == ReferenceFrame::World)
            ? (cotangent.torque + cotangent.force.cross(pose.translation))
            : cotangent.torque;
        const auto r_inv = pose.rotation.inverse();
        const Force local_bar { r_inv.act(torque_world), r_inv.act(cotangent.force) };
        const auto twist_torque
            = local.angular.cross(local_bar.torque) + local.linear.cross(local_bar.force);
        if (reference == ReferenceFrame::LocalWorldAligned) {
            return { local_bar, Force { twist_torque, { } } };
        }
        return { local_bar, Force { twist_torque, local.angular.cross(local_bar.force) } };
    }

} // namespace articulus
