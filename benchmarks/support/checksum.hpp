#pragma once

// Checksums of Articulus result types, matching pinocchio_pose_checksum() and friends:
// every entry of the value goes through checksum_value() (x + x^2) and is summed.

#include "report.hpp"

#include <articulus/articulus.hpp>

namespace articulus::benchmarks
{

    template <class T> double vec3_checksum(const Vec3<T>& value)
    {
        return checksum_value(static_cast<double>(value.x))
            + checksum_value(static_cast<double>(value.y))
            + checksum_value(static_cast<double>(value.z));
    }

    template <class T> double pose_checksum(const SE3<T>& pose)
    {
        const Mat3<T> rotation = pose.rotation.matrix();
        double sum = vec3_checksum(pose.translation);
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                sum += checksum_value(static_cast<double>(rotation(row, column)));
            }
        }
        return sum;
    }

    template <class T> double motion_checksum(const SpatialMotion<T>& motion)
    {
        return vec3_checksum(motion.angular) + vec3_checksum(motion.linear);
    }

} // namespace articulus::benchmarks
