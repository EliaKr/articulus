#pragma once

// Shared Articulus-to-Eigen conversion helpers for Pinocchio comparison tests.

#include <articulus/articulus.hpp>

#include <Eigen/Core>

#include <vector>

namespace articulus_test::pinocchio_common
{

    inline Eigen::Matrix3d to_eigen(const articulus::Mat3<double>& matrix)
    {
        Eigen::Matrix3d result;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                result(row, column) = matrix(row, column);
            }
        }
        return result;
    }

    inline Eigen::Vector3d to_eigen(const articulus::Vec3<double>& vector)
    {
        return { vector.x, vector.y, vector.z };
    }

    inline Eigen::VectorXd to_eigen(const std::vector<double>& values)
    {
        return Eigen::Map<const Eigen::VectorXd>(
            values.data(), static_cast<Eigen::Index>(values.size()));
    }

} // namespace articulus_test::pinocchio_common
