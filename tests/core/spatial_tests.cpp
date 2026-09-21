#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"

namespace articulus_test::scalar_spatial
{

    void test_math_constants()
    {
        using namespace articulus::math;
        expect_near(constants<double>::pi, std::acos(-1.0), 0.0, "double pi constant");
        expect_near(
            constants<float>::pi, static_cast<float>(std::acos(-1.0F)), 0.0F, "float pi constant");
        expect(constants<float>::epsilon > constants<double>::epsilon,
            "type-dependent machine epsilon");
        expect(constants<float>::finite_difference_step > constants<double>::finite_difference_step,
            "type-dependent finite-difference step");
        expect(constants<float>::small_angle_squared > constants<double>::small_angle_squared,
            "type-dependent small-angle threshold");
    }

    void test_spatial_math()
    {
        using T = double;
        const articulus::Vec3<T> a { 1.0, 2.0, 3.0 };
        const articulus::Vec3<T> b { -2.0, 1.0, 4.0 };
        const auto c = a.cross(b);
        expect_near(c.x, 5.0, 1e-12, "Vec3 cross x");
        expect_near(c.y, -10.0, 1e-12, "Vec3 cross y");
        expect_near(c.z, 5.0, 1e-12, "Vec3 cross z");

        const auto R = articulus::SO3<T>::exp({ 0.2, -0.1, 0.3 });
        const auto recovered = R.log();
        expect_near(recovered.x, 0.2, 1e-10, "SO3 log x");
        expect_near(recovered.y, -0.1, 1e-10, "SO3 log y");
        expect_near(recovered.z, 0.3, 1e-10, "SO3 log z");

        const articulus::SE3<T> pose { R, { 1.0, 2.0, -0.5 } };
        const auto pose_recovered = articulus::SE3<T>::exp(pose.log());
        const auto error = pose_recovered.inverse() * pose;
        expect_near(error.translation.norm(), 0.0, 1e-10, "SE3 exp/log translation");
        expect_near(error.rotation.log().norm(), 0.0, 1e-10, "SE3 exp/log rotation");

        const auto point = pose.act({ 0.5, -1.0, 2.0 });
        const auto point_recovered = pose.inverse().act(point);
        expect_near((point_recovered - articulus::Vec3<T> { 0.5, -1.0, 2.0 }).norm(), 0.0, 1e-10,
            "SE3 inverse");

        const articulus::SpatialTransform<T> transform
            = articulus::SpatialTransform<T>::from_pose(pose);
        const articulus::SpatialForce<T> child_force { { 0.7, -0.4, 0.2 }, { -1.0, 0.5, 0.3 } };
        const auto parent_force = transform.apply_force_to_parent(child_force);
        const auto expected_force = pose.rotation.matrix() * child_force.force;
        const auto expected_torque
            = pose.rotation.matrix() * child_force.torque + pose.translation.cross(expected_force);
        expect_near((parent_force.force - expected_force).norm(), 0.0, 1e-12,
            "Spatial force transform force");
        expect_near((parent_force.torque - expected_torque).norm(), 0.0, 1e-12,
            "Spatial force transform torque");
    }

    // The ABA inertia kernels exploit symmetry. Check them against the general
    // (unsymmetrized) formulas, and that their results are exactly symmetric.
    template <class T> void check_symmetric_inertia_kernels(double tolerance)
    {
        std::mt19937_64 generator(2718);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        const auto random_vec = [&](double scale) {
            return articulus::Vec3<T> { static_cast<T>(scale * unit(generator)),
                static_cast<T>(scale * unit(generator)), static_cast<T>(scale * unit(generator)) };
        };
        const auto expect_symmetric
            = [](const articulus::SpatialMatrix6<T>& matrix, const char* message) {
                  for (int row = 0; row < 6; ++row) {
                      for (int column = row + 1; column < 6; ++column) {
                          expect(matrix(row, column) == matrix(column, row), message);
                      }
                  }
              };
        for (int trial = 0; trial < 64; ++trial) {
            const T scale = static_cast<T>(1.0 + 0.5 * unit(generator));
            articulus::SpatialMatrix6<T> matrix = articulus::SpatialMatrix6<T>::from_inertia(
                articulus::SpatialInertia<T>::from_com(scale, random_vec(0.3),
                    { T(0.7) * scale, T(0.01), T(0.02), T(0.01), T(0.8) * scale, T(0.03), T(0.02),
                        T(0.03), T(0.9) * scale }));
            // Start from an exactly symmetric matrix and apply rank-one updates.
            for (int row = 0; row < 6; ++row) {
                for (int column = row + 1; column < 6; ++column) {
                    matrix(column, row) = matrix(row, column);
                }
            }
            for (int update = 0; update < 3; ++update) {
                const articulus::SpatialForce<T> column { random_vec(1.0), random_vec(1.0) };
                const T weight = static_cast<T>(-0.2 - 0.1 * std::abs(unit(generator)));
                articulus::SpatialMatrix6<T> naive = matrix;
                const T values[6] = { column.torque.x, column.torque.y, column.torque.z,
                    column.force.x, column.force.y, column.force.z };
                for (int row = 0; row < 6; ++row) {
                    for (int index = 0; index < 6; ++index) {
                        naive(row, index) -= values[row] * weight * values[index];
                    }
                }
                matrix.subtract_rank_one(column, weight);
                for (int row = 0; row < 6; ++row) {
                    for (int index = 0; index < 6; ++index) {
                        expect_near(matrix(row, index), naive(row, index),
                            tolerance * (1.0 + std::abs(static_cast<double>(naive(row, index)))),
                            "rank-one update matches the dense formula");
                    }
                }
                expect_symmetric(matrix, "rank-one update keeps the matrix exactly symmetric");
            }

            const auto rotation = articulus::SO3<T>::exp(random_vec(2.0));
            const articulus::SpatialTransform<T> transform { rotation.matrix(), random_vec(1.5) };
            const auto fast = matrix.transform_symmetric_to_parent(transform);
            const auto reference = matrix.transform_to_parent(transform);
            for (int row = 0; row < 6; ++row) {
                for (int index = 0; index < 6; ++index) {
                    expect_near(fast(row, index), reference(row, index),
                        tolerance * (1.0 + std::abs(static_cast<double>(reference(row, index)))),
                        "symmetric transform matches the general X^T A X");
                }
            }
            expect_symmetric(fast, "symmetric transform result is exactly symmetric");
        }
    }

    void test_symmetric_inertia_kernels()
    {
        check_symmetric_inertia_kernels<double>(1e-12);
        check_symmetric_inertia_kernels<float>(2e-4);
    }

    void run()
    {
        test_math_constants();
        test_spatial_math();
        test_symmetric_inertia_kernels();
    }

} // namespace articulus_test::scalar_spatial
