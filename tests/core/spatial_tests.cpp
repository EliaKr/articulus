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

    void run()
    {
        test_math_constants();
        test_spatial_math();
    }

} // namespace articulus_test::scalar_spatial
