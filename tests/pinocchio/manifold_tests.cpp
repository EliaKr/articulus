#include "../support/go2_fixture.hpp"
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::pinocchio_manifold
{
    const char* robot_xml = R"xml(
<robot name="articulus_pinocchio_test">
  <link name="base"/>
  <link name="link1">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="2"/>
      <inertia ixx="0.2" ixy="0" ixz="0" iyy="0.3" iyz="0" izz="0.4"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <origin xyz="0.4 0 0" rpy="0 0 0"/>
      <mass value="1"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.2" iyz="0" izz="0.3"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="10"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0.8 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="10"/>
  </joint>
</robot>
)xml";

    Eigen::Matrix3d to_eigen(const articulus::Mat3<double>& matrix)
    {
        Eigen::Matrix3d result;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                result(row, column) = matrix(row, column);
            }
        }
        return result;
    }

    Eigen::Vector3d to_eigen(const articulus::Vec3<double>& vector)
    {
        return { vector.x, vector.y, vector.z };
    }

    void expect_pose_near(const articulus::SE3<double>& actual, const pinocchio::SE3& expected,
        double tolerance, const char* message)
    {
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                expect_near(actual.rotation.matrix()(row, column), expected.rotation()(row, column),
                    tolerance, message);
            }
            expect_near(actual.translation[row], expected.translation()[row], tolerance, message);
        }
    }

    std::string read_file(const std::string& path)
    {
        std::ifstream stream(path);
        if (!stream) {
            throw std::runtime_error("Could not open Go2 test fixture");
        }
        std::ostringstream contents;
        contents << stream.rdbuf();
        return contents.str();
    }

    void test_manifold_joints_against_pinocchio()
    {
        using T = double;
        articulus::Model<T> articulus_model;
        articulus_model.add_root();
        const auto ball_inertia = articulus::SpatialInertia<T>::from_com(
            2.0, { 0.1, -0.2, 0.3 }, articulus::Mat3<T>::identity());
        const articulus::Mat3<T> free_inertia_com = articulus::Mat3<T>::rotation_z(0.2)
            * articulus::Mat3<T>(0.4, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.6)
            * articulus::Mat3<T>::rotation_z(0.2).transpose();
        const auto free_inertia
            = articulus::SpatialInertia<T>::from_com(1.5, { -0.2, 0.15, 0.25 }, free_inertia_com);
        articulus_model.add_body("ball", 0, articulus::JointModel<T>::so3(),
            articulus::SE3<T>::identity(), ball_inertia);
        articulus_model.add_body("free", 1, articulus::JointModel<T>::se3(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.4, -0.1, 0.2 } }, free_inertia);

        const articulus::Quaternion<T> ball_rotation
            = articulus::Quaternion<T>::exp({ 0.2, -0.1, 0.3 });
        const articulus::Quaternion<T> free_rotation
            = articulus::Quaternion<T>::exp({ -0.15, 0.25, 0.1 });
        const T q[] = {
            ball_rotation.w,
            ball_rotation.x,
            ball_rotation.y,
            ball_rotation.z,
            free_rotation.w,
            free_rotation.x,
            free_rotation.y,
            free_rotation.z,
            0.6,
            -0.3,
            0.8,
        };
        const T v[] = { 0.3, -0.2, 0.1, 0.4, -0.1, 0.2, 0.15, 0.25, -0.35 };
        const T a[] = { -0.2, 0.1, 0.25, -0.3, 0.2, -0.15, 0.1, -0.25, 0.2 };
        T articulus_tau[9] { };
        articulus::Workspace<T> workspace(articulus_model);
        articulus::rnea(articulus_model, workspace, q, v, a, articulus_tau);

        pinocchio::Model pinocchio_model;
        const pinocchio::JointIndex pin_ball = pinocchio_model.addJoint(
            0, pinocchio::JointModelSpherical(), pinocchio::SE3::Identity(), "ball");
        pinocchio_model.appendBodyToJoint(pin_ball,
            pinocchio::Inertia(2.0, Eigen::Vector3d(0.1, -0.2, 0.3), Eigen::Matrix3d::Identity()));
        const pinocchio::JointIndex pin_free = pinocchio_model.addJoint(pin_ball,
            pinocchio::JointModelFreeFlyer(),
            pinocchio::SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.4, -0.1, 0.2)), "free");
        pinocchio_model.appendBodyToJoint(pin_free,
            pinocchio::Inertia(1.5, Eigen::Vector3d(-0.2, 0.15, 0.25),
                Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix()
                    * Eigen::DiagonalMatrix<double, 3>(0.4, 0.5, 0.6)
                    * Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ())
                        .toRotationMatrix()
                        .transpose()));
        pinocchio::Data data(pinocchio_model);

        Eigen::VectorXd pin_q(11);
        pin_q << ball_rotation.x, ball_rotation.y, ball_rotation.z, ball_rotation.w, 0.6, -0.3, 0.8,
            free_rotation.x, free_rotation.y, free_rotation.z, free_rotation.w;
        Eigen::VectorXd pin_v(9);
        pin_v << v[0], v[1], v[2], v[6], v[7], v[8], v[3], v[4], v[5];
        Eigen::VectorXd pin_a(9);
        pin_a << a[0], a[1], a[2], a[6], a[7], a[8], a[3], a[4], a[5];
        const Eigen::VectorXd pin_tau = pinocchio::rnea(pinocchio_model, data, pin_q, pin_v, pin_a);

        for (int i = 0; i < 3; ++i) {
            expect_near(
                articulus_tau[i], pin_tau[i], 1e-9, "spherical RNEA differs from Pinocchio");
        }
        for (int i = 0; i < 6; ++i) {
            const int articulus_index = i + 3;
            expect_near(articulus_tau[articulus_index], i < 3 ? pin_tau[i + 6] : pin_tau[i], 1e-9,
                "free-joint RNEA differs from Pinocchio");
        }

        // Dynamics intentionally does not populate world poses. Request FK
        // explicitly before inspecting the workspace pose cache.
        articulus::forward_kinematics(articulus_model, workspace, q);
        pinocchio::forwardKinematics(pinocchio_model, data, pin_q);
        const auto& ball_pose = data.oMi[pin_ball];
        const auto& free_pose = data.oMi[pin_free];
        const articulus::SE3<T>& articulus_ball_pose = workspace.pose[1];
        const articulus::SE3<T>& articulus_free_pose = workspace.pose[2];
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                expect_near(articulus_ball_pose.rotation.matrix()(row, col),
                    ball_pose.rotation()(row, col), 1e-12, "spherical FK differs from Pinocchio");
                expect_near(articulus_free_pose.rotation.matrix()(row, col),
                    free_pose.rotation()(row, col), 1e-12, "free-joint FK differs from Pinocchio");
            }
        }
        for (int row = 0; row < 3; ++row) {
            expect_near(articulus_ball_pose.translation[row], ball_pose.translation()[row], 1e-12,
                "spherical translation differs from Pinocchio");
            expect_near(articulus_free_pose.translation[row], free_pose.translation()[row], 1e-12,
                "free-joint translation differs from Pinocchio");
        }
    }

    void test_se3_log_against_pinocchio()
    {
        using T = double;
        const std::array<articulus::Vec3<T>, 3> axes = {
            articulus::Vec3<T> { 1.0, 2.0, -3.0 }.normalized(),
            articulus::Vec3<T> { -4.0, 1.0, 2.0 }.normalized(),
            articulus::Vec3<T> { 0.2, -0.9, 0.4 }.normalized(),
        };
        const std::array<T, 6> angles { 0.0, 1e-7, 1e-4, 0.8, -2.4,
            articulus::math::constants<T>::pi - 1e-2 };

        for (std::size_t i = 0; i < axes.size(); ++i) {
            for (const T angle : angles) {
                const articulus::SE3<T> pose {
                    articulus::SO3<T>::exp(axes[i] * angle),
                    { 0.35 + 0.2 * i, -1.1 + 0.15 * angle, 2.0 - 0.1 * i },
                };
                const pinocchio::SE3 pin_pose(
                    to_eigen(pose.rotation.matrix()), to_eigen(pose.translation));
                const articulus::Twist6<T> actual = pose.log();
                const pinocchio::Motion expected = pinocchio::log6(pin_pose);

                expect_near(actual.angular.x, expected.angular()[0], 2e-9,
                    "SE(3) angular logarithm differs from Pinocchio");
                expect_near(actual.angular.y, expected.angular()[1], 2e-9,
                    "SE(3) angular logarithm differs from Pinocchio");
                expect_near(actual.angular.z, expected.angular()[2], 2e-9,
                    "SE(3) angular logarithm differs from Pinocchio");
                expect_near(actual.linear.x, expected.linear()[0], 2e-9,
                    "SE(3) linear logarithm differs from Pinocchio");
                expect_near(actual.linear.y, expected.linear()[1], 2e-9,
                    "SE(3) linear logarithm differs from Pinocchio");
                expect_near(actual.linear.z, expected.linear()[2], 2e-9,
                    "SE(3) linear logarithm differs from Pinocchio");
            }
        }
    }

    void run()
    {
        test_manifold_joints_against_pinocchio();
        test_se3_log_against_pinocchio();
    }

} // namespace articulus_test::pinocchio_manifold
