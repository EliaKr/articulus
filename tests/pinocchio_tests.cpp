#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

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

    void expect_near(double a, double b, double tolerance, const char* message)
    {
        if (std::abs(a - b) > tolerance) {
            throw std::runtime_error(message);
        }
    }

    void test_manifold_joints_against_pinocchio()
    {
        using T = double;
        articulus::Model<T> articulus_model;
        articulus_model.add_root();
        const auto ball_inertia = articulus::SpatialInertia<T>::from_com(
            2.0, {0.1, -0.2, 0.3}, articulus::Mat3<T>::identity());
        const articulus::Mat3<T> free_inertia_com = articulus::Mat3<T>::rotation_z(0.2)
            * articulus::Mat3<T>(0.4, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.6)
            * articulus::Mat3<T>::rotation_z(0.2).transpose();
        const auto free_inertia = articulus::SpatialInertia<T>::from_com(
            1.5, {-0.2, 0.15, 0.25}, free_inertia_com);
        articulus_model.add_body(
            "ball", 0, articulus::JointModel<T>::spherical(),
            articulus::SE3<T>::identity(), ball_inertia);
        articulus_model.add_body(
            "free", 1, articulus::JointModel<T>::free(),
            articulus::SE3<T>{articulus::SO3<T>::identity(), {0.4, -0.1, 0.2}}, free_inertia);

        const articulus::Quaternion<T> ball_rotation = articulus::Quaternion<T>::exp({0.2, -0.1, 0.3});
        const articulus::Quaternion<T> free_rotation = articulus::Quaternion<T>::exp({-0.15, 0.25, 0.1});
        const T q[] = {
            ball_rotation.w,
            ball_rotation.x,
            ball_rotation.y,
            ball_rotation.z,
            0.6,
            -0.3,
            0.8,
            free_rotation.w,
            free_rotation.x,
            free_rotation.y,
            free_rotation.z,
        };
        const T qd[] = {0.3, -0.2, 0.1, 0.4, -0.1, 0.2, 0.15, 0.25, -0.35};
        const T qdd[] = {-0.2, 0.1, 0.25, -0.3, 0.2, -0.15, 0.1, -0.25, 0.2};
        T articulus_tau[9]{};
        articulus::SingleWorkspace<T> workspace(articulus_model);
        articulus::rnea(articulus_model, q, qd, qdd, articulus_tau, workspace);

        pinocchio::Model pinocchio_model;
        const pinocchio::JointIndex pin_ball = pinocchio_model.addJoint(
            0, pinocchio::JointModelSpherical(), pinocchio::SE3::Identity(), "ball");
        pinocchio_model.appendBodyToJoint(
            pin_ball,
            pinocchio::Inertia(2.0, Eigen::Vector3d(0.1, -0.2, 0.3), Eigen::Matrix3d::Identity()));
        const pinocchio::JointIndex pin_free = pinocchio_model.addJoint(
            pin_ball,
            pinocchio::JointModelFreeFlyer(),
            pinocchio::SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.4, -0.1, 0.2)),
            "free");
        pinocchio_model.appendBodyToJoint(
            pin_free,
            pinocchio::Inertia(
                1.5, Eigen::Vector3d(-0.2, 0.15, 0.25),
                Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix()
                    * Eigen::DiagonalMatrix<double, 3>(0.4, 0.5, 0.6)
                    * Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix().transpose()));
        pinocchio::Data data(pinocchio_model);

        Eigen::VectorXd pin_q(11);
        pin_q << ball_rotation.x, ball_rotation.y, ball_rotation.z, ball_rotation.w,
            0.6, -0.3, 0.8,
            free_rotation.x, free_rotation.y, free_rotation.z, free_rotation.w;
        Eigen::VectorXd pin_qd(9);
        pin_qd << qd[0], qd[1], qd[2], qd[6], qd[7], qd[8], qd[3], qd[4], qd[5];
        Eigen::VectorXd pin_qdd(9);
        pin_qdd << qdd[0], qdd[1], qdd[2], qdd[6], qdd[7], qdd[8], qdd[3], qdd[4], qdd[5];
        const Eigen::VectorXd pin_tau = pinocchio::rnea(pinocchio_model, data, pin_q, pin_qd, pin_qdd);

        for (int i = 0; i < 3; ++i) {
            expect_near(articulus_tau[i], pin_tau[i], 1e-9, "spherical RNEA differs from Pinocchio");
        }
        for (int i = 0; i < 6; ++i) {
            const int articulus_index = i + 3;
            expect_near(
                articulus_tau[articulus_index],
                i < 3 ? pin_tau[i + 6] : pin_tau[i],
                1e-9,
                "free-joint RNEA differs from Pinocchio");
        }

        pinocchio::forwardKinematics(pinocchio_model, data, pin_q);
        const auto& ball_pose = data.oMi[pin_ball];
        const auto& free_pose = data.oMi[pin_free];
        const articulus::SE3<T>& articulus_ball_pose = workspace.pose[1];
        const articulus::SE3<T>& articulus_free_pose = workspace.pose[2];
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                expect_near(
                    articulus_ball_pose.rotation.matrix()(row, col), ball_pose.rotation()(row, col),
                    1e-12, "spherical FK differs from Pinocchio");
                expect_near(
                    articulus_free_pose.rotation.matrix()(row, col), free_pose.rotation()(row, col),
                    1e-12, "free-joint FK differs from Pinocchio");
            }
        }
        for (int row = 0; row < 3; ++row) {
            expect_near(
                articulus_ball_pose.translation[row], ball_pose.translation()[row],
                1e-12, "spherical translation differs from Pinocchio");
            expect_near(
                articulus_free_pose.translation[row], free_pose.translation()[row],
                1e-12, "free-joint translation differs from Pinocchio");
        }
    }

} // namespace

int main()
{
    try {
        const auto articulus_model = articulus::urdf::parse(robot_xml);
        articulus::SingleWorkspace<double> workspace(articulus_model);
        const double q[] = {0.3, -0.4};
        const double qd[] = {0.7, -0.2};
        const double qdd[] = {-0.1, 0.5};
        double articulus_tau[] = {0.0, 0.0};
        articulus::rnea(
            articulus_model, q, qd, qdd, articulus_tau, workspace);

        pinocchio::Model pinocchio_model;
        pinocchio::urdf::buildModelFromXML(robot_xml, pinocchio_model);
        pinocchio::Data data(pinocchio_model);
        Eigen::VectorXd pin_q(2);
        Eigen::VectorXd pin_qd(2);
        Eigen::VectorXd pin_qdd(2);
        pin_q << q[0], q[1];
        pin_qd << qd[0], qd[1];
        pin_qdd << qdd[0], qdd[1];
        const Eigen::VectorXd pin_tau = pinocchio::rnea(
            pinocchio_model, data, pin_q, pin_qd, pin_qdd);

        for (int i = 0; i < 2; ++i) {
            expect_near(articulus_tau[i], pin_tau[i], 1e-9, "RNEA differs from Pinocchio");
        }
        test_manifold_joints_against_pinocchio();
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus Pinocchio tests passed\n";
    return EXIT_SUCCESS;
}
