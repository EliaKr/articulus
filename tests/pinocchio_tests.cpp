#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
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

    void expect(bool condition, const char* message)
    {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    void expect_near(double a, double b, double tolerance, const char* message)
    {
        if (std::abs(a - b) > tolerance) {
            throw std::runtime_error(message);
        }
    }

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

    void test_random_scalar_chain_against_pinocchio()
    {
        using T = double;
        articulus::Model<T> articulus_model;
        articulus_model.add_root("root");
        articulus_model.set_gravity({ 0.8, -1.7, -9.3 });

        pinocchio::Model pinocchio_model;
        pinocchio_model.gravity = Eigen::Vector3d(0.8, -1.7, -9.3);

        const std::array<articulus::Vec3<T>, 3> axes = {
            articulus::Vec3<T> { 1.0, 0.0, 0.0 },
            articulus::Vec3<T> { 0.0, 1.0, 0.0 },
            articulus::Vec3<T> { 0.0, 0.0, 1.0 },
        };
        std::vector<bool> revolute;
        std::vector<pinocchio::JointIndex> pin_joints;
        std::mt19937_64 generator(0x4c9f8d21ULL);
        std::uniform_real_distribution<T> angle_distribution(-0.8, 0.8);
        std::uniform_real_distribution<T> translation_distribution(-0.7, 0.7);
        std::uniform_real_distribution<T> state_distribution(-2.0, 2.0);

        pinocchio::JointIndex pin_parent = 0;
        for (int i = 0; i < 8; ++i) {
            const int axis_index = i % 3;
            const bool is_revolute = i % 3 != 2;
            const articulus::Vec3<T> axis = axes[axis_index];
            const articulus::SE3<T> placement {
                articulus::SO3<T>::exp({ angle_distribution(generator),
                    angle_distribution(generator), angle_distribution(generator) }),
                { translation_distribution(generator), translation_distribution(generator),
                    translation_distribution(generator) }
            };
            const articulus::Mat3<T> inertia_com { 0.8 + 0.1 * i, 0.02, 0.01, 0.02, 1.0 + 0.1 * i,
                0.03, 0.01, 0.03, 1.2 + 0.1 * i };
            const auto inertia = articulus::SpatialInertia<T>::from_com(
                0.7 + 0.15 * i, { 0.1 * i, -0.03 * i, 0.02 * i }, inertia_com);
            if (is_revolute) {
                articulus_model.add_body("body" + std::to_string(i), i,
                    articulus::JointModel<T>::revolute(axis), placement, inertia);
            } else {
                articulus_model.add_body("body" + std::to_string(i), i,
                    articulus::JointModel<T>::prismatic(axis), placement, inertia);
            }

            pinocchio::JointIndex pin_joint;
            if (is_revolute) {
                if (axis_index == 0) {
                    pin_joint = pinocchio_model.addJoint(pin_parent, pinocchio::JointModelRX(),
                        pinocchio::SE3(
                            to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                        "joint" + std::to_string(i));
                } else if (axis_index == 1) {
                    pin_joint = pinocchio_model.addJoint(pin_parent, pinocchio::JointModelRY(),
                        pinocchio::SE3(
                            to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                        "joint" + std::to_string(i));
                } else {
                    pin_joint = pinocchio_model.addJoint(pin_parent, pinocchio::JointModelRZ(),
                        pinocchio::SE3(
                            to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                        "joint" + std::to_string(i));
                }
            } else if (axis_index == 0) {
                pin_joint = pinocchio_model.addJoint(pin_parent, pinocchio::JointModelPX(),
                    pinocchio::SE3(
                        to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                    "joint" + std::to_string(i));
            } else if (axis_index == 1) {
                pin_joint = pinocchio_model.addJoint(pin_parent, pinocchio::JointModelPY(),
                    pinocchio::SE3(
                        to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                    "joint" + std::to_string(i));
            } else {
                pin_joint = pinocchio_model.addJoint(pin_parent, pinocchio::JointModelPZ(),
                    pinocchio::SE3(
                        to_eigen(placement.rotation.matrix()), to_eigen(placement.translation)),
                    "joint" + std::to_string(i));
            }
            pinocchio_model.appendBodyToJoint(pin_joint,
                pinocchio::Inertia(0.7 + 0.15 * i, Eigen::Vector3d(0.1 * i, -0.03 * i, 0.02 * i),
                    to_eigen(inertia_com)));
            pin_joints.push_back(pin_joint);
            revolute.push_back(is_revolute);
            pin_parent = pin_joint;
        }

        expect(articulus_model.nq() == pinocchio_model.nq
                && articulus_model.nv() == pinocchio_model.nv,
            "random scalar model dimensions differ from Pinocchio");
        articulus::Workspace<T> workspace(articulus_model);
        pinocchio::Data data(pinocchio_model);
        std::vector<T> q(articulus_model.nq());
        std::vector<T> v(articulus_model.nv());
        std::vector<T> a(articulus_model.nv());
        std::vector<T> tau(articulus_model.nv());
        std::vector<T> local_jacobian(6 * articulus_model.nv());
        std::vector<T> world_jacobian(6 * articulus_model.nv());

        for (int iteration = 0; iteration < 64; ++iteration) {
            for (int i = 0; i < articulus_model.nq(); ++i) {
                if (iteration == 0) {
                    q[i] = 0.0;
                } else if (iteration == 1 && revolute[i]) {
                    q[i] = i % 2 == 0 ? articulus::math::constants<double>::pi
                            - articulus::math::constants<double>::finite_difference_step
                                      : -articulus::math::constants<double>::pi
                            + articulus::math::constants<double>::finite_difference_step;
                } else {
                    q[i] = state_distribution(generator);
                }
                v[i] = state_distribution(generator);
                a[i] = state_distribution(generator);
            }
            articulus::forward_kinematics(articulus_model, workspace, q.data());
            articulus::rnea(articulus_model, workspace, q.data(), v.data(), a.data(), tau.data());

            Eigen::VectorXd pin_q(articulus_model.nq());
            Eigen::VectorXd pin_v(articulus_model.nv());
            Eigen::VectorXd pin_a(articulus_model.nv());
            for (int i = 0; i < articulus_model.nq(); ++i) {
                pin_q[i] = q[i];
                pin_v[i] = v[i];
                pin_a[i] = a[i];
            }
            pinocchio::forwardKinematics(pinocchio_model, data, pin_q);
            const Eigen::VectorXd pin_tau
                = pinocchio::rnea(pinocchio_model, data, pin_q, pin_v, pin_a);
            for (int i = 0; i < articulus_model.nv(); ++i) {
                expect_near(tau[i], pin_tau[i], 3e-9, "random scalar RNEA differs from Pinocchio");
            }
            for (std::size_t i = 0; i < pin_joints.size(); ++i) {
                expect_pose_near(workspace.pose[i + 1], data.oMi[pin_joints[i]], 3e-11,
                    "random scalar FK differs from Pinocchio");
            }

            pinocchio::computeJointJacobians(pinocchio_model, data, pin_q);
            for (std::size_t i = 0; i < pin_joints.size(); ++i) {
                articulus::body_jacobian(articulus_model, workspace, q.data(),
                    static_cast<int>(i + 1), local_jacobian.data(),
                    articulus::ReferenceFrame::Local);
                articulus::body_jacobian(articulus_model, workspace, q.data(),
                    static_cast<int>(i + 1), world_jacobian.data(),
                    articulus::ReferenceFrame::World);
                const Eigen::MatrixXd pin_local = pinocchio::getJointJacobian(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL);
                const Eigen::MatrixXd pin_world = pinocchio::getJointJacobian(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL_WORLD_ALIGNED);
                for (int column = 0; column < articulus_model.nv(); ++column) {
                    expect_near(local_jacobian[6 * column + 0], pin_local(3, column), 3e-10,
                        "local angular-x Jacobian differs from Pinocchio");
                    expect_near(local_jacobian[6 * column + 1], pin_local(4, column), 3e-10,
                        "local angular-y Jacobian differs from Pinocchio");
                    expect_near(local_jacobian[6 * column + 2], pin_local(5, column), 3e-10,
                        "local angular-z Jacobian differs from Pinocchio");
                    expect_near(local_jacobian[6 * column + 3], pin_local(0, column), 3e-10,
                        "local linear-x Jacobian differs from Pinocchio");
                    expect_near(local_jacobian[6 * column + 4], pin_local(1, column), 3e-10,
                        "local linear-y Jacobian differs from Pinocchio");
                    expect_near(local_jacobian[6 * column + 5], pin_local(2, column), 3e-10,
                        "local linear-z Jacobian differs from Pinocchio");
                    expect_near(world_jacobian[6 * column + 0], pin_world(3, column), 3e-10,
                        "world angular-x Jacobian differs from Pinocchio");
                    expect_near(world_jacobian[6 * column + 1], pin_world(4, column), 3e-10,
                        "world angular-y Jacobian differs from Pinocchio");
                    expect_near(world_jacobian[6 * column + 2], pin_world(5, column), 3e-10,
                        "world angular-z Jacobian differs from Pinocchio");
                    expect_near(world_jacobian[6 * column + 3], pin_world(0, column), 3e-10,
                        "world linear-x Jacobian differs from Pinocchio");
                    expect_near(world_jacobian[6 * column + 4], pin_world(1, column), 3e-10,
                        "world linear-y Jacobian differs from Pinocchio");
                    expect_near(world_jacobian[6 * column + 5], pin_world(2, column), 3e-10,
                        "world linear-z Jacobian differs from Pinocchio");
                }
            }
        }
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
            0.6,
            -0.3,
            0.8,
            free_rotation.w,
            free_rotation.x,
            free_rotation.y,
            free_rotation.z,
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

} // namespace

int main()
{
    try {
        const auto articulus_model = articulus::urdf::parse(robot_xml);
        articulus::Workspace<double> workspace(articulus_model);
        const double q[] = { 0.3, -0.4 };
        const double v[] = { 0.7, -0.2 };
        const double a[] = { -0.1, 0.5 };
        double articulus_tau[] = { 0.0, 0.0 };
        articulus::rnea(articulus_model, workspace, q, v, a, articulus_tau);

        pinocchio::Model pinocchio_model;
        pinocchio::urdf::buildModelFromXML(robot_xml, pinocchio_model);
        pinocchio::Data data(pinocchio_model);
        Eigen::VectorXd pin_q(2);
        Eigen::VectorXd pin_v(2);
        Eigen::VectorXd pin_a(2);
        pin_q << q[0], q[1];
        pin_v << v[0], v[1];
        pin_a << a[0], a[1];
        const Eigen::VectorXd pin_tau = pinocchio::rnea(pinocchio_model, data, pin_q, pin_v, pin_a);

        for (int i = 0; i < 2; ++i) {
            expect_near(articulus_tau[i], pin_tau[i], 1e-9, "RNEA differs from Pinocchio");
        }

        using T = double;
        const std::array<articulus::SpatialForce<T>, 3> external_forces = {
            articulus::SpatialForce<T> { },
            articulus::SpatialForce<T> { { 0.0, 0.0, 0.4 }, { 0.2, -0.1, 0.3 } },
            articulus::SpatialForce<T> { { -0.3, 0.25, 0.15 }, { -0.4, 0.2, 0.1 } },
        };
        double articulus_external_tau[2] { };
        articulus::rnea(
            articulus_model, workspace, q, v, a, external_forces.data(), articulus_external_tau);

        std::vector<pinocchio::Force> pin_external(
            static_cast<std::size_t>(pinocchio_model.njoints), pinocchio::Force::Zero());
        for (int body = 1; body < 3; ++body) {
            pin_external[body] = pinocchio::Force(
                to_eigen(external_forces[body].force), to_eigen(external_forces[body].torque));
        }
        const Eigen::VectorXd pin_external_tau
            = pinocchio::rnea(pinocchio_model, data, pin_q, pin_v, pin_a, pin_external);
        for (int i = 0; i < 2; ++i) {
            expect_near(articulus_external_tau[i], pin_external_tau[i], 1e-9,
                "RNEA external forces differ from Pinocchio");
        }
        test_se3_log_against_pinocchio();
        test_manifold_joints_against_pinocchio();
        test_random_scalar_chain_against_pinocchio();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus Pinocchio tests passed\n";
    return EXIT_SUCCESS;
}
