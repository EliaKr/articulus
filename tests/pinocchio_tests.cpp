#include "go2_fixture.hpp"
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

        const articulus::SE3<T> tip_placement { articulus::SO3<T>::exp({ 0.1, -0.15, 0.2 }),
            { 0.3, -0.2, 0.4 } };
        const int articulus_tip_frame = articulus_model.add_frame("tip", 8, tip_placement);
        const pinocchio::FrameIndex pin_tip_frame
            = pinocchio_model.addFrame(pinocchio::Frame("tip", pin_parent,
                pinocchio::SE3(
                    to_eigen(tip_placement.rotation.matrix()), to_eigen(tip_placement.translation)),
                pinocchio::OP_FRAME));

        expect(articulus_model.nq() == pinocchio_model.nq
                && articulus_model.nv() == pinocchio_model.nv,
            "random scalar model dimensions differ from Pinocchio");
        articulus::Workspace<T> workspace(articulus_model);
        pinocchio::Data data(pinocchio_model);
        std::vector<T> q(articulus_model.nq());
        std::vector<T> v(articulus_model.nv());
        std::vector<T> a(articulus_model.nv());
        std::vector<T> tau(articulus_model.nv());
        std::vector<T> aba_a(articulus_model.nv());
        std::vector<articulus::SpatialMotion<T>> body_velocities(articulus_model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> world_body_velocities(
            articulus_model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> body_accelerations(articulus_model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> world_body_accelerations(
            articulus_model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> frame_velocities(articulus_model.num_frames());
        std::vector<articulus::SpatialMotion<T>> world_frame_velocities(
            articulus_model.num_frames());
        std::vector<articulus::SpatialMotion<T>> frame_accelerations(articulus_model.num_frames());
        std::vector<articulus::SpatialMotion<T>> world_frame_accelerations(
            articulus_model.num_frames());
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
            articulus::forward_frame_velocities(
                articulus_model, workspace, q.data(), v.data(), body_velocities.data());
            articulus::forward_frame_velocities(articulus_model, workspace, q.data(), v.data(),
                world_body_velocities.data(), static_cast<articulus::SpatialMotion<T>*>(nullptr),
                articulus::ReferenceFrame::World);
            articulus::update_frame_velocities(articulus_model, workspace, frame_velocities.data(),
                articulus::ReferenceFrame::Local);
            articulus::update_frame_velocities(articulus_model, workspace,
                world_frame_velocities.data(), articulus::ReferenceFrame::World);
            articulus::forward_frame_accelerations(articulus_model, workspace, q.data(), v.data(),
                a.data(), body_accelerations.data(),
                static_cast<articulus::SpatialMotion<T>*>(nullptr),
                articulus::ReferenceFrame::Local);
            articulus::forward_frame_accelerations(articulus_model, workspace, q.data(), v.data(),
                a.data(), world_body_accelerations.data(),
                static_cast<articulus::SpatialMotion<T>*>(nullptr),
                articulus::ReferenceFrame::World);
            articulus::update_frame_accelerations(articulus_model, workspace,
                frame_accelerations.data(), articulus::ReferenceFrame::Local);
            articulus::update_frame_accelerations(articulus_model, workspace,
                world_frame_accelerations.data(), articulus::ReferenceFrame::World);
            articulus::update_frames(articulus_model, workspace);
            articulus::rnea(articulus_model, workspace, q.data(), v.data(), a.data(), tau.data());

            Eigen::VectorXd pin_q(articulus_model.nq());
            Eigen::VectorXd pin_v(articulus_model.nv());
            Eigen::VectorXd pin_a(articulus_model.nv());
            for (int i = 0; i < articulus_model.nq(); ++i) {
                pin_q[i] = q[i];
                pin_v[i] = v[i];
                pin_a[i] = a[i];
            }

            const T dt = 0.01;
            std::vector<T> next_configuration(articulus_model.nq());
            std::vector<T> configuration_difference(articulus_model.nv());
            std::vector<T> midpoint_configuration(articulus_model.nq());
            articulus::integrate(
                articulus_model, q.data(), v.data(), dt, next_configuration.data());
            const Eigen::VectorXd pin_next
                = pinocchio::integrate(pinocchio_model, pin_q, pin_v * dt);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(next_configuration[coordinate], pin_next[coordinate], 3e-12,
                    "configuration integration differs from Pinocchio");
            }
            articulus::difference(articulus_model, q.data(), next_configuration.data(),
                configuration_difference.data());
            const Eigen::VectorXd pin_difference
                = pinocchio::difference(pinocchio_model, pin_q, pin_next);
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(configuration_difference[coordinate], pin_difference[coordinate], 3e-12,
                    "configuration difference differs from Pinocchio");
            }
            articulus::interpolate(articulus_model, q.data(), next_configuration.data(), T(0.5),
                midpoint_configuration.data());
            const Eigen::VectorXd pin_midpoint
                = pinocchio::interpolate(pinocchio_model, pin_q, pin_next, 0.5);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(midpoint_configuration[coordinate], pin_midpoint[coordinate], 3e-12,
                    "configuration interpolation differs from Pinocchio");
            }
            expect_near(articulus::distance(articulus_model, q.data(), next_configuration.data()),
                pinocchio::distance(pinocchio_model, pin_q, pin_next), 3e-12,
                "configuration distance differs from Pinocchio");
            pinocchio::forwardKinematics(pinocchio_model, data, pin_q, pin_v, pin_a);
            pinocchio::updateFramePlacements(pinocchio_model, data);
            const Eigen::VectorXd pin_tau
                = pinocchio::rnea(pinocchio_model, data, pin_q, pin_v, pin_a);
            for (int i = 0; i < articulus_model.nv(); ++i) {
                expect_near(tau[i], pin_tau[i], 3e-9, "random scalar RNEA differs from Pinocchio");
            }
            for (std::size_t i = 0; i < pin_joints.size(); ++i) {
                expect_pose_near(workspace.pose[i + 1], data.oMi[pin_joints[i]], 3e-11,
                    "random scalar FK differs from Pinocchio");
                const pinocchio::Motion pin_velocity = pinocchio::getVelocity(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL);
                const pinocchio::Motion pin_acceleration = pinocchio::getAcceleration(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL);
                expect_near(body_velocities[i + 1].angular.x, pin_velocity.angular()[0], 3e-10,
                    "body angular velocity differs from Pinocchio");
                expect_near(body_velocities[i + 1].angular.y, pin_velocity.angular()[1], 3e-10,
                    "body angular velocity differs from Pinocchio");
                expect_near(body_velocities[i + 1].angular.z, pin_velocity.angular()[2], 3e-10,
                    "body angular velocity differs from Pinocchio");
                const pinocchio::Motion pin_world_velocity = pinocchio::getVelocity(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL_WORLD_ALIGNED);
                const pinocchio::Motion pin_world_acceleration = pinocchio::getAcceleration(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL_WORLD_ALIGNED);
                expect_near(world_body_velocities[i + 1].linear.x, pin_world_velocity.linear()[0],
                    3e-10, "world linear velocity differs from Pinocchio");
                expect_near(world_body_velocities[i + 1].linear.y, pin_world_velocity.linear()[1],
                    3e-10, "world linear velocity differs from Pinocchio");
                expect_near(world_body_velocities[i + 1].linear.z, pin_world_velocity.linear()[2],
                    3e-10, "world linear velocity differs from Pinocchio");
                expect_near(body_accelerations[i + 1].linear.x, pin_acceleration.linear()[0], 3e-10,
                    "body linear acceleration differs from Pinocchio");
                expect_near(body_accelerations[i + 1].linear.y, pin_acceleration.linear()[1], 3e-10,
                    "body linear acceleration differs from Pinocchio");
                expect_near(body_accelerations[i + 1].linear.z, pin_acceleration.linear()[2], 3e-10,
                    "body linear acceleration differs from Pinocchio");
                expect_near(world_body_accelerations[i + 1].angular.x,
                    pin_world_acceleration.angular()[0], 3e-10,
                    "world angular acceleration differs from Pinocchio");
                expect_near(world_body_accelerations[i + 1].angular.y,
                    pin_world_acceleration.angular()[1], 3e-10,
                    "world angular acceleration differs from Pinocchio");
                expect_near(world_body_accelerations[i + 1].angular.z,
                    pin_world_acceleration.angular()[2], 3e-10,
                    "world angular acceleration differs from Pinocchio");
            }
            const pinocchio::Motion pin_frame_velocity = pinocchio::getFrameVelocity(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL);
            const pinocchio::Motion pin_world_frame_velocity = pinocchio::getFrameVelocity(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL_WORLD_ALIGNED);
            const pinocchio::Motion pin_frame_acceleration = pinocchio::getFrameAcceleration(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL);
            const pinocchio::Motion pin_world_frame_acceleration = pinocchio::getFrameAcceleration(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL_WORLD_ALIGNED);
            expect_pose_near(workspace.frame_pose[articulus_tip_frame], data.oMf[pin_tip_frame],
                3e-11, "frame FK differs from Pinocchio");
            expect_near(frame_velocities[articulus_tip_frame].linear.x,
                pin_frame_velocity.linear()[0], 3e-10,
                "frame linear velocity differs from Pinocchio");
            expect_near(frame_velocities[articulus_tip_frame].linear.y,
                pin_frame_velocity.linear()[1], 3e-10,
                "frame linear velocity differs from Pinocchio");
            expect_near(frame_velocities[articulus_tip_frame].linear.z,
                pin_frame_velocity.linear()[2], 3e-10,
                "frame linear velocity differs from Pinocchio");
            expect_near(world_frame_velocities[articulus_tip_frame].angular.z,
                pin_world_frame_velocity.angular()[2], 3e-10,
                "world frame angular velocity differs from Pinocchio");
            expect_near(frame_accelerations[articulus_tip_frame].angular.x,
                pin_frame_acceleration.angular()[0], 3e-10,
                "frame angular acceleration differs from Pinocchio");
            expect_near(world_frame_accelerations[articulus_tip_frame].linear.y,
                pin_world_frame_acceleration.linear()[1], 3e-10,
                "world frame linear acceleration differs from Pinocchio");

            const Eigen::VectorXd pin_aba_a
                = pinocchio::aba(pinocchio_model, data, pin_q, pin_v, pin_tau);
            articulus::aba(
                articulus_model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(
                    aba_a[coordinate], pin_aba_a[coordinate], 3e-9, "ABA differs from Pinocchio");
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

    void test_go2_against_pinocchio()
    {
        using T = double;
        const std::string xml = read_file(articulus_test::go2_urdf_path());

        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = false;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        articulus::Model<T> articulus_model
            = articulus::urdf::load_file(articulus_test::go2_urdf_path(), options);

        pinocchio::Model pinocchio_model;
        pinocchio::urdf::buildModelFromXML(xml, pinocchio_model);
        articulus_model.set_gravity({ 0.0, 0.0, -9.81 });
        pinocchio_model.gravity = Eigen::Vector3d(0.0, 0.0, -9.81);

        expect(articulus_model.num_bodies() == 29, "Go2 Articulus body count");
        expect(articulus_model.nq() == 12 && articulus_model.nv() == 12
                && articulus_model.nq() == pinocchio_model.nq
                && articulus_model.nv() == pinocchio_model.nv,
            "Go2 model dimensions differ from Pinocchio");

        pinocchio::Data pinocchio_data(pinocchio_model);
        articulus::Workspace<T> workspace(articulus_model);
        std::vector<articulus::SE3<T>> poses(articulus_model.num_bodies());
        std::vector<T> q(articulus_model.nq());
        std::vector<T> v(articulus_model.nv());
        std::vector<T> a(articulus_model.nv());
        std::vector<T> tau(articulus_model.nv());
        std::vector<T> pin_q(pinocchio_model.nq);
        std::vector<T> pin_v(pinocchio_model.nv);
        std::vector<T> pin_a(pinocchio_model.nv);
        std::vector<T> aba_a(articulus_model.nv());
        std::vector<T> integrated_q(articulus_model.nq());
        std::vector<T> configuration_difference(articulus_model.nv());
        std::vector<T> midpoint_q(articulus_model.nq());
        std::vector<T> random_q(articulus_model.nq());
        std::vector<articulus::SpatialForce<T>> external_forces(articulus_model.num_bodies());
        std::vector<pinocchio::Force> pin_external(
            static_cast<std::size_t>(pinocchio_model.njoints), pinocchio::Force::Zero());
        std::vector<T> external_tau(articulus_model.nv());

        const std::array<T, 12> nominal_q
            = { 0.1, -0.4, -1.2, -0.15, -0.5, -1.3, 0.2, -0.35, -1.1, -0.25, -0.45, -1.0 };
        std::mt19937_64 generator(0x6b2f4c19ULL);
        std::uniform_real_distribution<T> velocity_distribution(-3.0, 3.0);
        std::uniform_real_distribution<T> acceleration_distribution(-4.0, 4.0);

        articulus::neutral(articulus_model, random_q.data());
        expect(articulus::is_configuration_valid(articulus_model, random_q.data()),
            "Go2 neutral configuration is invalid");
        for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
            const T lower = articulus_model.lower_q_limits()[coordinate];
            const T upper = articulus_model.upper_q_limits()[coordinate];
            expect_near(random_q[coordinate], lower * T(0.5) + upper * T(0.5), 1e-12,
                "Go2 neutral configuration is not at the limit midpoint");
        }
        articulus::zero(articulus_model, random_q.data());
        for (const T value : random_q) {
            expect_near(value, 0.0, 0.0, "Go2 zero configuration is not zero");
        }
        for (int iteration = 0; iteration < 128; ++iteration) {
            articulus::random_configuration(articulus_model, generator, random_q.data());
            expect(articulus::is_configuration_valid(articulus_model, random_q.data()),
                "Go2 random configuration is invalid");
        }

        for (int iteration = 0; iteration < 48; ++iteration) {
            std::array<T, 12> q_values { };
            for (std::size_t i = 0; i < q_values.size(); ++i) {
                if (iteration == 0) {
                    q_values[i] = 0.0;
                } else if (iteration == 1) {
                    q_values[i] = nominal_q[i];
                } else if (iteration == 2 || iteration == 3) {
                    const int body
                        = articulus_model.body_index(articulus_test::go2_actuated_links[i]);
                    const T limit = iteration == 2
                        ? articulus_model.lower_q_limits()[articulus_model.q_index()[body]]
                        : articulus_model.upper_q_limits()[articulus_model.q_index()[body]];
                    q_values[i] = limit + (iteration == 2 ? 1e-6 : -1e-6);
                } else {
                    const int body
                        = articulus_model.body_index(articulus_test::go2_actuated_links[i]);
                    const int qi = articulus_model.q_index()[body];
                    std::uniform_real_distribution<T> q_distribution(
                        articulus_model.lower_q_limits()[qi] + 1e-6,
                        articulus_model.upper_q_limits()[qi] - 1e-6);
                    q_values[i] = q_distribution(generator);
                }
            }

            std::fill(q.begin(), q.end(), T { });
            std::fill(v.begin(), v.end(), T { });
            std::fill(a.begin(), a.end(), T { });
            std::fill(pin_q.begin(), pin_q.end(), T { });
            std::fill(pin_v.begin(), pin_v.end(), T { });
            std::fill(pin_a.begin(), pin_a.end(), T { });
            std::fill(
                external_forces.begin(), external_forces.end(), articulus::SpatialForce<T> { });
            std::fill(pin_external.begin(), pin_external.end(), pinocchio::Force::Zero());

            for (std::size_t i = 0; i < articulus_test::go2_actuated_links.size(); ++i) {
                const int body = articulus_model.body_index(articulus_test::go2_actuated_links[i]);
                const pinocchio::JointIndex pin_joint = pinocchio_model.getJointId(
                    std::string(articulus_test::go2_actuated_links[i]) + "_joint");
                const T q_value = q_values[i];
                const T v_value = iteration == 0 ? 0.0 : velocity_distribution(generator);
                const T a_value = iteration == 0 ? 0.0 : acceleration_distribution(generator);
                q[articulus_model.q_index()[body]] = q_value;
                v[articulus_model.v_index()[body]] = v_value;
                a[articulus_model.v_index()[body]] = a_value;
                pin_q[pinocchio_model.idx_qs[pin_joint]] = q_value;
                pin_v[pinocchio_model.idx_vs[pin_joint]] = v_value;
                pin_a[pinocchio_model.idx_vs[pin_joint]] = a_value;
            }

            const T dt = 1e-3;
            articulus::integrate(articulus_model, q.data(), v.data(), dt, integrated_q.data());
            const Eigen::VectorXd pin_integrated_q = pinocchio::integrate(pinocchio_model,
                Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                Eigen::Map<const Eigen::VectorXd>(pin_v.data(), pin_v.size()) * dt);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(integrated_q[coordinate], pin_integrated_q[coordinate], 3e-12,
                    "Go2 configuration integration differs from Pinocchio");
            }
            articulus::difference(
                articulus_model, q.data(), integrated_q.data(), configuration_difference.data());
            const Eigen::VectorXd pin_configuration_difference = pinocchio::difference(
                pinocchio_model, Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                pin_integrated_q);
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(configuration_difference[coordinate],
                    pin_configuration_difference[coordinate], 3e-12,
                    "Go2 configuration difference differs from Pinocchio");
            }
            articulus::interpolate(
                articulus_model, q.data(), integrated_q.data(), T(0.25), midpoint_q.data());
            const Eigen::VectorXd pin_midpoint = pinocchio::interpolate(pinocchio_model,
                Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()), pin_integrated_q,
                0.25);
            for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                expect_near(midpoint_q[coordinate], pin_midpoint[coordinate], 3e-12,
                    "Go2 configuration interpolation differs from Pinocchio");
            }
            expect_near(articulus::distance(articulus_model, q.data(), integrated_q.data()),
                pinocchio::distance(pinocchio_model,
                    Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                    pin_integrated_q),
                3e-12, "Go2 configuration distance differs from Pinocchio");

            for (std::size_t i = 0; i < articulus_test::go2_actuated_links.size(); ++i) {
                const char* link = articulus_test::go2_actuated_links[i];
                const int body = articulus_model.body_index(link);
                const pinocchio::JointIndex pin_joint
                    = pinocchio_model.getJointId(std::string(link) + "_joint");
                const articulus::SpatialForce<T> force {
                    { 0.002 * static_cast<T>(i) * (iteration + 1), -0.01 * q_values[i % 12],
                        0.015 * v[i % v.size()] },
                    { -0.02 * a[i % 12], 0.01 * static_cast<T>(iteration),
                        0.005 * static_cast<T>(i) },
                };
                external_forces[body] = force;
                pin_external[pin_joint]
                    = pinocchio::Force(to_eigen(force.force), to_eigen(force.torque));
            }

            articulus::forward_kinematics(articulus_model, workspace, q.data(), poses.data());
            pinocchio::forwardKinematics(pinocchio_model, pinocchio_data,
                Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()));
            pinocchio::framesForwardKinematics(pinocchio_model, pinocchio_data,
                Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()));
            for (const char* link : articulus_test::go2_links) {
                const int body = articulus_model.body_index(link);
                const pinocchio::FrameIndex pin_frame
                    = pinocchio_model.getFrameId(link, pinocchio::BODY);
                expect_pose_near(poses[body], pinocchio_data.oMf[pin_frame], 5e-11,
                    "Go2 FK differs from Pinocchio");
            }

            articulus::rnea(articulus_model, workspace, q.data(), v.data(), a.data(), tau.data());
            const Eigen::VectorXd pin_tau = pinocchio::rnea(pinocchio_model, pinocchio_data,
                Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                Eigen::Map<const Eigen::VectorXd>(pin_v.data(), pin_v.size()),
                Eigen::Map<const Eigen::VectorXd>(pin_a.data(), pin_a.size()));
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(
                    tau[coordinate], pin_tau[coordinate], 5e-9, "Go2 RNEA differs from Pinocchio");
            }
            const Eigen::VectorXd pin_aba_a = pinocchio::aba(pinocchio_model, pinocchio_data,
                Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                Eigen::Map<const Eigen::VectorXd>(pin_v.data(), pin_v.size()), pin_tau);
            articulus::aba(
                articulus_model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(aba_a[coordinate], pin_aba_a[coordinate], 5e-8,
                    "Go2 ABA differs from Pinocchio");
            }

            articulus::rnea(articulus_model, workspace, q.data(), v.data(), a.data(),
                external_forces.data(), external_tau.data());
            const Eigen::VectorXd pin_external_tau_vector = pinocchio::rnea(pinocchio_model,
                pinocchio_data, Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                Eigen::Map<const Eigen::VectorXd>(pin_v.data(), pin_v.size()),
                Eigen::Map<const Eigen::VectorXd>(pin_a.data(), pin_a.size()), pin_external);
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(external_tau[coordinate], pin_external_tau_vector[coordinate], 5e-9,
                    "Go2 external-force RNEA differs from Pinocchio");
            }
            const Eigen::VectorXd pin_external_a = pinocchio::aba(pinocchio_model, pinocchio_data,
                Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                Eigen::Map<const Eigen::VectorXd>(pin_v.data(), pin_v.size()),
                pin_external_tau_vector, pin_external);
            articulus::aba(articulus_model, workspace, q.data(), v.data(), external_tau.data(),
                external_forces.data(), aba_a.data());
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(aba_a[coordinate], pin_external_a[coordinate], 5e-8,
                    "Go2 external-force ABA differs from Pinocchio");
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
        test_go2_against_pinocchio();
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
