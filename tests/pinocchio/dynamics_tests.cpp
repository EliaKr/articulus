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

namespace articulus_test::pinocchio_dynamics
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

    void expect_motion_near(const articulus::SpatialMotion<double>& actual,
        const pinocchio::Motion& expected, double tolerance, const char* message)
    {
        for (int coordinate = 0; coordinate < 3; ++coordinate) {
            expect_near(
                actual.angular[coordinate], expected.angular()[coordinate], tolerance, message);
            expect_near(
                actual.linear[coordinate], expected.linear()[coordinate], tolerance, message);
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
        std::vector<T> local_frame_jacobian(6 * articulus_model.nv());
        std::vector<T> world_frame_jacobian(6 * articulus_model.nv());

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
                expect_motion_near(body_velocities[i + 1], pin_velocity, 3e-10,
                    "body velocity differs from Pinocchio");
                expect_motion_near(body_accelerations[i + 1], pin_acceleration, 3e-10,
                    "body acceleration differs from Pinocchio");
                const pinocchio::Motion pin_world_velocity = pinocchio::getVelocity(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL_WORLD_ALIGNED);
                const pinocchio::Motion pin_world_acceleration = pinocchio::getAcceleration(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL_WORLD_ALIGNED);
                expect_motion_near(world_body_velocities[i + 1], pin_world_velocity, 3e-10,
                    "world body velocity differs from Pinocchio");
                expect_motion_near(world_body_accelerations[i + 1], pin_world_acceleration, 3e-10,
                    "world body acceleration differs from Pinocchio");
            }
            const pinocchio::Motion pin_frame_velocity = pinocchio::getFrameVelocity(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL);
            const pinocchio::Motion pin_world_frame_velocity = pinocchio::getFrameVelocity(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL_WORLD_ALIGNED);
            const pinocchio::Motion pin_frame_acceleration = pinocchio::getFrameAcceleration(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL);
            const pinocchio::Motion pin_world_frame_acceleration = pinocchio::getFrameAcceleration(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL_WORLD_ALIGNED);
            expect_motion_near(frame_velocities[articulus_tip_frame], pin_frame_velocity, 3e-10,
                "frame velocity differs from Pinocchio");
            expect_motion_near(world_frame_velocities[articulus_tip_frame],
                pin_world_frame_velocity, 3e-10, "world frame velocity differs from Pinocchio");
            expect_motion_near(frame_accelerations[articulus_tip_frame], pin_frame_acceleration,
                3e-10, "frame acceleration differs from Pinocchio");
            expect_motion_near(world_frame_accelerations[articulus_tip_frame],
                pin_world_frame_acceleration, 3e-10,
                "world frame acceleration differs from Pinocchio");
            // RNEA above invalidates the workspace body-motion cache. Rebuild
            // the cached kinematics before exercising target-frame accessors.
            articulus::forward_frame_velocities(
                articulus_model, workspace, q.data(), v.data(), body_velocities.data());
            articulus::forward_frame_accelerations(articulus_model, workspace, q.data(), v.data(),
                a.data(), body_accelerations.data());
            expect_motion_near(
                articulus::frame_velocity(articulus_model, workspace, articulus_tip_frame),
                pin_frame_velocity, 3e-10, "target frame velocity differs from Pinocchio");
            expect_motion_near(articulus::frame_velocity(articulus_model, workspace,
                                   articulus_tip_frame, articulus::ReferenceFrame::World),
                pin_world_frame_velocity, 3e-10,
                "target world frame velocity differs from Pinocchio");
            expect_motion_near(
                articulus::frame_acceleration(articulus_model, workspace, articulus_tip_frame),
                pin_frame_acceleration, 3e-10, "target frame acceleration differs from Pinocchio");
            expect_motion_near(articulus::frame_acceleration(articulus_model, workspace,
                                   articulus_tip_frame, articulus::ReferenceFrame::World),
                pin_world_frame_acceleration, 3e-10,
                "target world frame acceleration differs from Pinocchio");
            expect_pose_near(workspace.frame_pose[articulus_tip_frame], data.oMf[pin_tip_frame],
                3e-11, "frame FK differs from Pinocchio");

            const Eigen::VectorXd pin_aba_a
                = pinocchio::aba(pinocchio_model, data, pin_q, pin_v, pin_tau);
            articulus::aba(
                articulus_model, workspace, q.data(), v.data(), tau.data(), aba_a.data());
            for (int coordinate = 0; coordinate < articulus_model.nv(); ++coordinate) {
                expect_near(
                    aba_a[coordinate], pin_aba_a[coordinate], 3e-9, "ABA differs from Pinocchio");
            }

            pinocchio::computeJointJacobians(pinocchio_model, data, pin_q);
            articulus::compute_jacobians(articulus_model, workspace, q.data());
            std::vector<T> cached_local_jacobian(
                static_cast<std::size_t>(6) * articulus_model.nv());
            for (std::size_t i = 0; i < pin_joints.size(); ++i) {
                const Eigen::MatrixXd pin_local = pinocchio::getJointJacobian(
                    pinocchio_model, data, pin_joints[i], pinocchio::LOCAL);
                articulus::body_jacobian(articulus_model, workspace, static_cast<int>(i + 1),
                    cached_local_jacobian.data(), articulus::ReferenceFrame::Local);
                for (int column = 0; column < articulus_model.nv(); ++column) {
                    expect_near(cached_local_jacobian[6 * column + 0], pin_local(3, column), 3e-10,
                        "full-tree angular-x Jacobian differs from Pinocchio");
                    expect_near(cached_local_jacobian[6 * column + 1], pin_local(4, column), 3e-10,
                        "full-tree angular-y Jacobian differs from Pinocchio");
                    expect_near(cached_local_jacobian[6 * column + 2], pin_local(5, column), 3e-10,
                        "full-tree angular-z Jacobian differs from Pinocchio");
                    expect_near(cached_local_jacobian[6 * column + 3], pin_local(0, column), 3e-10,
                        "full-tree linear-x Jacobian differs from Pinocchio");
                    expect_near(cached_local_jacobian[6 * column + 4], pin_local(1, column), 3e-10,
                        "full-tree linear-y Jacobian differs from Pinocchio");
                    expect_near(cached_local_jacobian[6 * column + 5], pin_local(2, column), 3e-10,
                        "full-tree linear-z Jacobian differs from Pinocchio");
                }
            }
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
            articulus::frame_jacobian(articulus_model, workspace, q.data(), articulus_tip_frame,
                local_frame_jacobian.data(), articulus::ReferenceFrame::Local);
            articulus::frame_jacobian(articulus_model, workspace, q.data(), articulus_tip_frame,
                world_frame_jacobian.data(), articulus::ReferenceFrame::World);
            const Eigen::MatrixXd pin_local_frame = pinocchio::getFrameJacobian(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL);
            const Eigen::MatrixXd pin_world_frame = pinocchio::getFrameJacobian(
                pinocchio_model, data, pin_tip_frame, pinocchio::LOCAL_WORLD_ALIGNED);
            for (int column = 0; column < articulus_model.nv(); ++column) {
                expect_near(local_frame_jacobian[6 * column + 0], pin_local_frame(3, column), 3e-10,
                    "local frame angular-x Jacobian differs from Pinocchio");
                expect_near(local_frame_jacobian[6 * column + 1], pin_local_frame(4, column), 3e-10,
                    "local frame angular-y Jacobian differs from Pinocchio");
                expect_near(local_frame_jacobian[6 * column + 2], pin_local_frame(5, column), 3e-10,
                    "local frame angular-z Jacobian differs from Pinocchio");
                expect_near(local_frame_jacobian[6 * column + 3], pin_local_frame(0, column), 3e-10,
                    "local frame linear-x Jacobian differs from Pinocchio");
                expect_near(local_frame_jacobian[6 * column + 4], pin_local_frame(1, column), 3e-10,
                    "local frame linear-y Jacobian differs from Pinocchio");
                expect_near(local_frame_jacobian[6 * column + 5], pin_local_frame(2, column), 3e-10,
                    "local frame linear-z Jacobian differs from Pinocchio");
                expect_near(world_frame_jacobian[6 * column + 0], pin_world_frame(3, column), 3e-10,
                    "world frame angular-x Jacobian differs from Pinocchio");
                expect_near(world_frame_jacobian[6 * column + 1], pin_world_frame(4, column), 3e-10,
                    "world frame angular-y Jacobian differs from Pinocchio");
                expect_near(world_frame_jacobian[6 * column + 2], pin_world_frame(5, column), 3e-10,
                    "world frame angular-z Jacobian differs from Pinocchio");
                expect_near(world_frame_jacobian[6 * column + 3], pin_world_frame(0, column), 3e-10,
                    "world frame linear-x Jacobian differs from Pinocchio");
                expect_near(world_frame_jacobian[6 * column + 4], pin_world_frame(1, column), 3e-10,
                    "world frame linear-y Jacobian differs from Pinocchio");
                expect_near(world_frame_jacobian[6 * column + 5], pin_world_frame(2, column), 3e-10,
                    "world frame linear-z Jacobian differs from Pinocchio");
            }
        }
    }

    void run() { test_random_scalar_chain_against_pinocchio(); }

} // namespace articulus_test::pinocchio_dynamics
