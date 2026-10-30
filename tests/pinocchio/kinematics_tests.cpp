#include "../support/go2_fixture.hpp"
#include "../support/pinocchio_center_of_mass.hpp"
#include "../support/pinocchio_random_chain.hpp"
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
#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_kinematics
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

    // Articulus Jacobians are column-major 6 x nv blocks with angular rows first;
    // Pinocchio puts the linear rows first.
    void expect_jacobian_near(const std::vector<double>& actual, const Eigen::MatrixXd& expected,
        double tolerance, const char* message)
    {
        for (int column = 0; column < expected.cols(); ++column) {
            for (int row = 0; row < 3; ++row) {
                expect_near(
                    actual[6 * column + row], expected(3 + row, column), tolerance, message);
                expect_near(
                    actual[6 * column + 3 + row], expected(row, column), tolerance, message);
            }
        }
    }

    struct ReferencePair
    {
        articulus::ReferenceFrame articulus_reference;
        pinocchio::ReferenceFrame pinocchio_reference;
        const char* name;
    };

    // World is Pinocchio's world-origin WORLD convention; LocalWorldAligned is
    // LOCAL_WORLD_ALIGNED.
    const std::array<ReferencePair, 3> reference_pairs = { {
        { articulus::ReferenceFrame::Local, pinocchio::LOCAL, "local" },
        { articulus::ReferenceFrame::LocalWorldAligned, pinocchio::LOCAL_WORLD_ALIGNED,
            "local-world-aligned" },
        { articulus::ReferenceFrame::World, pinocchio::WORLD, "world" },
    } };

    void test_random_scalar_chain_kinematics()
    {
        using T = double;
        std::mt19937_64 generator(0x2b7e1516ULL);
        const pinocchio_chain::RandomChain chain = pinocchio_chain::make_random_chain(generator);
        const articulus::Model<T>& model = chain.model;
        const pinocchio::Model& pin_model = chain.pin_model;
        const int nv = model.nv();
        const int tip = chain.tip_frame;

        articulus::Workspace<T> workspace(model);
        pinocchio::Data data(pin_model);
        std::vector<T> q(model.nq());
        std::vector<T> v(nv);
        std::vector<T> a(nv);
        std::vector<articulus::SE3<T>> body_poses(model.num_bodies());
        std::vector<articulus::SE3<T>> frame_poses(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> body_motions(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> frame_motions(model.num_frames());
        std::vector<T> jacobian(static_cast<std::size_t>(6) * nv);

        for (int iteration = 0; iteration < 64; ++iteration) {
            pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, a);
            Eigen::VectorXd pin_q(model.nq());
            Eigen::VectorXd pin_v(nv);
            Eigen::VectorXd pin_a(nv);
            for (int i = 0; i < model.nq(); ++i) {
                pin_q[i] = q[i];
                pin_v[i] = v[i];
                pin_a[i] = a[i];
            }

            // Poses.
            pinocchio::forwardKinematics(pin_model, data, pin_q, pin_v, pin_a);
            pinocchio::updateFramePlacements(pin_model, data);
            articulus::forward_frame_kinematics(
                model, workspace, q.data(), body_poses.data(), frame_poses.data());
            for (std::size_t i = 0; i < chain.pin_joints.size(); ++i) {
                expect_pose_near(body_poses[i + 1], data.oMi[chain.pin_joints[i]], 3e-11,
                    "random scalar FK differs from Pinocchio");
            }
            expect_pose_near(frame_poses[tip], data.oMf[chain.pin_tip_frame], 3e-11,
                "random scalar frame FK differs from Pinocchio");

            // Velocities and accelerations, all reference frames.
            for (const ReferencePair& reference : reference_pairs) {
                const std::string label = reference.name;
                articulus::forward_frame_velocities(model, workspace, q.data(), v.data(),
                    body_motions.data(), frame_motions.data(), reference.articulus_reference);
                for (std::size_t i = 0; i < chain.pin_joints.size(); ++i) {
                    expect_motion_near(body_motions[i + 1],
                        pinocchio::getVelocity(
                            pin_model, data, chain.pin_joints[i], reference.pinocchio_reference),
                        3e-10, (label + " body velocity differs from Pinocchio").c_str());
                }
                const pinocchio::Motion pin_frame_velocity = pinocchio::getFrameVelocity(
                    pin_model, data, chain.pin_tip_frame, reference.pinocchio_reference);
                expect_motion_near(frame_motions[tip], pin_frame_velocity, 3e-10,
                    (label + " frame velocity differs from Pinocchio").c_str());
                expect_motion_near(
                    articulus::frame_velocity(model, workspace, tip, reference.articulus_reference),
                    pin_frame_velocity, 3e-10,
                    (label + " target frame velocity differs from Pinocchio").c_str());

                articulus::forward_frame_accelerations(model, workspace, q.data(), v.data(),
                    a.data(), body_motions.data(), frame_motions.data(),
                    reference.articulus_reference);
                for (std::size_t i = 0; i < chain.pin_joints.size(); ++i) {
                    expect_motion_near(body_motions[i + 1],
                        pinocchio::getAcceleration(
                            pin_model, data, chain.pin_joints[i], reference.pinocchio_reference),
                        3e-10, (label + " body acceleration differs from Pinocchio").c_str());
                }
                const pinocchio::Motion pin_frame_acceleration = pinocchio::getFrameAcceleration(
                    pin_model, data, chain.pin_tip_frame, reference.pinocchio_reference);
                expect_motion_near(frame_motions[tip], pin_frame_acceleration, 3e-10,
                    (label + " frame acceleration differs from Pinocchio").c_str());
                expect_motion_near(articulus::frame_acceleration(
                                       model, workspace, tip, reference.articulus_reference),
                    pin_frame_acceleration, 3e-10,
                    (label + " target frame acceleration differs from Pinocchio").c_str());
            }

            // Jacobians: target-specific, and the full-tree cache.
            pinocchio::computeJointJacobians(pin_model, data, pin_q);
            pinocchio::updateFramePlacements(pin_model, data);
            for (const ReferencePair& reference : reference_pairs) {
                const std::string label = reference.name;
                for (std::size_t i = 0; i < chain.pin_joints.size(); ++i) {
                    articulus::body_jacobian(model, workspace, q.data(), static_cast<int>(i + 1),
                        jacobian.data(), reference.articulus_reference);
                    expect_jacobian_near(jacobian,
                        pinocchio::getJointJacobian(
                            pin_model, data, chain.pin_joints[i], reference.pinocchio_reference),
                        3e-10, (label + " body Jacobian differs from Pinocchio").c_str());
                }
                articulus::frame_jacobian(model, workspace, q.data(), tip, jacobian.data(),
                    reference.articulus_reference);
                expect_jacobian_near(jacobian,
                    pinocchio::getFrameJacobian(
                        pin_model, data, chain.pin_tip_frame, reference.pinocchio_reference),
                    3e-10, (label + " frame Jacobian differs from Pinocchio").c_str());
            }
            {
                pinocchio_com::Comparison comparison { model, pin_model, { }, { }, { }, { }, 1e-9 };
                for (std::size_t i = 0; i < chain.pin_joints.size(); ++i) {
                    comparison.bodies.push_back({ static_cast<int>(i + 1), chain.pin_joints[i] });
                }
                comparison.frames.push_back({ tip, chain.pin_tip_frame });
                pinocchio_com::compare_jacobian_derivatives(
                    comparison, q, v, pin_q, pin_v, "random scalar chain");
            }
            articulus::compute_jacobians(model, workspace, q.data());
            for (const ReferencePair& reference : reference_pairs) {
                const std::string label = reference.name;
                for (std::size_t i = 0; i < chain.pin_joints.size(); ++i) {
                    articulus::body_jacobian(model, workspace, static_cast<int>(i + 1),
                        jacobian.data(), reference.articulus_reference);
                    expect_jacobian_near(jacobian,
                        pinocchio::getJointJacobian(
                            pin_model, data, chain.pin_joints[i], reference.pinocchio_reference),
                        3e-10, (label + " full-tree Jacobian differs from Pinocchio").c_str());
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
        pinocchio_model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);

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

            {
                pinocchio_com::Comparison comparison { articulus_model, pinocchio_model, { }, { },
                    { }, { }, 1e-8 };
                for (const char* link : articulus_test::go2_actuated_links) {
                    comparison.bodies.push_back({ articulus_model.body_index(link),
                        pinocchio_model.getJointId(std::string(link) + "_joint") });
                }
                pinocchio_com::compare_jacobian_derivatives(comparison, q, v,
                    Eigen::Map<const Eigen::VectorXd>(pin_q.data(), pin_q.size()),
                    Eigen::Map<const Eigen::VectorXd>(pin_v.data(), pin_v.size()), "Go2");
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

    TestCases cases()
    {
        return {
            { "go2", [] { test_go2_against_pinocchio(); } },
            { "random_scalar_chain_kinematics", [] { test_random_scalar_chain_kinematics(); } },
        };
    }

} // namespace articulus_test::pinocchio_kinematics
