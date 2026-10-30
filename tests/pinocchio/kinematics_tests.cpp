#include "../support/go2_fixture.hpp"
#include "../support/pinocchio_center_of_mass.hpp"
#include "../support/pinocchio_go2.hpp"
#include "../support/pinocchio_manifold_joints.hpp"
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

    // Go2 body poses on every link against Pinocchio's body frames.
    void test_go2_forward_kinematics()
    {
        using T = double;
        const pinocchio_go2::Models models = pinocchio_go2::load_models();
        const auto& articulus_model = models.model;
        const auto& pinocchio_model = models.pin_model;
        pinocchio::Data pinocchio_data(pinocchio_model);
        articulus::Workspace<T> workspace(articulus_model);
        std::vector<articulus::SE3<T>> poses(articulus_model.num_bodies());
        for (const pinocchio_go2::State& state : pinocchio_go2::make_states(models)) {
            articulus::forward_kinematics(articulus_model, workspace, state.q.data(), poses.data());
            pinocchio::forwardKinematics(
                pinocchio_model, pinocchio_data, pinocchio_go2::map(state.pin_q));
            pinocchio::framesForwardKinematics(
                pinocchio_model, pinocchio_data, pinocchio_go2::map(state.pin_q));
            for (const char* link : articulus_test::go2_links) {
                const int body = articulus_model.body_index(link);
                const pinocchio::FrameIndex pin_frame
                    = pinocchio_model.getFrameId(link, pinocchio::BODY);
                expect_pose_near(poses[body], pinocchio_data.oMf[pin_frame], 5e-11,
                    "Go2 FK differs from Pinocchio");
            }
        }
    }

    // Go2 body Jacobian time derivatives of the actuated links against Pinocchio.
    void test_go2_jacobian_derivatives()
    {
        const pinocchio_go2::Models models = pinocchio_go2::load_models();
        const auto& articulus_model = models.model;
        const auto& pinocchio_model = models.pin_model;
        for (const pinocchio_go2::State& state : pinocchio_go2::make_states(models)) {
            pinocchio_com::Comparison comparison { articulus_model, pinocchio_model, { }, { }, { },
                { }, 1e-8 };
            for (const char* link : articulus_test::go2_actuated_links) {
                comparison.bodies.push_back({ articulus_model.body_index(link),
                    pinocchio_model.getJointId(std::string(link) + "_joint") });
            }
            pinocchio_com::compare_jacobian_derivatives(comparison, state.q, state.v,
                pinocchio_go2::map(state.pin_q), pinocchio_go2::map(state.pin_v), "Go2");
        }
    }

    // Body poses, and body velocities and accelerations in Local and LocalWorldAligned, on the
    // spherical/free model.
    void test_manifold_joints_kinematics()
    {
        using T = double;
        const pinocchio_manifold::Comparison c = pinocchio_manifold::make_comparison();
        const auto& articulus_model = c.model;
        const auto& pinocchio_model = c.pin_model;
        const auto pin_ball = c.pin_ball;
        const auto pin_free = c.pin_free;
        const T* q = c.q.data();
        const T* v = c.v.data();
        const T* a = c.a.data();
        const auto& pin_q = c.pin_q;
        const auto& pin_v = c.pin_v;
        const auto& pin_a = c.pin_a;
        articulus::Workspace<T> workspace(articulus_model);
        pinocchio::Data data(pinocchio_model);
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

        std::array<articulus::SpatialMotion<T>, 3> body_velocities { };
        std::array<articulus::SpatialMotion<T>, 3> world_body_velocities { };
        std::array<articulus::SpatialMotion<T>, 3> body_accelerations { };
        std::array<articulus::SpatialMotion<T>, 3> world_body_accelerations { };
        articulus::forward_frame_velocities(
            articulus_model, workspace, q, v, body_velocities.data());
        articulus::forward_frame_velocities(articulus_model, workspace, q, v,
            world_body_velocities.data(), static_cast<articulus::SpatialMotion<T>*>(nullptr),
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::forward_frame_accelerations(
            articulus_model, workspace, q, v, a, body_accelerations.data());
        articulus::forward_frame_accelerations(articulus_model, workspace, q, v, a,
            world_body_accelerations.data(), static_cast<articulus::SpatialMotion<T>*>(nullptr),
            articulus::ReferenceFrame::LocalWorldAligned);
        pinocchio::forwardKinematics(pinocchio_model, data, pin_q, pin_v, pin_a);
        for (const auto [body, pin_joint] : std::array<std::pair<int, pinocchio::JointIndex>, 2> { {
                 { 1, pin_ball },
                 { 2, pin_free },
             } }) {
            const pinocchio::Motion pin_velocity
                = pinocchio::getVelocity(pinocchio_model, data, pin_joint, pinocchio::LOCAL);
            const pinocchio::Motion pin_world_velocity = pinocchio::getVelocity(
                pinocchio_model, data, pin_joint, pinocchio::LOCAL_WORLD_ALIGNED);
            const pinocchio::Motion pin_acceleration
                = pinocchio::getAcceleration(pinocchio_model, data, pin_joint, pinocchio::LOCAL);
            const pinocchio::Motion pin_world_acceleration = pinocchio::getAcceleration(
                pinocchio_model, data, pin_joint, pinocchio::LOCAL_WORLD_ALIGNED);
            expect_motion_near(body_velocities[body], pin_velocity, 1e-11,
                "manifold body velocity differs from Pinocchio");
            expect_motion_near(world_body_velocities[body], pin_world_velocity, 1e-11,
                "manifold world body velocity differs from Pinocchio");
            expect_motion_near(body_accelerations[body], pin_acceleration, 1e-11,
                "manifold body acceleration differs from Pinocchio");
            expect_motion_near(world_body_accelerations[body], pin_world_acceleration, 1e-11,
                "manifold world body acceleration differs from Pinocchio");
        }
    }

    // Local and LocalWorldAligned body Jacobians on the spherical/free model.
    void test_manifold_joints_jacobians()
    {
        using T = double;
        const pinocchio_manifold::Comparison c = pinocchio_manifold::make_comparison();
        const auto& articulus_model = c.model;
        const auto& pinocchio_model = c.pin_model;
        const auto pin_ball = c.pin_ball;
        const auto pin_free = c.pin_free;
        const T* q = c.q.data();
        const auto& pin_q = c.pin_q;
        articulus::Workspace<T> workspace(articulus_model);
        pinocchio::Data data(pinocchio_model);
        pinocchio::computeJointJacobians(pinocchio_model, data, pin_q);
        std::array<T, 54> local_jacobian { };
        std::array<T, 54> world_jacobian { };
        for (const auto [body, pin_joint] : std::array<std::pair<int, pinocchio::JointIndex>, 2> { {
                 { 1, pin_ball },
                 { 2, pin_free },
             } }) {
            articulus::body_jacobian(articulus_model, workspace, q, body, local_jacobian.data(),
                articulus::ReferenceFrame::Local);
            articulus::body_jacobian(articulus_model, workspace, q, body, world_jacobian.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            const Eigen::MatrixXd pin_local
                = pinocchio::getJointJacobian(pinocchio_model, data, pin_joint, pinocchio::LOCAL);
            const Eigen::MatrixXd pin_world = pinocchio::getJointJacobian(
                pinocchio_model, data, pin_joint, pinocchio::LOCAL_WORLD_ALIGNED);
            for (int column = 0; column < 9; ++column) {
                const int pin_column = column < 3 ? column : (column < 6 ? column + 3 : column - 3);
                expect_near(local_jacobian[6 * column + 0], pin_local(3, pin_column), 1e-11,
                    "manifold local angular-x Jacobian differs from Pinocchio");
                expect_near(local_jacobian[6 * column + 1], pin_local(4, pin_column), 1e-11,
                    "manifold local angular-y Jacobian differs from Pinocchio");
                expect_near(local_jacobian[6 * column + 2], pin_local(5, pin_column), 1e-11,
                    "manifold local angular-z Jacobian differs from Pinocchio");
                expect_near(local_jacobian[6 * column + 3], pin_local(0, pin_column), 1e-11,
                    "manifold local linear-x Jacobian differs from Pinocchio");
                expect_near(local_jacobian[6 * column + 4], pin_local(1, pin_column), 1e-11,
                    "manifold local linear-y Jacobian differs from Pinocchio");
                expect_near(local_jacobian[6 * column + 5], pin_local(2, pin_column), 1e-11,
                    "manifold local linear-z Jacobian differs from Pinocchio");
                expect_near(world_jacobian[6 * column + 0], pin_world(3, pin_column), 1e-11,
                    "manifold world angular-x Jacobian differs from Pinocchio");
                expect_near(world_jacobian[6 * column + 1], pin_world(4, pin_column), 1e-11,
                    "manifold world angular-y Jacobian differs from Pinocchio");
                expect_near(world_jacobian[6 * column + 2], pin_world(5, pin_column), 1e-11,
                    "manifold world angular-z Jacobian differs from Pinocchio");
                expect_near(world_jacobian[6 * column + 3], pin_world(0, pin_column), 1e-11,
                    "manifold world linear-x Jacobian differs from Pinocchio");
                expect_near(world_jacobian[6 * column + 4], pin_world(1, pin_column), 1e-11,
                    "manifold world linear-y Jacobian differs from Pinocchio");
                expect_near(world_jacobian[6 * column + 5], pin_world(2, pin_column), 1e-11,
                    "manifold world linear-z Jacobian differs from Pinocchio");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "random_scalar_chain_kinematics", [] { test_random_scalar_chain_kinematics(); } },
            { "go2_forward_kinematics", [] { test_go2_forward_kinematics(); } },
            { "go2_jacobian_derivatives", [] { test_go2_jacobian_derivatives(); } },
            { "manifold_joints_kinematics", [] { test_manifold_joints_kinematics(); } },
            { "manifold_joints_jacobians", [] { test_manifold_joints_jacobians(); } },
        };
    }

} // namespace articulus_test::pinocchio_kinematics
