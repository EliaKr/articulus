#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/principal_axis_model.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_kinematics
{

    void test_frames_and_kinematics()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const int link = model.add_body("link", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity());
        const int tool = model.add_frame(
            "tool", link, articulus::SE3<T> { articulus::SO3<T>::identity(), { 1.0, 0.0, 0.0 } });
        const int sensor = model.add_frame(
            "sensor", 0, articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.0, 0.0, 0.5 } });
        expect(model.num_bodies() == 2 && model.num_frames() == 2, "frame counts");
        expect(model.frame_index("tool") == tool && model.frame_index("sensor") == sensor,
            "frame indices");
        expect(model.nq() == 1 && model.nv() == 1, "frames do not change state dimensions");

        const T q[] = { 1.5707963267948966 };
        articulus::Workspace<T> workspace(model);
        articulus::forward_kinematics(model, workspace, q);
        articulus::update_frames(model, workspace);
        expect_near(workspace.frame_pose[tool].translation.x, 0.0, 1e-12, "tool pose x");
        expect_near(workspace.frame_pose[tool].translation.y, 1.0, 1e-12, "tool pose y");
        expect_near(workspace.frame_pose[sensor].translation.z, 0.5, 1e-12, "sensor pose z");

        articulus::SE3<T> body_poses[2] { };
        articulus::SE3<T> frame_poses[2] { };
        articulus::forward_frame_kinematics(model, workspace, q, body_poses, frame_poses);
        expect_near(frame_poses[tool].translation.y, 1.0, 1e-12, "combined tool pose y");

        const T v[] = { 0.4 };
        const T a[] = { -0.25 };

        articulus::SE3<T> split_body_poses[2] { };
        articulus::SE3<T> split_frame_poses[2] { };
        articulus::Workspace<T> split_pose_workspace(model);
        articulus::forward_kinematics(model, split_pose_workspace, q, split_body_poses);
        articulus::update_frames(model, split_pose_workspace, split_frame_poses);

        articulus::SE3<T> combined_body_poses[2] { };
        articulus::SE3<T> combined_frame_poses[2] { };
        articulus::Workspace<T> combined_pose_workspace(model);
        articulus::forward_frame_kinematics(
            model, combined_pose_workspace, q, combined_body_poses, combined_frame_poses);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_pose_near(split_body_poses[body], combined_body_poses[body], 1e-12,
                "split and combined body poses differ");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_pose_near(split_frame_poses[frame], combined_frame_poses[frame], 1e-12,
                "split and combined frame poses differ");
        }

        articulus::SpatialMotion<T> split_body_velocities[2] { };
        articulus::SpatialMotion<T> split_frame_velocities[2] { };
        articulus::SpatialMotion<T> split_world_frame_velocities[2] { };
        articulus::SpatialMotion<T> combined_body_velocities[2] { };
        articulus::SpatialMotion<T> combined_frame_velocities[2] { };
        articulus::Workspace<T> split_velocity_workspace(model);
        articulus::forward_velocities(model, split_velocity_workspace, q, v, split_body_velocities);
        const articulus::SpatialMotion<T> target_frame_velocity
            = articulus::frame_velocity(model, split_velocity_workspace, tool);
        const articulus::SpatialMotion<T> target_world_frame_velocity = articulus::frame_velocity(
            model, split_velocity_workspace, tool, articulus::ReferenceFrame::LocalWorldAligned);
        articulus::update_frame_velocities(model, split_velocity_workspace, split_frame_velocities);
        articulus::update_frame_velocities(model, split_velocity_workspace,
            split_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);
        expect_motion_near(target_frame_velocity, split_frame_velocities[tool], 1e-12,
            "target frame velocity differs from all-frame update");
        expect_motion_near(target_world_frame_velocity, split_world_frame_velocities[tool], 1e-12,
            "target world frame velocity differs from all-frame update");
        articulus::Workspace<T> combined_velocity_workspace(model);
        articulus::forward_frame_velocities(model, combined_velocity_workspace, q, v,
            combined_body_velocities, combined_frame_velocities);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(split_body_velocities[body], combined_body_velocities[body], 1e-12,
                "split and combined body velocities differ");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_motion_near(split_frame_velocities[frame], combined_frame_velocities[frame],
                1e-12, "split and combined frame velocities differ");
        }

        articulus::SpatialMotion<T> split_world_body_velocities[2] { };
        articulus::SpatialMotion<T> combined_world_body_velocities[2] { };
        articulus::SpatialMotion<T> combined_world_frame_velocities[2] { };
        articulus::Workspace<T> split_world_velocity_workspace(model);
        articulus::forward_velocities(model, split_world_velocity_workspace, q, v,
            split_world_body_velocities, articulus::ReferenceFrame::LocalWorldAligned);
        articulus::update_frame_velocities(model, split_world_velocity_workspace,
            split_world_frame_velocities, articulus::ReferenceFrame::LocalWorldAligned);
        articulus::Workspace<T> combined_world_velocity_workspace(model);
        articulus::forward_frame_velocities(model, combined_world_velocity_workspace, q, v,
            combined_world_body_velocities, combined_world_frame_velocities,
            articulus::ReferenceFrame::LocalWorldAligned);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(split_world_body_velocities[body],
                combined_world_body_velocities[body], 1e-12,
                "split and combined world body velocities differ");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_motion_near(split_world_frame_velocities[frame],
                combined_world_frame_velocities[frame], 1e-12,
                "split and combined world frame velocities differ");
        }

        articulus::SpatialMotion<T> split_body_accelerations[2] { };
        articulus::SpatialMotion<T> split_frame_accelerations[2] { };
        articulus::SpatialMotion<T> split_world_frame_accelerations[2] { };
        articulus::SpatialMotion<T> combined_body_accelerations[2] { };
        articulus::SpatialMotion<T> combined_frame_accelerations[2] { };
        articulus::Workspace<T> split_acceleration_workspace(model);
        articulus::forward_accelerations(
            model, split_acceleration_workspace, q, v, a, split_body_accelerations);
        const articulus::SpatialMotion<T> target_frame_acceleration
            = articulus::frame_acceleration(model, split_acceleration_workspace, tool);
        const articulus::SpatialMotion<T> target_world_frame_acceleration
            = articulus::frame_acceleration(model, split_acceleration_workspace, tool,
                articulus::ReferenceFrame::LocalWorldAligned);
        articulus::update_frame_accelerations(
            model, split_acceleration_workspace, split_frame_accelerations);
        articulus::update_frame_accelerations(model, split_acceleration_workspace,
            split_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
        expect_motion_near(target_frame_acceleration, split_frame_accelerations[tool], 1e-12,
            "target frame acceleration differs from all-frame update");
        expect_motion_near(target_world_frame_acceleration, split_world_frame_accelerations[tool],
            1e-12, "target world frame acceleration differs from all-frame update");
        articulus::Workspace<T> combined_acceleration_workspace(model);
        articulus::forward_frame_accelerations(model, combined_acceleration_workspace, q, v, a,
            combined_body_accelerations, combined_frame_accelerations);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(split_body_accelerations[body], combined_body_accelerations[body],
                1e-12, "split and combined body accelerations differ");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_motion_near(split_frame_accelerations[frame],
                combined_frame_accelerations[frame], 1e-12,
                "split and combined frame accelerations differ");
        }

        articulus::SpatialMotion<T> split_world_body_accelerations[2] { };
        articulus::SpatialMotion<T> combined_world_body_accelerations[2] { };
        articulus::SpatialMotion<T> combined_world_frame_accelerations[2] { };
        articulus::Workspace<T> split_world_acceleration_workspace(model);
        articulus::forward_accelerations(model, split_world_acceleration_workspace, q, v, a,
            split_world_body_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
        articulus::update_frame_accelerations(model, split_world_acceleration_workspace,
            split_world_frame_accelerations, articulus::ReferenceFrame::LocalWorldAligned);
        articulus::Workspace<T> combined_world_acceleration_workspace(model);
        articulus::forward_frame_accelerations(model, combined_world_acceleration_workspace, q, v,
            a, combined_world_body_accelerations, combined_world_frame_accelerations,
            articulus::ReferenceFrame::LocalWorldAligned);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(split_world_body_accelerations[body],
                combined_world_body_accelerations[body], 1e-12,
                "split and combined world body accelerations differ");
        }
        for (int frame = 0; frame < model.num_frames(); ++frame) {
            expect_motion_near(split_world_frame_accelerations[frame],
                combined_world_frame_accelerations[frame], 1e-12,
                "split and combined world frame accelerations differ");
        }

        const articulus::Model<float> float_model = model.cast<float>();
        expect(float_model.num_frames() == 2 && float_model.frame_index("tool") == tool,
            "cast preserves frames");
    }

    // World transports the motion to the world origin: with target pose (R, p)
    // the linear part is R v + p x (R w), and Jacobian columns contract with v
    // to the same world-origin velocity.
    void test_world_reference_frame()
    {
        using T = double;
        using articulus::ReferenceFrame;
        articulus::Model<T> model;
        model.add_root();
        const int first
            = model.add_body("first", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, -0.2, 0.1 } });
        const int second
            = model.add_body("second", first, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { 1.0, 0.5, 0.0 } });
        const int tool = model.add_frame(
            "tool", second, articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.2, 0.0, 0.7 } });

        const T q[] = { 0.6, -0.9 };
        const T v[] = { 0.4, 1.3 };
        const T a[] = { -0.25, 0.8 };
        articulus::Workspace<T> workspace(model);
        articulus::SE3<T> body_poses[3] { };
        articulus::SE3<T> frame_poses[1] { };
        articulus::forward_frame_kinematics(model, workspace, q, body_poses, frame_poses);

        const auto expected_world
            = [](const articulus::SpatialMotion<T>& aligned, const articulus::SE3<T>& pose) {
                  return articulus::SpatialMotion<T> { aligned.angular,
                      aligned.linear + pose.translation.cross(aligned.angular) };
              };

        articulus::SpatialMotion<T> aligned_bodies[3] { };
        articulus::SpatialMotion<T> world_bodies[3] { };
        articulus::SpatialMotion<T> aligned_frames[1] { };
        articulus::SpatialMotion<T> world_frames[1] { };
        articulus::forward_frame_velocities(model, workspace, q, v, aligned_bodies, aligned_frames,
            ReferenceFrame::LocalWorldAligned);
        articulus::forward_frame_velocities(
            model, workspace, q, v, world_bodies, world_frames, ReferenceFrame::World);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(world_bodies[body],
                expected_world(aligned_bodies[body], body_poses[body]), 1e-12,
                "world body velocity");
        }
        expect_motion_near(world_frames[0], expected_world(aligned_frames[0], frame_poses[0]),
            1e-12, "world frame velocity");
        expect_motion_near(articulus::frame_velocity(model, workspace, tool, ReferenceFrame::World),
            world_frames[0], 1e-12, "target world frame velocity");

        articulus::forward_frame_accelerations(model, workspace, q, v, a, aligned_bodies,
            aligned_frames, ReferenceFrame::LocalWorldAligned);
        articulus::forward_frame_accelerations(
            model, workspace, q, v, a, world_bodies, world_frames, ReferenceFrame::World);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_motion_near(world_bodies[body],
                expected_world(aligned_bodies[body], body_poses[body]), 1e-12,
                "world body acceleration");
        }
        expect_motion_near(world_frames[0], expected_world(aligned_frames[0], frame_poses[0]),
            1e-12, "world frame acceleration");

        // J_world v equals the world-origin velocity of the target.
        articulus::forward_frame_velocities(
            model, workspace, q, v, world_bodies, world_frames, ReferenceFrame::World);
        T body_jacobian[12] { };
        T frame_jacobian[12] { };
        articulus::body_jacobian(model, workspace, q, second, body_jacobian, ReferenceFrame::World);
        articulus::frame_jacobian(model, workspace, q, tool, frame_jacobian, ReferenceFrame::World);
        for (int row = 0; row < 6; ++row) {
            const T body_actual = body_jacobian[row] * v[0] + body_jacobian[6 + row] * v[1];
            const T frame_actual = frame_jacobian[row] * v[0] + frame_jacobian[6 + row] * v[1];
            const auto pick = [row](const articulus::SpatialMotion<T>& m) {
                return row < 3 ? (row == 0          ? m.angular.x
                                         : row == 1 ? m.angular.y
                                                    : m.angular.z)
                               : (row == 3          ? m.linear.x
                                         : row == 4 ? m.linear.y
                                                    : m.linear.z);
            };
            expect_near(body_actual, pick(world_bodies[second]), 1e-12, "world body Jacobian * v");
            expect_near(frame_actual, pick(world_frames[0]), 1e-12, "world frame Jacobian * v");
        }
    }

    // Rotations about an exact coordinate axis (or its negation) take a
    // specialised kinematics path selected by a tag set when the joint is built.
    void test_axis_kind_classification()
    {
        using articulus::AxisKind;
        using articulus::Vec3;
        expect(articulus::RevoluteJoint<double> { }.axis_kind == AxisKind::X,
            "default revolute joint is about +X");
        const struct
        {
            Vec3<double> axis;
            AxisKind kind;
        } cases[] = {
            { { 1.0, 0.0, 0.0 }, AxisKind::X },
            { { -1.0, 0.0, 0.0 }, AxisKind::X },
            { { 0.0, 1.0, 0.0 }, AxisKind::Y },
            { { 0.0, -1.0, 0.0 }, AxisKind::Y },
            { { 0.0, 0.0, 1.0 }, AxisKind::Z },
            { { 0.0, 0.0, -1.0 }, AxisKind::Z },
            { { 2.0, 0.0, 0.0 }, AxisKind::X },
            { { 0.0, 0.0, -0.5 }, AxisKind::Z },
            { { 1.0, 1e-12, 0.0 }, AxisKind::Generic },
            { { 1.0, 1.0, 0.0 }, AxisKind::Generic },
            { { 0.3, -0.5, 0.8 }, AxisKind::Generic },
        };
        for (const auto& item : cases) {
            expect(articulus::RevoluteJoint<double>(item.axis).axis_kind == item.kind,
                "revolute axis classification");
            expect(articulus::ContinuousRotationJoint<double>(item.axis).axis_kind == item.kind,
                "continuous rotation axis classification");
            expect(articulus::RevoluteJoint<double>(item.axis).cast<float>().axis_kind == item.kind
                    || item.kind == AxisKind::Generic,
                "axis classification survives a precision cast");
        }
    }

    // The specialised composition must equal the general one (Xtree composed
    // with the axis-angle pose) for every axis sign and a range of angles, and
    // must also agree with the same joint forced onto the general path.
    template <class T> void check_axis_compose_matches_general(double tolerance)
    {
        std::mt19937_64 generator(31415);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        const auto random_vec = [&](double scale) {
            return articulus::Vec3<T> { static_cast<T>(scale * unit(generator)),
                static_cast<T>(scale * unit(generator)), static_cast<T>(scale * unit(generator)) };
        };
        const articulus::Vec3<T> axes[6]
            = { { T(1), T(0), T(0) }, { T(-1), T(0), T(0) }, { T(0), T(1), T(0) },
                  { T(0), T(-1), T(0) }, { T(0), T(0), T(1) }, { T(0), T(0), T(-1) } };
        const T angles[] = { T(-3.0), T(-0.4), T(0), T(0.7), T(2.9) };
        for (const auto& axis : axes) {
            for (const T angle : angles) {
                const articulus::SpatialTransform<T> Xtree {
                    articulus::SO3<T>::exp(random_vec(2.0)).matrix(), random_vec(1.0)
                };
                const articulus::RevoluteJoint<T> joint(axis);
                articulus::RevoluteJoint<T> forced_general = joint;
                forced_general.axis_kind = articulus::AxisKind::Generic;
                const auto fast = joint.compose(Xtree, &angle);
                const auto general
                    = articulus::SpatialTransform<T>::compose_joint(Xtree, joint.pose(&angle));
                const auto forced = forced_general.compose(Xtree, &angle);
                for (int entry = 0; entry < 9; ++entry) {
                    expect_near(fast.E.v[entry], general.E.v[entry], tolerance,
                        "axis-aligned Xup matches the general composition");
                    expect_near(fast.E.v[entry], forced.E.v[entry], tolerance,
                        "axis-aligned Xup matches the forced general path");
                }
                expect_near(fast.r.x, general.r.x, tolerance, "axis-aligned Xup translation x");
                expect_near(fast.r.y, general.r.y, tolerance, "axis-aligned Xup translation y");
                expect_near(fast.r.z, general.r.z, tolerance, "axis-aligned Xup translation z");
            }
        }
    }

    // End to end: a chain with exactly axis-aligned joints (specialised path) and
    // the same chain with every axis tilted by a tiny amount (general path) must
    // give the same poses, dynamics, and Jacobians up to the size of the tilt.
    template <class T> void check_axis_aligned_model_matches_tilted(double tolerance)
    {
        const T tilt = std::is_same_v<T, float> ? T(1e-6) : T(1e-9);
        const articulus::Model<T> aligned = articulus_test::make_principal_axis_model<T>();
        const articulus::Model<T> general = articulus_test::make_principal_axis_model<T>(tilt);
        articulus::Workspace<T> aligned_workspace(aligned);
        articulus::Workspace<T> general_workspace(general);
        const int nq = aligned.nq();
        const int nv = aligned.nv();
        const int bodies = aligned.num_bodies();
        std::mt19937_64 generator(2024);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<T> q(static_cast<std::size_t>(nq));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            for (auto* values : { &q, &v, &a, &tau }) {
                for (auto& value : *values) {
                    value = static_cast<T>(2.5 * unit(generator));
                }
            }
            std::vector<articulus::SE3<T>> poses_a(static_cast<std::size_t>(bodies));
            std::vector<articulus::SE3<T>> poses_g(static_cast<std::size_t>(bodies));
            articulus::forward_kinematics(aligned, aligned_workspace, q.data(), poses_a.data());
            articulus::forward_kinematics(general, general_workspace, q.data(), poses_g.data());
            for (int body = 0; body < bodies; ++body) {
                expect_pose_near(poses_a[static_cast<std::size_t>(body)],
                    poses_g[static_cast<std::size_t>(body)], static_cast<T>(tolerance),
                    "axis-aligned FK matches the general path");
            }

            std::vector<T> tau_a(static_cast<std::size_t>(nv));
            std::vector<T> tau_g(static_cast<std::size_t>(nv));
            articulus::rnea(aligned, aligned_workspace, q.data(), v.data(), a.data(), tau_a.data());
            articulus::rnea(general, general_workspace, q.data(), v.data(), a.data(), tau_g.data());
            std::vector<T> acc_a(static_cast<std::size_t>(nv));
            std::vector<T> acc_g(static_cast<std::size_t>(nv));
            articulus::aba(
                aligned, aligned_workspace, q.data(), v.data(), tau.data(), acc_a.data());
            articulus::aba(
                general, general_workspace, q.data(), v.data(), tau.data(), acc_g.data());
            std::vector<T> jac_a(static_cast<std::size_t>(6) * nv);
            std::vector<T> jac_g(static_cast<std::size_t>(6) * nv);
            articulus::body_jacobian(aligned, aligned_workspace, q.data(), bodies - 1, jac_a.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            articulus::body_jacobian(general, general_workspace, q.data(), bodies - 1, jac_g.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            for (int index = 0; index < nv; ++index) {
                const double scale_tau = 1.0 + std::abs(static_cast<double>(tau_g[index]));
                const double scale_acc = 1.0 + std::abs(static_cast<double>(acc_g[index]));
                expect_near(tau_a[index], tau_g[index], tolerance * scale_tau,
                    "axis-aligned RNEA matches the general path");
                expect_near(acc_a[index], acc_g[index], tolerance * scale_acc,
                    "axis-aligned ABA matches the general path");
            }
            for (int index = 0; index < 6 * nv; ++index) {
                expect_near(jac_a[index], jac_g[index], tolerance,
                    "axis-aligned Jacobian matches the general path");
            }
        }
    }

    void test_axis_specialization()
    {
        test_axis_kind_classification();
        check_axis_compose_matches_general<double>(1e-13);
        check_axis_compose_matches_general<float>(5e-6);
        check_axis_aligned_model_matches_tilted<double>(1e-6);
        check_axis_aligned_model_matches_tilted<float>(2e-3);
    }

    // The body and frame velocity/acceleration outputs, in Local and LocalWorldAligned, against the
    // motions the recursions leave in the workspace.
    void test_motion_outputs_match_workspace()
    {
        using T = double;
        const articulus::Model<T> model = models::hinge_ball_free_chain_with_frames<T>();
        const auto state = models::hinge_ball_free_state<T>();
        const T* q = state.q.data();
        const T* v = state.v.data();
        const T* a = state.a.data();
        const int free = 3;
        const int tool = model.frame_index("tool");
        articulus::Workspace<T> workspace(model);
        std::vector<articulus::SpatialMotion<T>> body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> frame_velocities(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> body_accelerations(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> frame_accelerations(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> world_body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> world_frame_velocities(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> world_body_accelerations(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> world_frame_accelerations(model.num_frames());

        articulus::forward_frame_velocities(model, workspace, q, v, body_velocities.data(),
            frame_velocities.data(), articulus::ReferenceFrame::Local);
        articulus::forward_frame_accelerations(model, workspace, q, v, a, body_accelerations.data(),
            frame_accelerations.data(), articulus::ReferenceFrame::Local);
        articulus::forward_frame_velocities(model, workspace, q, v, world_body_velocities.data(),
            world_frame_velocities.data(), articulus::ReferenceFrame::LocalWorldAligned);
        articulus::forward_frame_accelerations(model, workspace, q, v, a,
            world_body_accelerations.data(), world_frame_accelerations.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        expect_near(workspace.v[0].angular.norm(), 0.0, 1e-12, "root velocity");
        expect_near(workspace.a[0].angular.norm(), 0.0, 1e-12, "root acceleration");
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_near((body_velocities[body].angular - workspace.v[body].angular).norm(), 0.0,
                1e-12, "body velocity output");
            expect_near((body_accelerations[body].linear - workspace.a[body].linear).norm(), 0.0,
                1e-12, "body acceleration output");
        }
        expect_near((frame_velocities[tool].linear - workspace.frame_v[tool].linear).norm(), 0.0,
            1e-12, "frame velocity output");
        expect_near((frame_accelerations[tool].angular - workspace.frame_a[tool].angular).norm(),
            0.0, 1e-12, "frame acceleration output");
        expect_near((world_body_velocities[free].angular
                        - workspace.pose[free].rotation.act(workspace.v[free].angular))
                        .norm(),
            0.0, 1e-12, "world body velocity output");
        const auto tool_rotation
            = workspace.pose[free].rotation * model.frames()[tool].Xframe.to_pose().rotation;
        expect_near((world_frame_velocities[tool].linear
                        - tool_rotation.act(workspace.frame_v[tool].linear))
                        .norm(),
            0.0, 1e-12, "world frame velocity output");
        expect_near((world_body_accelerations[free].linear
                        - workspace.pose[free].rotation.act(workspace.a[free].linear))
                        .norm(),
            0.0, 1e-12, "world body acceleration output");
        expect_near((world_frame_accelerations[tool].angular
                        - tool_rotation.act(workspace.frame_a[tool].angular))
                        .norm(),
            0.0, 1e-12, "world frame acceleration output");
    }

    // On a random scalar chain: FK and frame outputs match the workspace, and combined FK matches
    // the split path.
    void test_scalar_chain_kinematics_outputs()
    {
        using T = double;
        articulus::Model<T> chain = make_scalar_chain();
        expect(chain.num_bodies() == 8 && chain.num_frames() == 2, "random chain dimensions");
        expect(chain.nq() == 7 && chain.nv() == 7, "random chain state dimensions");
        std::vector<T> q(chain.nq());
        std::vector<T> v(chain.nv());
        std::vector<T> a(chain.nv());
        Random random(0x5f28d3e1ULL);
        for (int i = 0; i < chain.nq(); ++i) {
            q[i] = random.uniform(-2.0, 2.0);
            v[i] = random.uniform(-1.0, 1.0);
            a[i] = random.uniform(-1.0, 1.0);
        }

        articulus::Workspace<T> workspace(chain);
        std::vector<articulus::SE3<T>> body_output(chain.num_bodies());
        std::vector<articulus::SE3<T>> frame_output(chain.num_frames());
        articulus::forward_kinematics(chain, workspace, q.data(), body_output.data());
        for (int body = 0; body < chain.num_bodies(); ++body) {
            expect_pose_near(
                body_output[body], workspace.pose[body], 1e-13, "FK output/workspace mismatch");
        }
        articulus::update_frames(chain, workspace, frame_output.data());
        for (int frame_index = 0; frame_index < chain.num_frames(); ++frame_index) {
            const auto& descriptor = chain.frames()[frame_index];
            expect_pose_near(frame_output[frame_index],
                workspace.pose[descriptor.parent_body] * descriptor.Xframe.to_pose(), 1e-13,
                "frame update mismatch");
        }
        std::vector<articulus::SE3<T>> combined_bodies(chain.num_bodies());
        std::vector<articulus::SE3<T>> combined_frames(chain.num_frames());
        articulus::forward_frame_kinematics(
            chain, workspace, q.data(), combined_bodies.data(), combined_frames.data());
        for (int body = 0; body < chain.num_bodies(); ++body) {
            expect_pose_near(
                combined_bodies[body], body_output[body], 1e-13, "combined FK body mismatch");
        }
        for (int frame_index = 0; frame_index < chain.num_frames(); ++frame_index) {
            expect_pose_near(combined_frames[frame_index], frame_output[frame_index], 1e-13,
                "combined FK frame mismatch");
        }
    }

    TestCases cases()
    {
        return {
            { "frames_and_kinematics", [] { test_frames_and_kinematics(); } },
            { "world_reference_frame", [] { test_world_reference_frame(); } },
            { "axis_specialization", [] { test_axis_specialization(); } },
            { "motion_outputs_match_workspace", [] { test_motion_outputs_match_workspace(); } },
            { "scalar_chain_kinematics_outputs", [] { test_scalar_chain_kinematics_outputs(); } },
        };
    }

} // namespace articulus_test::scalar_kinematics
