#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"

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

    void run()
    {
        test_frames_and_kinematics();
        test_world_reference_frame();
    }

} // namespace articulus_test::scalar_kinematics
