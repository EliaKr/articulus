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
            model, split_velocity_workspace, tool, articulus::ReferenceFrame::World);
        articulus::update_frame_velocities(model, split_velocity_workspace, split_frame_velocities);
        articulus::update_frame_velocities(model, split_velocity_workspace,
            split_world_frame_velocities, articulus::ReferenceFrame::World);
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
            split_world_body_velocities, articulus::ReferenceFrame::World);
        articulus::update_frame_velocities(model, split_world_velocity_workspace,
            split_world_frame_velocities, articulus::ReferenceFrame::World);
        articulus::Workspace<T> combined_world_velocity_workspace(model);
        articulus::forward_frame_velocities(model, combined_world_velocity_workspace, q, v,
            combined_world_body_velocities, combined_world_frame_velocities,
            articulus::ReferenceFrame::World);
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
            = articulus::frame_acceleration(
                model, split_acceleration_workspace, tool, articulus::ReferenceFrame::World);
        articulus::update_frame_accelerations(
            model, split_acceleration_workspace, split_frame_accelerations);
        articulus::update_frame_accelerations(model, split_acceleration_workspace,
            split_world_frame_accelerations, articulus::ReferenceFrame::World);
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
            split_world_body_accelerations, articulus::ReferenceFrame::World);
        articulus::update_frame_accelerations(model, split_world_acceleration_workspace,
            split_world_frame_accelerations, articulus::ReferenceFrame::World);
        articulus::Workspace<T> combined_world_acceleration_workspace(model);
        articulus::forward_frame_accelerations(model, combined_world_acceleration_workspace, q, v,
            a, combined_world_body_accelerations, combined_world_frame_accelerations,
            articulus::ReferenceFrame::World);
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

    void run() { test_frames_and_kinematics(); }

} // namespace articulus_test::scalar_kinematics
