#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"

namespace articulus_test::scalar_jacobian
{

    void test_frames_and_jacobians()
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

        const articulus::Model<float> float_model = model.cast<float>();
        expect(float_model.num_frames() == 2 && float_model.frame_index("tool") == tool,
            "cast preserves frames");

        T body_jacobian[6] { };
        articulus::body_jacobian(model, workspace, q, link, body_jacobian);
        expect_near(body_jacobian[0], 0.0, 1e-12, "body Jacobian angular x");
        expect_near(body_jacobian[1], 0.0, 1e-12, "body Jacobian angular y");
        expect_near(body_jacobian[2], 1.0, 1e-12, "body Jacobian angular z");
        expect_near(body_jacobian[3], 0.0, 1e-12, "body Jacobian linear x");
        expect_near(body_jacobian[4], 0.0, 1e-12, "body Jacobian linear y");
        expect_near(body_jacobian[5], 0.0, 1e-12, "body Jacobian linear z");

        T frame_jacobian[6] { };
        articulus::frame_jacobian(model, workspace, q, tool, frame_jacobian);
        expect_near(frame_jacobian[0], 0.0, 1e-12, "frame Jacobian angular x");
        expect_near(frame_jacobian[1], 0.0, 1e-12, "frame Jacobian angular y");
        expect_near(frame_jacobian[2], 1.0, 1e-12, "frame Jacobian angular z");
        expect_near(frame_jacobian[3], 0.0, 1e-12, "frame Jacobian linear x");
        expect_near(frame_jacobian[4], 1.0, 1e-12, "frame Jacobian linear y");
        expect_near(frame_jacobian[5], 0.0, 1e-12, "frame Jacobian linear z");

        T world_frame_jacobian[6] { };
        articulus::frame_jacobian(
            model, workspace, q, tool, world_frame_jacobian, articulus::ReferenceFrame::World);
        expect_near(world_frame_jacobian[2], 1.0, 1e-12, "world frame Jacobian angular z");
        expect_near(world_frame_jacobian[3], -1.0, 1e-12, "world frame Jacobian linear x");
        expect_near(world_frame_jacobian[4], 0.0, 1e-12, "world frame Jacobian linear y");

        T joint_jacobian[6] { };
        model.joint_models()[link].jacobian(joint_jacobian);
        expect_near(joint_jacobian[2], 1.0, 1e-12, "joint Jacobian angular z");
        expect_near(joint_jacobian[3], 0.0, 1e-12, "joint Jacobian linear x");

        articulus::Workspace<T> cached_workspace(model);
        articulus::forward_kinematics(model, cached_workspace, q);
        articulus::compute_jacobians(model, cached_workspace);
        expect(cached_workspace.has_body_jacobians(), "full Jacobian cache is not marked valid");
        T cached_body_jacobian[6] { };
        articulus::body_jacobian(
            model, cached_workspace, link, cached_body_jacobian, articulus::ReferenceFrame::Local);
        for (int row = 0; row < 6; ++row) {
            expect_near(cached_body_jacobian[row], body_jacobian[row], 1e-12,
                "cached body Jacobian differs from target computation");
        }
        T cached_frame_jacobian[6] { };
        articulus::frame_jacobian(
            model, cached_workspace, tool, cached_frame_jacobian, articulus::ReferenceFrame::Local);
        for (int row = 0; row < 6; ++row) {
            expect_near(cached_frame_jacobian[row], frame_jacobian[row], 1e-12,
                "cached frame Jacobian differs from target computation");
        }

        cached_workspace.mark_body_poses();
        expect(!cached_workspace.has_body_jacobian(link),
            "body Jacobian cache was not invalidated with body poses");
    }

    void run() { test_frames_and_jacobians(); }

} // namespace articulus_test::scalar_jacobian
