#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/principal_axis_model.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_kinematics
{

    // Screw, cylindrical, and translation3 joints have no coverage elsewhere in the SIMD test
    // suite (unlike revolute/prismatic/so2/so3/se2/se3, which models::joint_family_chain already
    // exercises): their pose() shares algorithm/simd/detail/kinematics.hpp's packed_joint_pose
    // dispatcher with the scalar backend (model/joint.hpp), so a bug in that shared formula, or
    // in how it resolves Pack-typed trig (see simd::sin/cos/sincos, simd/pack.hpp), would
    // otherwise go undetected for these three joint types.
    template <class T> articulus::Model<T> make_screw_cylindrical_model()
    {
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        parent = model.add_body("screw", parent,
            articulus::JointModel<T>::screw(
                articulus::Vec3<T> { T(0.3), T(0.5), T(0.81) }.normalized(), T(0.12)),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.1))),
                { T(0.2), T(0.1), T(-0.05) } },
            models::scaled_inertia<T>(T(1)));
        parent = model.add_body("cylindrical", parent,
            articulus::JointModel<T>::cylindrical(
                articulus::Vec3<T> { T(-0.4), T(0.6), T(0.69) }.normalized()),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.15))),
                { T(0.4), T(-0.1), T(0.2) } },
            models::scaled_inertia<T>(T(1.2)));
        parent = model.add_body("translation3", parent, articulus::JointModel<T>::translation3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.2))),
                { T(-0.1), T(0.3), T(0.15) } },
            models::scaled_inertia<T>(T(0.8)));
        model.add_frame("tool", parent,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.35))),
                { T(-0.15), T(0.25), T(0.1) } });
        return model;
    }

    template <class T, int Width> void test_screw_cylindrical_translation_fk()
    {
        const articulus::Model<T> model = make_screw_cylindrical_model<T>();
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        articulus::Workspace<T> reference_workspace(model);
        std::vector<articulus::SE3<T>> expected_bodies(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        std::vector<articulus::SE3<T>> expected_frames(
            static_cast<std::size_t>(model.num_frames()) * batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            const T scale = T(environment + 1);
            q_lane[0] = T(0.15) * scale; // screw angle
            q_lane[1] = T(0.2) * scale; // cylindrical angle
            q_lane[2] = T(-0.1) * scale; // cylindrical translation
            q_lane[3] = T(0.05) * scale; // translation3 x
            q_lane[4] = T(-0.08) * scale; // translation3 y
            q_lane[5] = T(0.03) * scale; // translation3 z
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }
            std::vector<articulus::SE3<T>> body_poses(static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SE3<T>> frame_poses(
                static_cast<std::size_t>(model.num_frames()));
            articulus::forward_frame_kinematics(
                model, reference_workspace, q_lane.data(), body_poses.data(), frame_poses.data());
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_bodies[static_cast<std::size_t>(body) * batch_size + environment]
                    = body_poses[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frames[static_cast<std::size_t>(frame) * batch_size + environment]
                    = frame_poses[frame];
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SE3<T>> actual_bodies(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        std::vector<articulus::SE3<T>> actual_frames(
            static_cast<std::size_t>(model.num_frames()) * batch_size);
        articulus::simd::forward_frame_kinematics(
            model, workspace, q.data(), actual_bodies.data(), actual_frames.data());

        const T tolerance = std::is_same_v<T, float> ? T(5e-5) : T(2e-12);
        for (std::size_t index = 0; index < actual_bodies.size(); ++index) {
            expect_pose_near(actual_bodies[index], expected_bodies[index], tolerance,
                "SIMD screw/cylindrical/translation3 FK body pose mismatch");
        }
        for (std::size_t index = 0; index < actual_frames.size(); ++index) {
            expect_pose_near(actual_frames[index], expected_frames[index], tolerance,
                "SIMD screw/cylindrical/translation3 FK frame pose mismatch");
        }
    }

    template <class T, int Width> void test_fk_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();
        const int so3 = model.q_index()[5];
        const int se2 = model.q_index()[6];
        const int se3 = model.q_index()[7];
        const T pi = articulus::math::constants<T>::pi;
        const T edge_delta = T(4) * articulus::math::constants<T>::sqrt_epsilon;
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        articulus::Workspace<T> reference_workspace(model);
        std::vector<articulus::SE3<T>> expected_bodies(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        std::vector<articulus::SE3<T>> expected_frames(
            static_cast<std::size_t>(model.num_frames()) * batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[model.q_index()[1]] = T(0.1) * scale;
            q_lane[model.q_index()[2]] = T(-0.05) * scale;
            const T group_angle = environment == 0
                ? pi - edge_delta
                : (environment == 1 ? edge_delta : T(0.2) * scale);
            q_lane[model.q_index()[3]] = environment == 0 ? -group_angle : group_angle;
            q_lane[model.q_index()[4]] = environment == 0 ? group_angle : -group_angle;
            const auto so3_rotation = articulus::Quaternion<T>::exp(rotation_axis * group_angle);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            q_lane[se2] = group_angle;
            q_lane[se2 + 1] = T(0.03) * scale;
            q_lane[se2 + 2] = T(-0.02) * scale;
            const auto se3_rotation = articulus::Quaternion<T>::exp(
                rotation_axis * (environment == 0 ? -group_angle : group_angle));
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.05) * scale;
            q_lane[se3 + 5] = T(-0.03) * scale;
            q_lane[se3 + 6] = T(0.02) * scale;
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }

            std::vector<articulus::SE3<T>> body_poses(static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SE3<T>> frame_poses(
                static_cast<std::size_t>(model.num_frames()));
            articulus::forward_frame_kinematics(
                model, reference_workspace, q_lane.data(), body_poses.data(), frame_poses.data());
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_bodies[static_cast<std::size_t>(body) * batch_size + environment]
                    = body_poses[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frames[static_cast<std::size_t>(frame) * batch_size + environment]
                    = frame_poses[frame];
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SE3<T>> actual_bodies(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        std::vector<articulus::SE3<T>> actual_frames(
            static_cast<std::size_t>(model.num_frames()) * batch_size);
        articulus::simd::forward_kinematics(model, workspace, q.data(), actual_bodies.data());
        articulus::simd::update_frames(model, workspace, actual_frames.data());

        const T tolerance = std::is_same_v<T, float> ? T(5e-5) : T(2e-12);
        for (std::size_t index = 0; index < actual_bodies.size(); ++index) {
            expect_pose_near(actual_bodies[index], expected_bodies[index], tolerance,
                "SIMD FK body pose mismatch");
        }
        for (std::size_t index = 0; index < actual_frames.size(); ++index) {
            expect_pose_near(actual_frames[index], expected_frames[index], tolerance,
                "SIMD FK frame pose mismatch");
        }

        std::vector<articulus::SE3<T>> combined_bodies(actual_bodies.size());
        std::vector<articulus::SE3<T>> combined_frames(actual_frames.size());
        articulus::simd::forward_frame_kinematics(
            model, workspace, q.data(), combined_bodies.data(), combined_frames.data());
        for (std::size_t index = 0; index < combined_bodies.size(); ++index) {
            expect_pose_near(combined_bodies[index], expected_bodies[index], tolerance,
                "SIMD combined FK body pose mismatch");
        }
        for (std::size_t index = 0; index < combined_frames.size(); ++index) {
            expect_pose_near(combined_frames[index], expected_frames[index], tolerance,
                "SIMD combined FK frame pose mismatch");
        }
    }

    // The batched inputs of the SIMD velocity and acceleration tests and the scalar results
    // they must match lane by lane: body and frame motions in Local and LocalWorldAligned.
    template <class T, int Width> struct KinematicsStates
    {
        static constexpr int batch_size = Width + 1;
        static constexpr T tolerance = std::is_same_v<T, float> ? T(8e-5) : T(3e-12);
        std::size_t body_count;
        std::size_t frame_count;
        int target_frame;
        std::vector<T> q;
        std::vector<T> v;
        std::vector<T> a;
        std::vector<articulus::SpatialMotion<T>> expected_body_velocities_local;
        std::vector<articulus::SpatialMotion<T>> expected_body_velocities_world;
        std::vector<articulus::SpatialMotion<T>> expected_body_accelerations_local;
        std::vector<articulus::SpatialMotion<T>> expected_body_accelerations_world;
        std::vector<articulus::SpatialMotion<T>> expected_frame_velocities_local;
        std::vector<articulus::SpatialMotion<T>> expected_frame_velocities_world;
        std::vector<articulus::SpatialMotion<T>> expected_frame_accelerations_local;
        std::vector<articulus::SpatialMotion<T>> expected_frame_accelerations_world;
    };

    template <class T, int Width>
    KinematicsStates<T, Width> make_kinematics_states(const articulus::Model<T>& model)
    {
        KinematicsStates<T, Width> states;
        constexpr int batch_size = KinematicsStates<T, Width>::batch_size;
        const int nq = model.nq();
        const int nv = model.nv();
        const int so3 = model.q_index()[5];
        const int se2 = model.q_index()[6];
        const int se3 = model.q_index()[7];
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();
        const std::size_t body_count = static_cast<std::size_t>(model.num_bodies()) * batch_size;
        const std::size_t frame_count = static_cast<std::size_t>(model.num_frames()) * batch_size;
        states.body_count = body_count;
        states.frame_count = frame_count;
        states.target_frame = model.num_frames() - 1;

        auto& q = states.q;
        q.resize(static_cast<std::size_t>(nq) * batch_size);
        auto& v = states.v;
        v.resize(static_cast<std::size_t>(nv) * batch_size);
        auto& a = states.a;
        a.resize(static_cast<std::size_t>(nv) * batch_size);
        auto& expected_body_velocities_local = states.expected_body_velocities_local;
        expected_body_velocities_local.resize(body_count);
        auto& expected_body_velocities_world = states.expected_body_velocities_world;
        expected_body_velocities_world.resize(body_count);
        auto& expected_frame_velocities_local = states.expected_frame_velocities_local;
        expected_frame_velocities_local.resize(frame_count);
        auto& expected_frame_velocities_world = states.expected_frame_velocities_world;
        expected_frame_velocities_world.resize(frame_count);
        auto& expected_body_accelerations_local = states.expected_body_accelerations_local;
        expected_body_accelerations_local.resize(body_count);
        auto& expected_body_accelerations_world = states.expected_body_accelerations_world;
        expected_body_accelerations_world.resize(body_count);
        auto& expected_frame_accelerations_local = states.expected_frame_accelerations_local;
        expected_frame_accelerations_local.resize(frame_count);
        auto& expected_frame_accelerations_world = states.expected_frame_accelerations_world;
        expected_frame_accelerations_world.resize(frame_count);
        articulus::Workspace<T> reference_workspace(model);

        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[model.q_index()[1]] = T(0.04) * scale;
            q_lane[model.q_index()[2]] = T(-0.03) * scale;
            q_lane[model.q_index()[3]] = T(0.05) * scale;
            q_lane[model.q_index()[4]] = T(-0.06) * scale;
            const auto so3_rotation
                = articulus::Quaternion<T>::exp(rotation_axis * T(0.08) * scale);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            q_lane[se2] = T(0.07) * scale;
            q_lane[se2 + 1] = T(0.02) * scale;
            q_lane[se2 + 2] = T(-0.01) * scale;
            const auto se3_rotation
                = articulus::Quaternion<T>::exp(rotation_axis * T(-0.05) * scale);
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.03) * scale;
            q_lane[se3 + 5] = T(-0.02) * scale;
            q_lane[se3 + 6] = T(0.01) * scale;
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = T(0.015) * (T(coordinate) - T(3)) + T(0.002) * scale;
                a_lane[coordinate] = T(-0.011) * (T(coordinate) - T(2)) + T(0.001) * scale;
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = v_lane[coordinate];
                a[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = a_lane[coordinate];
            }

            std::vector<articulus::SpatialMotion<T>> body_velocities(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SpatialMotion<T>> frame_velocities(
                static_cast<std::size_t>(model.num_frames()));
            std::vector<articulus::SpatialMotion<T>> body_accelerations(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SpatialMotion<T>> frame_accelerations(
                static_cast<std::size_t>(model.num_frames()));
            articulus::forward_frame_velocities(model, reference_workspace, q_lane.data(),
                v_lane.data(), body_velocities.data(), frame_velocities.data(),
                articulus::ReferenceFrame::Local);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_velocities_local[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_velocities[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_velocities_local[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_velocities[frame];
            }
            articulus::update_frame_velocities(model, reference_workspace, frame_velocities.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            articulus::forward_velocities(model, reference_workspace, q_lane.data(), v_lane.data(),
                body_velocities.data(), articulus::ReferenceFrame::LocalWorldAligned);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_velocities_world[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_velocities[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_velocities_world[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_velocities[frame];
            }
            articulus::forward_frame_accelerations(model, reference_workspace, q_lane.data(),
                v_lane.data(), a_lane.data(), body_accelerations.data(), frame_accelerations.data(),
                articulus::ReferenceFrame::Local);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_accelerations_local[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_accelerations[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_accelerations_local[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_accelerations[frame];
            }
            articulus::forward_frame_accelerations(model, reference_workspace, q_lane.data(),
                v_lane.data(), a_lane.data(), body_accelerations.data(), frame_accelerations.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_accelerations_world[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_accelerations[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_accelerations_world[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_accelerations[frame];
            }
        }
        return states;
    }

    // Workspace API velocities: combined, split, and a single target frame.
    template <class T, int Width> void test_velocities_workspace(const articulus::Model<T>& model)
    {
        const auto states = make_kinematics_states<T, Width>(model);
        constexpr int batch_size = KinematicsStates<T, Width>::batch_size;
        constexpr T tolerance = KinematicsStates<T, Width>::tolerance;
        const auto& q = states.q;
        const auto& v = states.v;
        const auto& expected_body_velocities_local = states.expected_body_velocities_local;
        const auto& expected_body_velocities_world = states.expected_body_velocities_world;
        const auto& expected_frame_velocities_local = states.expected_frame_velocities_local;
        const auto& expected_frame_velocities_world = states.expected_frame_velocities_world;
        const auto& body_count = states.body_count;
        const auto& frame_count = states.frame_count;
        const auto& target_frame = states.target_frame;
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SpatialMotion<T>> actual_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> actual_frames(frame_count);
        articulus::simd::forward_frame_velocities(model, workspace, q.data(), v.data(),
            actual_bodies.data(), actual_frames.data(), articulus::ReferenceFrame::Local);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_velocities_local[index],
                tolerance, "SIMD body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_velocities_local[index],
                tolerance, "SIMD frame velocity mismatch");
        }

        articulus::simd::forward_frame_velocities(model, workspace, q.data(), v.data(),
            actual_bodies.data(), actual_frames.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_velocities_world[index],
                tolerance, "SIMD world body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_velocities_world[index],
                tolerance, "SIMD world frame velocity mismatch");
        }

        articulus::simd::forward_velocities(model, workspace, q.data(), v.data(),
            actual_bodies.data(), articulus::ReferenceFrame::Local);
        articulus::simd::update_frame_velocities(
            model, workspace, actual_frames.data(), articulus::ReferenceFrame::Local);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_velocities_local[index],
                tolerance, "SIMD split body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_velocities_local[index],
                tolerance, "SIMD split frame velocity mismatch");
        }

        articulus::simd::forward_velocities(model, workspace, q.data(), v.data(),
            actual_bodies.data(), articulus::ReferenceFrame::LocalWorldAligned);
        articulus::simd::update_frame_velocities(
            model, workspace, actual_frames.data(), articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_velocities_world[index],
                tolerance, "SIMD split world body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_velocities_world[index],
                tolerance, "SIMD split world frame velocity mismatch");
        }

        std::vector<articulus::SpatialMotion<T>> target_frame_velocities(batch_size);
        articulus::simd::frame_velocity(model, workspace, target_frame,
            target_frame_velocities.data(), articulus::ReferenceFrame::Local);
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_motion_near(target_frame_velocities[environment],
                expected_frame_velocities_local[static_cast<std::size_t>(target_frame) * batch_size
                    + environment],
                tolerance, "SIMD target frame velocity mismatch");
        }
        articulus::simd::frame_velocity(model, workspace, target_frame,
            target_frame_velocities.data(), articulus::ReferenceFrame::LocalWorldAligned);
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_motion_near(target_frame_velocities[environment],
                expected_frame_velocities_world[static_cast<std::size_t>(target_frame) * batch_size
                    + environment],
                tolerance, "SIMD target world frame velocity mismatch");
        }
    }

    // Workspace API accelerations: combined, split, and a single target frame.
    template <class T, int Width>
    void test_accelerations_workspace(const articulus::Model<T>& model)
    {
        const auto states = make_kinematics_states<T, Width>(model);
        constexpr int batch_size = KinematicsStates<T, Width>::batch_size;
        constexpr T tolerance = KinematicsStates<T, Width>::tolerance;
        const auto& q = states.q;
        const auto& v = states.v;
        const auto& a = states.a;
        const auto& expected_body_accelerations_local = states.expected_body_accelerations_local;
        const auto& expected_body_accelerations_world = states.expected_body_accelerations_world;
        const auto& expected_frame_accelerations_local = states.expected_frame_accelerations_local;
        const auto& expected_frame_accelerations_world = states.expected_frame_accelerations_world;
        const auto& body_count = states.body_count;
        const auto& frame_count = states.frame_count;
        const auto& target_frame = states.target_frame;
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SpatialMotion<T>> actual_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> actual_frames(frame_count);
        articulus::simd::forward_frame_accelerations(model, workspace, q.data(), v.data(), a.data(),
            actual_bodies.data(), actual_frames.data(), articulus::ReferenceFrame::Local);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_accelerations_local[index],
                tolerance, "SIMD body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_accelerations_local[index],
                tolerance, "SIMD frame acceleration mismatch");
        }

        articulus::simd::forward_accelerations(model, workspace, q.data(), v.data(), a.data(),
            actual_bodies.data(), articulus::ReferenceFrame::Local);
        articulus::simd::update_frame_accelerations(
            model, workspace, actual_frames.data(), articulus::ReferenceFrame::Local);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_accelerations_local[index],
                tolerance, "SIMD split body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_accelerations_local[index],
                tolerance, "SIMD split frame acceleration mismatch");
        }

        articulus::simd::forward_frame_accelerations(model, workspace, q.data(), v.data(), a.data(),
            actual_bodies.data(), actual_frames.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_accelerations_world[index],
                tolerance, "SIMD world body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_accelerations_world[index],
                tolerance, "SIMD world frame acceleration mismatch");
        }

        std::vector<articulus::SpatialMotion<T>> target_frame_accelerations(batch_size);
        articulus::simd::frame_acceleration(model, workspace, target_frame,
            target_frame_accelerations.data(), articulus::ReferenceFrame::Local);
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_motion_near(target_frame_accelerations[environment],
                expected_frame_accelerations_local[static_cast<std::size_t>(target_frame)
                        * batch_size
                    + environment],
                tolerance, "SIMD target frame acceleration mismatch");
        }
        articulus::simd::frame_acceleration(model, workspace, target_frame,
            target_frame_accelerations.data(), articulus::ReferenceFrame::LocalWorldAligned);
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_motion_near(target_frame_accelerations[environment],
                expected_frame_accelerations_world[static_cast<std::size_t>(target_frame)
                        * batch_size
                    + environment],
                tolerance, "SIMD target world frame acceleration mismatch");
        }

        articulus::simd::forward_accelerations(model, workspace, q.data(), v.data(), a.data(),
            actual_bodies.data(), articulus::ReferenceFrame::LocalWorldAligned);
        articulus::simd::update_frame_accelerations(
            model, workspace, actual_frames.data(), articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_accelerations_world[index],
                tolerance, "SIMD split world body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_accelerations_world[index],
                tolerance, "SIMD split world frame acceleration mismatch");
        }
    }

    // The same velocities through the owning Batch facade.
    template <class T, int Width> void test_velocities_batch(const articulus::Model<T>& model)
    {
        const auto states = make_kinematics_states<T, Width>(model);
        constexpr int batch_size = KinematicsStates<T, Width>::batch_size;
        constexpr T tolerance = KinematicsStates<T, Width>::tolerance;
        const auto& q = states.q;
        const auto& v = states.v;
        const auto& a = states.a;
        const auto& expected_body_velocities_local = states.expected_body_velocities_local;
        const auto& expected_body_velocities_world = states.expected_body_velocities_world;
        const auto& expected_frame_velocities_local = states.expected_frame_velocities_local;
        const auto& expected_frame_velocities_world = states.expected_frame_velocities_world;
        const auto& body_count = states.body_count;
        const auto& frame_count = states.frame_count;
        const auto& target_frame = states.target_frame;
        std::vector<articulus::SpatialMotion<T>> target_frame_velocities(batch_size);
        articulus::BatchState<T> input(model, batch_size);
        input.q = q;
        input.v = v;
        input.a = a;
        articulus::simd::Batch<T, Width> batch(model, batch_size, 2);
        batch.upload_state(input);
        articulus::simd::forward_frame_velocities(model, batch);
        std::vector<articulus::SpatialMotion<T>> downloaded_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> downloaded_frames(frame_count);
        batch.download_body_velocities(downloaded_bodies);
        batch.download_frame_velocities(downloaded_frames);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(downloaded_bodies[index], expected_body_velocities_local[index],
                tolerance, "SIMD Batch body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(downloaded_frames[index], expected_frame_velocities_local[index],
                tolerance, "SIMD Batch frame velocity mismatch");
        }

        std::vector<articulus::SpatialMotion<T>> split_batch_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> split_batch_frames(frame_count);
        articulus::simd::forward_velocities(
            model, batch, split_batch_bodies.data(), articulus::ReferenceFrame::Local);
        articulus::simd::update_frame_velocities(
            model, batch, split_batch_frames.data(), articulus::ReferenceFrame::Local);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(split_batch_bodies[index], expected_body_velocities_local[index],
                tolerance, "SIMD Batch split body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(split_batch_frames[index], expected_frame_velocities_local[index],
                tolerance, "SIMD Batch split frame velocity mismatch");
        }

        articulus::simd::forward_velocities(
            model, batch, split_batch_bodies.data(), articulus::ReferenceFrame::LocalWorldAligned);
        articulus::simd::update_frame_velocities(
            model, batch, split_batch_frames.data(), articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(split_batch_bodies[index], expected_body_velocities_world[index],
                tolerance, "SIMD Batch split world body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(split_batch_frames[index], expected_frame_velocities_world[index],
                tolerance, "SIMD Batch split world frame velocity mismatch");
        }

        articulus::simd::frame_velocity(model, batch, target_frame, target_frame_velocities.data(),
            articulus::ReferenceFrame::Local);
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_motion_near(target_frame_velocities[environment],
                expected_frame_velocities_local[static_cast<std::size_t>(target_frame) * batch_size
                    + environment],
                tolerance, "SIMD Batch target frame velocity mismatch");
        }
    }

    // The same accelerations through the owning Batch facade.
    template <class T, int Width> void test_accelerations_batch(const articulus::Model<T>& model)
    {
        const auto states = make_kinematics_states<T, Width>(model);
        constexpr int batch_size = KinematicsStates<T, Width>::batch_size;
        constexpr T tolerance = KinematicsStates<T, Width>::tolerance;
        const auto& expected_body_accelerations_local = states.expected_body_accelerations_local;
        const auto& expected_body_accelerations_world = states.expected_body_accelerations_world;
        const auto& expected_frame_accelerations_local = states.expected_frame_accelerations_local;
        const auto& expected_frame_accelerations_world = states.expected_frame_accelerations_world;
        const auto& body_count = states.body_count;
        const auto& frame_count = states.frame_count;
        const auto& target_frame = states.target_frame;
        const auto& q = states.q;
        const auto& v = states.v;
        const auto& a = states.a;
        articulus::BatchState<T> input(model, batch_size);
        input.q = q;
        input.v = v;
        input.a = a;
        articulus::simd::Batch<T, Width> batch(model, batch_size, 2);
        batch.upload_state(input);
        std::vector<articulus::SpatialMotion<T>> downloaded_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> downloaded_frames(frame_count);
        std::vector<articulus::SpatialMotion<T>> split_batch_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> split_batch_frames(frame_count);
        std::vector<articulus::SpatialMotion<T>> target_frame_accelerations(batch_size);
        articulus::simd::forward_frame_accelerations(model, batch);
        batch.download_body_accelerations(
            downloaded_bodies, articulus::ReferenceFrame::LocalWorldAligned);
        batch.download_frame_accelerations(
            downloaded_frames, articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(downloaded_bodies[index], expected_body_accelerations_world[index],
                tolerance, "SIMD Batch world body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(downloaded_frames[index], expected_frame_accelerations_world[index],
                tolerance, "SIMD Batch world frame acceleration mismatch");
        }

        articulus::simd::forward_accelerations(
            model, batch, split_batch_bodies.data(), articulus::ReferenceFrame::Local);
        articulus::simd::update_frame_accelerations(
            model, batch, split_batch_frames.data(), articulus::ReferenceFrame::Local);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(split_batch_bodies[index], expected_body_accelerations_local[index],
                tolerance, "SIMD Batch split body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(split_batch_frames[index], expected_frame_accelerations_local[index],
                tolerance, "SIMD Batch split frame acceleration mismatch");
        }

        articulus::simd::forward_accelerations(
            model, batch, split_batch_bodies.data(), articulus::ReferenceFrame::LocalWorldAligned);
        articulus::simd::update_frame_accelerations(
            model, batch, split_batch_frames.data(), articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(split_batch_bodies[index], expected_body_accelerations_world[index],
                tolerance, "SIMD Batch split world body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(split_batch_frames[index], expected_frame_accelerations_world[index],
                tolerance, "SIMD Batch split world frame acceleration mismatch");
        }

        articulus::simd::frame_acceleration(model, batch, target_frame,
            target_frame_accelerations.data(), articulus::ReferenceFrame::LocalWorldAligned);
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_motion_near(target_frame_accelerations[environment],
                expected_frame_accelerations_world[static_cast<std::size_t>(target_frame)
                        * batch_size
                    + environment],
                tolerance, "SIMD Batch target world frame acceleration mismatch");
        }
    }

    // The SIMD World convention (world axes, world origin) must match the
    // scalar implementation lane by lane, for motions and Jacobians.
    template <class T, int Width> void test_world_reference_frame()
    {
        using articulus::ReferenceFrame;
        constexpr int batch_size = Width + 1;
        articulus::Model<T> model;
        model.add_root();
        const int first
            = model.add_body("first", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(-0.2), T(0.1) } });
        const int second = model.add_body("second", first,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(1), T(0.5), T(0) } });
        const int tool = model.add_frame("tool", second,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.2), T(0), T(0.7) } });
        const int nv = model.nv();
        const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
        const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(1e-12);

        std::vector<T> q(static_cast<std::size_t>(model.nq()) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> a(static_cast<std::size_t>(nv) * batch_size);
        std::vector<articulus::SpatialMotion<T>> expected_velocities(bodies * batch_size);
        std::vector<articulus::SpatialMotion<T>> expected_accelerations(bodies * batch_size);
        std::vector<articulus::SpatialMotion<T>> expected_frame_velocity(batch_size);
        std::vector<T> expected_body_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> expected_frame_jacobian(expected_body_jacobian.size());
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            const T lane_q[] = { T(0.3) * T(robot + 1), T(-0.2) * T(robot + 1) };
            const T lane_v[] = { T(0.4) + T(0.1) * T(robot), T(1.3) - T(0.2) * T(robot) };
            const T lane_a[] = { T(-0.25) * T(robot + 1), T(0.8) };
            for (int i = 0; i < 2; ++i) {
                q[static_cast<std::size_t>(i) * batch_size + robot] = lane_q[i];
                v[static_cast<std::size_t>(i) * batch_size + robot] = lane_v[i];
                a[static_cast<std::size_t>(i) * batch_size + robot] = lane_a[i];
            }
            std::vector<articulus::SpatialMotion<T>> lane(bodies);
            articulus::forward_velocities(
                model, scalar, lane_q, lane_v, lane.data(), ReferenceFrame::World);
            expected_frame_velocity[robot]
                = articulus::frame_velocity(model, scalar, tool, ReferenceFrame::World);
            for (std::size_t body = 0; body < bodies; ++body) {
                expected_velocities[body * batch_size + robot] = lane[body];
            }
            articulus::forward_accelerations(
                model, scalar, lane_q, lane_v, lane_a, lane.data(), ReferenceFrame::World);
            for (std::size_t body = 0; body < bodies; ++body) {
                expected_accelerations[body * batch_size + robot] = lane[body];
            }
            std::vector<T> body_jacobian(static_cast<std::size_t>(6) * nv);
            std::vector<T> frame_jacobian(body_jacobian.size());
            articulus::body_jacobian(
                model, scalar, lane_q, second, body_jacobian.data(), ReferenceFrame::World);
            articulus::frame_jacobian(
                model, scalar, lane_q, tool, frame_jacobian.data(), ReferenceFrame::World);
            for (int column = 0; column < 6 * nv; ++column) {
                expected_body_jacobian[static_cast<std::size_t>(column) * batch_size + robot]
                    = body_jacobian[column];
                expected_frame_jacobian[static_cast<std::size_t>(column) * batch_size + robot]
                    = frame_jacobian[column];
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SpatialMotion<T>> actual(bodies * batch_size);
        articulus::simd::forward_velocities(
            model, workspace, q.data(), v.data(), actual.data(), ReferenceFrame::World);
        for (std::size_t index = 0; index < actual.size(); ++index) {
            expect_motion_near(actual[index], expected_velocities[index], tolerance,
                "SIMD World body velocity mismatch");
        }
        std::vector<articulus::SpatialMotion<T>> frame_actual(batch_size);
        articulus::simd::frame_velocity(
            model, workspace, tool, frame_actual.data(), ReferenceFrame::World);
        for (int robot = 0; robot < batch_size; ++robot) {
            expect_motion_near(frame_actual[robot], expected_frame_velocity[robot], tolerance,
                "SIMD World frame velocity mismatch");
        }
        articulus::simd::forward_accelerations(
            model, workspace, q.data(), v.data(), a.data(), actual.data(), ReferenceFrame::World);
        for (std::size_t index = 0; index < actual.size(); ++index) {
            expect_motion_near(actual[index], expected_accelerations[index], tolerance,
                "SIMD World body acceleration mismatch");
        }

        std::vector<T> jacobian(expected_body_jacobian.size());
        articulus::simd::body_jacobian(
            model, workspace, q.data(), second, jacobian.data(), ReferenceFrame::World);
        for (std::size_t index = 0; index < jacobian.size(); ++index) {
            expect_near(jacobian[index], expected_body_jacobian[index], tolerance,
                "SIMD World body Jacobian mismatch");
        }
        articulus::simd::frame_jacobian(
            model, workspace, q.data(), tool, jacobian.data(), ReferenceFrame::World);
        for (std::size_t index = 0; index < jacobian.size(); ++index) {
            expect_near(jacobian[index], expected_frame_jacobian[index], tolerance,
                "SIMD World frame Jacobian mismatch");
        }
    }

    // A chain with exactly axis-aligned joints (specialised SIMD path, packed
    // AxisKind dispatch in packed_joint_xup) and the same chain with every axis
    // tilted by a tiny amount (general path) must give the same batched FK,
    // RNEA, ABA, and Jacobians up to the size of the tilt. All lanes share one
    // model, so the dispatch is uniform across the batch; this only checks the
    // numerical result, not that divergence is absent.
    template <class T, int Width> void check_batch_matches_tilted(double tolerance)
    {
        const T tilt = std::is_same_v<T, float> ? T(1e-6) : T(1e-9);
        const articulus::Model<T> aligned = articulus_test::make_principal_axis_model<T>();
        const articulus::Model<T> general = articulus_test::make_principal_axis_model<T>(tilt);
        const int batch_size = 3 * Width + 1;
        const int nq = aligned.nq();
        const int nv = aligned.nv();
        const int bodies = aligned.num_bodies();

        articulus::simd::Batch<T, Width> aligned_batch(aligned, batch_size, 1);
        articulus::simd::Batch<T, Width> general_batch(general, batch_size, 1);

        std::mt19937_64 generator(1234);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        for (int robot = 0; robot < batch_size; ++robot) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                const T value = static_cast<T>(2.5 * unit(generator));
                aligned_batch.q_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = value;
                general_batch.q_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = value;
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                const T v = static_cast<T>(1.5 * unit(generator));
                const T a = static_cast<T>(1.5 * unit(generator));
                const T tau = static_cast<T>(1.5 * unit(generator));
                aligned_batch.v_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = v;
                general_batch.v_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = v;
                aligned_batch.a_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = a;
                general_batch.a_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = a;
                aligned_batch.tau_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = tau;
                general_batch.tau_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = tau;
            }
        }

        std::vector<articulus::SE3<T>> poses_a(static_cast<std::size_t>(bodies) * batch_size);
        std::vector<articulus::SE3<T>> poses_g(static_cast<std::size_t>(bodies) * batch_size);
        articulus::simd::forward_kinematics(aligned, aligned_batch, poses_a.data());
        articulus::simd::forward_kinematics(general, general_batch, poses_g.data());
        for (std::size_t index = 0; index < poses_a.size(); ++index) {
            expect_pose_near(poses_a[index], poses_g[index], static_cast<T>(tolerance),
                "SIMD axis-aligned FK matches the general path");
        }

        articulus::simd::rnea(aligned, aligned_batch);
        articulus::simd::rnea(general, general_batch);
        articulus::simd::aba(aligned, aligned_batch);
        articulus::simd::aba(general, general_batch);
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::size_t index = static_cast<std::size_t>(coordinate) * batch_size + robot;
                const double tau_scale
                    = 1.0 + std::abs(static_cast<double>(general_batch.tau_data()[index]));
                const double acc_scale
                    = 1.0 + std::abs(static_cast<double>(general_batch.a_data()[index]));
                expect_near(aligned_batch.tau_data()[index], general_batch.tau_data()[index],
                    tolerance * tau_scale, "SIMD axis-aligned RNEA matches the general path");
                expect_near(aligned_batch.a_data()[index], general_batch.a_data()[index],
                    tolerance * acc_scale, "SIMD axis-aligned ABA matches the general path");
            }
        }

        std::vector<T> jacobian_a(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> jacobian_g(static_cast<std::size_t>(6) * nv * batch_size);
        articulus::simd::body_jacobian(aligned, aligned_batch, bodies - 1, jacobian_a.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::simd::body_jacobian(general, general_batch, bodies - 1, jacobian_g.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < jacobian_a.size(); ++index) {
            expect_near(jacobian_a[index], jacobian_g[index], tolerance,
                "SIMD axis-aligned Jacobian matches the general path");
        }
    }

    // Mimic model: Body poses and velocities.
    template <class T, int Width> void test_mimic_kinematics(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        expect(model.num_mimic_joints() == 3, "model has mimic joints");
        const int batch_size = Width + 1;
        const int bodies = model.num_bodies();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<articulus::SE3<T>> poses(static_cast<std::size_t>(bodies) * batch_size);
        std::vector<articulus::SpatialMotion<T>> velocities(poses.size());
        articulus::simd::forward_kinematics(model, workspace, in.q.data(), poses.data());
        articulus::simd::forward_velocities(
            model, workspace, in.q.data(), in.v.data(), velocities.data());

        const T tolerance = simd_mimic::tolerance<T>;
        articulus::Workspace<T> scalar_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<articulus::SE3<T>> pose(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialMotion<T>> velocity(static_cast<std::size_t>(bodies));
            articulus::forward_kinematics(
                model, scalar_workspace, in.q_env[environment].data(), pose.data());
            articulus::forward_velocities(model, scalar_workspace, in.q_env[environment].data(),
                in.v_env[environment].data(), velocity.data());
            for (int body = 0; body < bodies; ++body) {
                const std::size_t index = static_cast<std::size_t>(body) * batch_size + environment;
                expect_near(poses[index].translation.x, pose[body].translation.x, tolerance,
                    "SIMD mimic pose x");
                expect_near(poses[index].translation.y, pose[body].translation.y, tolerance,
                    "SIMD mimic pose y");
                expect_near(poses[index].translation.z, pose[body].translation.z, tolerance,
                    "SIMD mimic pose z");
                expect_near(velocities[index].angular.x, velocity[body].angular.x, tolerance,
                    "SIMD mimic body velocity");
                expect_near(velocities[index].linear.y, velocity[body].linear.y, tolerance,
                    "SIMD mimic body velocity");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "fk_batch<float, native>",
                [] {
                    test_fk_batch<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "fk_batch<float, 1>",
                [] { test_fk_batch<float, 1>(models::joint_family_chain<float>()); } },
            { "fk_batch<double, native>",
                [] {
                    test_fk_batch<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "velocities_workspace<float, native>",
                [] {
                    test_velocities_workspace<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "velocities_workspace<float, 1>",
                [] { test_velocities_workspace<float, 1>(models::joint_family_chain<float>()); } },
            { "velocities_workspace<double, native>",
                [] {
                    test_velocities_workspace<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "accelerations_workspace<float, native>",
                [] {
                    test_accelerations_workspace<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "accelerations_workspace<float, 1>",
                [] {
                    test_accelerations_workspace<float, 1>(models::joint_family_chain<float>());
                } },
            { "accelerations_workspace<double, native>",
                [] {
                    test_accelerations_workspace<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "velocities_batch<float, native>",
                [] {
                    test_velocities_batch<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "velocities_batch<float, 1>",
                [] { test_velocities_batch<float, 1>(models::joint_family_chain<float>()); } },
            { "velocities_batch<double, native>",
                [] {
                    test_velocities_batch<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "accelerations_batch<float, native>",
                [] {
                    test_accelerations_batch<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "accelerations_batch<float, 1>",
                [] { test_accelerations_batch<float, 1>(models::joint_family_chain<float>()); } },
            { "accelerations_batch<double, native>",
                [] {
                    test_accelerations_batch<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "world_reference_frame<float, native>",
                [] {
                    test_world_reference_frame<float, articulus::simd::native_width_v<float>>();
                } },
            { "world_reference_frame<float, 1>", [] { test_world_reference_frame<float, 1>(); } },
            { "world_reference_frame<double, native>",
                [] {
                    test_world_reference_frame<double, articulus::simd::native_width_v<double>>();
                } },
            { "screw_cylindrical_translation_fk<float, native>",
                [] {
                    test_screw_cylindrical_translation_fk<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "screw_cylindrical_translation_fk<float, 1>",
                [] { test_screw_cylindrical_translation_fk<float, 1>(); } },
            { "screw_cylindrical_translation_fk<double, native>",
                [] {
                    test_screw_cylindrical_translation_fk<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "batch_matches_tilted<float, native>",
                [] {
                    check_batch_matches_tilted<float, articulus::simd::native_width_v<float>>(2e-3);
                } },
            { "batch_matches_tilted<float, 1>",
                [] { check_batch_matches_tilted<float, 1>(2e-3); } },
            { "batch_matches_tilted<double, native>",
                [] {
                    check_batch_matches_tilted<double, articulus::simd::native_width_v<double>>(
                        1e-6);
                } },
            { "batch_matches_tilted<double, 1>",
                [] { check_batch_matches_tilted<double, 1>(1e-6); } },
            { "mimic<float, native>(1)",
                [] { test_mimic_kinematics<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] { test_mimic_kinematics<double, articulus::simd::native_width_v<double>>(1); } },
            { "mimic<double, native>(2)",
                [] { test_mimic_kinematics<double, articulus::simd::native_width_v<double>>(2); } },
            { "mimic<double, 1>(1)", [] { test_mimic_kinematics<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] {
                    test_mimic_kinematics<float, articulus::simd::native_width_v<float>>(1, true);
                } },
            { "mimic<double, native>(2, true)",
                [] {
                    test_mimic_kinematics<double, articulus::simd::native_width_v<double>>(2, true);
                } },
        };
    }

} // namespace articulus_test::simd_kinematics
