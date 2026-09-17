#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../support/assertions.hpp"

namespace articulus_test::property_algorithm
{

    struct Random
    {
        explicit Random(std::uint64_t seed) : generator(seed) { }

        double uniform(double low, double high)
        {
            return std::uniform_real_distribution<double>(low, high)(generator);
        }

        articulus::Vec3<double> vector(double low, double high)
        {
            return { uniform(low, high), uniform(low, high), uniform(low, high) };
        }

        articulus::Vec2<double> vector2(double low, double high)
        {
            return { uniform(low, high), uniform(low, high) };
        }

        articulus::Vec3<double> axis()
        {
            articulus::Vec3<double> value;
            do {
                value = vector(-1.0, 1.0);
            } while (
                value.squared_norm() < articulus::math::constants<double>::small_angle_squared);
            return value.normalized();
        }

        articulus::SO3<double> rotation(
            double maximum_angle = articulus::math::constants<double>::pi
                - articulus::math::constants<double>::finite_difference_step)
        {
            return articulus::SO3<double>::exp(axis() * uniform(-maximum_angle, maximum_angle));
        }

        std::mt19937_64 generator;
    };

    template <class T>
    void check_joint_subspace(
        const articulus::JointModelView<T>& joint, const T* v, int nv, T tolerance)
    {
        articulus::SpatialMotion<T> accumulated;
        for (int column = 0; column < nv; ++column) {
            const articulus::SpatialMotion<T> subspace = joint.motion_subspace(column);
            accumulated += articulus::SpatialMotion<T> { subspace.angular * v[column],
                subspace.linear * v[column] };
        }
        expect_motion_near(accumulated, joint.motion(v), tolerance,
            "joint motion does not match its motion subspaces");

        std::array<T, 36> jacobian { };
        joint.jacobian(jacobian.data());
        for (int column = 0; column < nv; ++column) {
            const articulus::SpatialMotion<T> subspace = joint.motion_subspace(column);
            expect_near(jacobian[6 * column + 0], subspace.angular.x, tolerance,
                "joint Jacobian angular x");
            expect_near(jacobian[6 * column + 1], subspace.angular.y, tolerance,
                "joint Jacobian angular y");
            expect_near(jacobian[6 * column + 2], subspace.angular.z, tolerance,
                "joint Jacobian angular z");
            expect_near(
                jacobian[6 * column + 3], subspace.linear.x, tolerance, "joint Jacobian linear x");
            expect_near(
                jacobian[6 * column + 4], subspace.linear.y, tolerance, "joint Jacobian linear y");
            expect_near(
                jacobian[6 * column + 5], subspace.linear.z, tolerance, "joint Jacobian linear z");
        }
    }

    articulus::Model<double> make_scalar_chain()
    {
        using T = double;
        Random random(0x19e4c2a7ULL);
        articulus::Model<T> model;
        model.add_root("root");
        for (int i = 0; i < 7; ++i) {
            const articulus::Vec3<T> axis = random.axis();
            const articulus::SE3<T> placement { random.rotation(0.7), random.vector(-0.8, 0.8) };
            const articulus::Mat3<T> inertia_com { 1.0 + 0.1 * i, 0.02, 0.01, 0.02, 1.2 + 0.1 * i,
                0.03, 0.01, 0.03, 1.4 + 0.1 * i };
            const auto inertia = articulus::SpatialInertia<T>::from_com(
                0.8 + 0.2 * i, random.vector(-0.2, 0.2), inertia_com);
            const auto joint = i % 2 == 0 ? articulus::JointModel<T>::revolute(axis)
                                          : articulus::JointModel<T>::prismatic(axis);
            model.add_body("body" + std::to_string(i), i, joint, placement, inertia);
        }
        model.add_frame(
            "tip", 7, articulus::SE3<T> { random.rotation(0.4), random.vector(-0.3, 0.3) });
        model.add_frame(
            "root_sensor", 0, articulus::SE3<T> { random.rotation(0.4), random.vector(-0.3, 0.3) });
        return model;
    }

    double potential_energy(const articulus::Model<double>& model,
        articulus::Workspace<double>& workspace, const std::vector<double>& q)
    {
        articulus::forward_kinematics(model, workspace, q.data());
        double energy = 0.0;
        for (int body = 0; body < model.num_bodies(); ++body) {
            const auto& inertia = model.inertia()[body];
            energy -= inertia.mass * model.gravity().dot(workspace.pose[body].act(inertia.center));
        }
        return energy;
    }

    void test_model_algorithms_and_edges()
    {
        using T = double;
        articulus::Model<T> empty;
        articulus::Workspace<T> empty_workspace(empty);
        articulus::forward_kinematics(empty, empty_workspace, static_cast<const T*>(nullptr));
        articulus::rnea(empty, empty_workspace, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<T*>(nullptr));

        articulus::Model<T> model;
        expect_throws(
            [&] {
                model.add_body(
                    "invalid", 0, articulus::JointModel<T>::fixed(), articulus::SE3<T>::identity());
            },
            "body before root must fail");
        model.add_root("root");
        expect_throws([&] { model.add_root("second"); }, "second root must fail");
        const int fixed_body = model.add_body("fixed", 0, articulus::JointModel<T>::fixed(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 1.0, 2.0, 3.0 } });
        expect(fixed_body == 1, "fixed body index");
        expect_throws(
            [&] {
                model.add_body("bad_parent", 99, articulus::JointModel<T>::fixed(),
                    articulus::SE3<T>::identity());
            },
            "out-of-range parent must fail");
        expect_throws(
            [&] {
                model.add_body(
                    "fixed", 0, articulus::JointModel<T>::fixed(), articulus::SE3<T>::identity());
            },
            "duplicate body must fail");
        const int frame = model.add_frame("sensor", fixed_body);
        expect(frame == 0 && model.frame_index("sensor") == 0, "frame index");
        expect_throws([&] { model.add_frame("sensor", fixed_body); }, "duplicate frame must fail");
        expect_throws([&] { model.add_frame("bad", 99); }, "invalid frame parent must fail");
        expect_throws([&] { model.add_frame("fixed", fixed_body); }, "body/frame name collision");
        expect_throws([&] { model.body_index("missing"); }, "missing body lookup must fail");
        expect_throws([&] { model.frame_index("missing"); }, "missing frame lookup must fail");

        articulus::Workspace<T> fixed_workspace(model);
        T fixed_q[1] { };
        articulus::forward_kinematics(model, fixed_workspace, fixed_q);
        expect_vec_near(
            fixed_workspace.pose[1].translation, { 1.0, 2.0, 3.0 }, 1e-13, "fixed body FK");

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

        const int target_body = chain.num_bodies() - 1;
        const int target_frame = chain.frame_index("tip");
        std::array<T, 42> local_body_jacobian { };
        std::array<T, 42> world_body_jacobian { };
        std::array<T, 42> local_frame_jacobian { };
        std::array<T, 42> world_frame_jacobian { };
        articulus::body_jacobian(chain, workspace, q.data(), target_body,
            local_body_jacobian.data(), articulus::ReferenceFrame::Local);
        articulus::body_jacobian(chain, workspace, q.data(), target_body,
            world_body_jacobian.data(), articulus::ReferenceFrame::World);
        articulus::frame_jacobian(chain, workspace, q.data(), target_frame,
            local_frame_jacobian.data(), articulus::ReferenceFrame::Local);
        articulus::frame_jacobian(chain, workspace, q.data(), target_frame,
            world_frame_jacobian.data(), articulus::ReferenceFrame::World);

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int coordinate = 0; coordinate < chain.nq(); ++coordinate) {
            std::vector<T> q_plus = q;
            q_plus[coordinate] += epsilon;
            articulus::Workspace<T> plus_workspace(chain);
            articulus::forward_kinematics(chain, plus_workspace, q_plus.data());

            const articulus::SE3<T>& body_pose = workspace.pose[target_body];
            const articulus::SE3<T>& body_plus_pose = plus_workspace.pose[target_body];
            const articulus::Twist6<T> body_local_delta
                = (body_pose.inverse() * body_plus_pose).log();
            const articulus::Vec3<T> body_world_angular
                = (body_plus_pose.rotation * body_pose.rotation.inverse()).log();
            const articulus::Vec3<T> body_world_linear
                = body_plus_pose.translation - body_pose.translation;
            expect_near(local_body_jacobian[6 * coordinate + 0],
                body_local_delta.angular.x / epsilon, 4e-6, "local body Jacobian angular x");
            expect_near(local_body_jacobian[6 * coordinate + 1],
                body_local_delta.angular.y / epsilon, 4e-6, "local body Jacobian angular y");
            expect_near(local_body_jacobian[6 * coordinate + 2],
                body_local_delta.angular.z / epsilon, 4e-6, "local body Jacobian angular z");
            expect_near(local_body_jacobian[6 * coordinate + 3],
                body_local_delta.linear.x / epsilon, 4e-6, "local body Jacobian linear x");
            expect_near(local_body_jacobian[6 * coordinate + 4],
                body_local_delta.linear.y / epsilon, 4e-6, "local body Jacobian linear y");
            expect_near(local_body_jacobian[6 * coordinate + 5],
                body_local_delta.linear.z / epsilon, 4e-6, "local body Jacobian linear z");
            expect_near(world_body_jacobian[6 * coordinate + 0], body_world_angular.x / epsilon,
                4e-6, "world body Jacobian angular x");
            expect_near(world_body_jacobian[6 * coordinate + 1], body_world_angular.y / epsilon,
                4e-6, "world body Jacobian angular y");
            expect_near(world_body_jacobian[6 * coordinate + 2], body_world_angular.z / epsilon,
                4e-6, "world body Jacobian angular z");
            expect_near(world_body_jacobian[6 * coordinate + 3], body_world_linear.x / epsilon,
                4e-6, "world body Jacobian linear x");
            expect_near(world_body_jacobian[6 * coordinate + 4], body_world_linear.y / epsilon,
                4e-6, "world body Jacobian linear y");
            expect_near(world_body_jacobian[6 * coordinate + 5], body_world_linear.z / epsilon,
                4e-6, "world body Jacobian linear z");

            const articulus::SE3<T>& frame_pose = workspace.frame_pose[target_frame];
            const articulus::SE3<T>& frame_plus_pose
                = plus_workspace.pose[chain.frames()[target_frame].parent_body]
                * chain.frames()[target_frame].Xframe.to_pose();
            const articulus::Twist6<T> frame_local_delta
                = (frame_pose.inverse() * frame_plus_pose).log();
            const articulus::Vec3<T> frame_world_angular
                = (frame_plus_pose.rotation * frame_pose.rotation.inverse()).log();
            const articulus::Vec3<T> frame_world_linear
                = frame_plus_pose.translation - frame_pose.translation;
            expect_near(local_frame_jacobian[6 * coordinate + 0],
                frame_local_delta.angular.x / epsilon, 4e-6, "local frame Jacobian angular x");
            expect_near(local_frame_jacobian[6 * coordinate + 1],
                frame_local_delta.angular.y / epsilon, 4e-6, "local frame Jacobian angular y");
            expect_near(local_frame_jacobian[6 * coordinate + 2],
                frame_local_delta.angular.z / epsilon, 4e-6, "local frame Jacobian angular z");
            expect_near(local_frame_jacobian[6 * coordinate + 3],
                frame_local_delta.linear.x / epsilon, 4e-6, "local frame Jacobian linear x");
            expect_near(local_frame_jacobian[6 * coordinate + 4],
                frame_local_delta.linear.y / epsilon, 4e-6, "local frame Jacobian linear y");
            expect_near(local_frame_jacobian[6 * coordinate + 5],
                frame_local_delta.linear.z / epsilon, 4e-6, "local frame Jacobian linear z");
            expect_near(world_frame_jacobian[6 * coordinate + 0], frame_world_angular.x / epsilon,
                4e-6, "world frame Jacobian angular x");
            expect_near(world_frame_jacobian[6 * coordinate + 1], frame_world_angular.y / epsilon,
                4e-6, "world frame Jacobian angular y");
            expect_near(world_frame_jacobian[6 * coordinate + 2], frame_world_angular.z / epsilon,
                4e-6, "world frame Jacobian angular z");
            expect_near(world_frame_jacobian[6 * coordinate + 3], frame_world_linear.x / epsilon,
                4e-6, "world frame Jacobian linear x");
            expect_near(world_frame_jacobian[6 * coordinate + 4], frame_world_linear.y / epsilon,
                4e-6, "world frame Jacobian linear y");
            expect_near(world_frame_jacobian[6 * coordinate + 5], frame_world_linear.z / epsilon,
                4e-6, "world frame Jacobian linear z");
        }

        chain.set_gravity({ 0.7, -3.2, -9.1 });
        std::vector<T> tau(chain.nv());
        std::fill(v.begin(), v.end(), 0.0);
        std::fill(a.begin(), a.end(), 0.0);
        articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
        const T energy_epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int coordinate = 0; coordinate < chain.nq(); ++coordinate) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[coordinate] += energy_epsilon;
            q_minus[coordinate] -= energy_epsilon;
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            const T derivative = (potential_energy(chain, plus_workspace, q_plus)
                                     - potential_energy(chain, minus_workspace, q_minus))
                / (2.0 * energy_epsilon);
            expect_near(tau[coordinate], derivative, 3e-6, "RNEA gravity gradient");
        }

        chain.set_gravity({ 0.0, 0.0, 0.0 });
        std::vector<std::vector<T>> mass_matrix(
            chain.nv(), std::vector<T>(static_cast<std::size_t>(chain.nv())));
        for (int column = 0; column < chain.nv(); ++column) {
            std::fill(a.begin(), a.end(), 0.0);
            a[column] = 1.0;
            articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
            for (int row = 0; row < chain.nv(); ++row) {
                mass_matrix[row][column] = tau[row];
            }
        }
        for (int row = 0; row < chain.nv(); ++row) {
            for (int column = 0; column < chain.nv(); ++column) {
                expect_near(mass_matrix[row][column], mass_matrix[column][row], 2e-10,
                    "RNEA mass matrix symmetry");
            }
        }
        std::fill(a.begin(), a.end(), 0.0);
        for (int coordinate = 0; coordinate < chain.nv(); ++coordinate) {
            a[coordinate] = random.uniform(-1.0, 1.0);
        }
        articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
        for (int row = 0; row < chain.nv(); ++row) {
            T expected { };
            for (int column = 0; column < chain.nv(); ++column) {
                expected += mass_matrix[row][column] * a[column];
            }
            expect_near(tau[row], expected, 3e-10, "RNEA mass matrix application");
        }

        articulus::Model<T> manifold_model;
        manifold_model.add_root();
        manifold_model.add_body(
            "ball", 0, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        articulus::BatchState<T> state(manifold_model, 3);
        expect(state.q.size() == 12 && state.v.size() == 9, "batch state storage size");
        for (int environment = 0; environment < state.batch_size; ++environment) {
            expect_near(state.q_at(0)[environment], 1.0, 0.0, "batch neutral quaternion");
            for (int coordinate = 1; coordinate < state.nq; ++coordinate) {
                expect_near(
                    state.q_at(coordinate)[environment], 0.0, 0.0, "batch neutral configuration");
            }
        }
        articulus::BatchState<T> empty_state(manifold_model, 0);
        expect(empty_state.q.empty() && empty_state.v.empty(), "zero-sized batch state");
    }

    void run() { test_model_algorithms_and_edges(); }

} // namespace articulus_test::property_algorithm
