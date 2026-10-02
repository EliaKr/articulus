#include <articulus/articulus.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/crba_derivatives.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/crba_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>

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

    // A branching tree (one body with two children), unlike make_scalar_chain()'s
    // pure serial chain. crba_derivatives() needs this: M(q) is exactly
    // zero for two joints that are neither ancestor nor descendant of each
    // other (e.g. two siblings), but its inverse generally is not - a plain
    // chain can never exercise that fill-in, since every pair of joints in a
    // chain already is an ancestor/descendant pair.
    articulus::Model<double> make_scalar_branch()
    {
        using T = double;
        Random random(0x2b6f7c31ULL);
        articulus::Model<T> model;
        model.add_root("root");
        const auto add = [&](const char* name, int parent, bool prismatic) {
            const articulus::Vec3<T> axis = random.axis();
            const articulus::SE3<T> placement { random.rotation(0.7), random.vector(-0.8, 0.8) };
            const articulus::Mat3<T> inertia_com { 1.0, 0.02, 0.01, 0.02, 1.2, 0.03, 0.01, 0.03,
                1.4 };
            const auto inertia = articulus::SpatialInertia<T>::from_com(
                0.9, random.vector(-0.2, 0.2), inertia_com);
            const auto joint = prismatic ? articulus::JointModel<T>::prismatic(axis)
                                         : articulus::JointModel<T>::revolute(axis);
            return model.add_body(name, parent, joint, placement, inertia);
        };
        const int a = add("a", 0, false);
        const int b = add("b", a, true);
        add("c", a, false);
        const int d = add("d", b, false);
        add("e", b, true);
        add("f", d, false);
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
            world_body_jacobian.data(), articulus::ReferenceFrame::LocalWorldAligned);
        articulus::frame_jacobian(chain, workspace, q.data(), target_frame,
            local_frame_jacobian.data(), articulus::ReferenceFrame::Local);
        articulus::frame_jacobian(chain, workspace, q.data(), target_frame,
            world_frame_jacobian.data(), articulus::ReferenceFrame::LocalWorldAligned);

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

    // Analytical (closed-form) derivatives of RNEA and ABA, and the
    // recursive mass-matrix inverse aba_derivatives() reuses. Cross-checked
    // against central finite differences of the primal algorithms - an
    // independent oracle from the derivation itself, the same role the
    // existing "RNEA gravity gradient" and "RNEA mass matrix" checks above
    // play for RNEA's own q-derivative and dtau/da.
    void test_analytical_derivatives()
    {
        using T = double;
        articulus::Model<T> chain = make_scalar_chain();
        chain.set_gravity({ 0.7, -3.2, -9.1 });
        const int nv = chain.nv();
        const int nq = chain.nq();

        Random random(0x8c1a5e93ULL);
        std::vector<T> q(static_cast<std::size_t>(nq));
        std::vector<T> v(static_cast<std::size_t>(nv));
        std::vector<T> a(static_cast<std::size_t>(nv));
        std::vector<T> tau(static_cast<std::size_t>(nv));
        for (int i = 0; i < nq; ++i) {
            q[static_cast<std::size_t>(i)] = random.uniform(-2.0, 2.0);
        }
        for (int i = 0; i < nv; ++i) {
            v[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            a[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            tau[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
        }

        articulus::Workspace<T> workspace(chain);
        articulus::DerivativeWorkspace<T> derivatives(chain);
        std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::rnea_derivatives(chain, workspace, derivatives, q.data(), v.data(), a.data(),
            dtau_dq.data(), dtau_dv.data());

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(nv));
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            articulus::rnea(
                chain, plus_workspace, q_plus.data(), v.data(), a.data(), tau_plus.data());
            articulus::rnea(
                chain, minus_workspace, q_minus.data(), v.data(), a.data(), tau_minus.data());

            std::vector<T> v_plus = v;
            std::vector<T> v_minus = v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_v_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_v_minus(static_cast<std::size_t>(nv));
            articulus::rnea(
                chain, plus_workspace, q.data(), v_plus.data(), a.data(), tau_v_plus.data());
            articulus::rnea(
                chain, minus_workspace, q.data(), v_minus.data(), a.data(), tau_v_minus.data());

            for (int row = 0; row < nv; ++row) {
                const T fd_dq = (tau_plus[static_cast<std::size_t>(row)]
                                    - tau_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(dtau_dq[static_cast<std::size_t>(row) * nv + column], fd_dq, 2e-5,
                    "rnea_derivatives dtau_dq");
                const T fd_dv = (tau_v_plus[static_cast<std::size_t>(row)]
                                    - tau_v_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(dtau_dv[static_cast<std::size_t>(row) * nv + column], fd_dv, 2e-5,
                    "rnea_derivatives dtau_dv");
            }
        }

        // dtau/da is exactly the mass matrix M (RNEA is linear in a), and
        // crba_derivatives()'s Minv must invert it - reuse the same
        // "mass matrix via RNEA columns" construction the test above uses
        // for M itself, so this checks crba_derivatives() against an
        // oracle built by a completely different route (RNEA, not CRBA or
        // ABA's own articulated-inertia machinery). Gravity is nonzero here
        // (set above, for the derivative checks), so each column must
        // subtract the zero-acceleration baseline RNEA(q,0,0) - otherwise
        // every column picks up the same constant gravity-bias term and
        // this is no longer a mass-matrix column at all: M(q)e_j =
        // RNEA(q,v,e_j) - RNEA(q,v,0), not RNEA(q,v,e_j) alone.
        std::vector<T> mass_matrix(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> zero_v(static_cast<std::size_t>(nv), T(0));
        std::vector<T> basis(static_cast<std::size_t>(nv));
        std::vector<T> tau_column(static_cast<std::size_t>(nv));
        std::vector<T> tau_baseline(static_cast<std::size_t>(nv));
        articulus::rnea(
            chain, workspace, q.data(), zero_v.data(), basis.data(), tau_baseline.data());
        for (int column = 0; column < nv; ++column) {
            std::fill(basis.begin(), basis.end(), T(0));
            basis[static_cast<std::size_t>(column)] = T(1);
            articulus::rnea(
                chain, workspace, q.data(), zero_v.data(), basis.data(), tau_column.data());
            for (int row = 0; row < nv; ++row) {
                mass_matrix[static_cast<std::size_t>(row) * nv + column]
                    = tau_column[static_cast<std::size_t>(row)]
                    - tau_baseline[static_cast<std::size_t>(row)];
            }
        }
        std::vector<T> minv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::crba_derivatives(chain, workspace, q.data(), minv.data());
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                T sum { };
                for (int k = 0; k < nv; ++k) {
                    sum += minv[static_cast<std::size_t>(row) * nv + k]
                        * mass_matrix[static_cast<std::size_t>(k) * nv + column];
                }
                expect_near(sum, row == column ? T(1) : T(0), 1e-8, "crba_derivatives Minv * M");
            }
        }

        // A branching tree, where M has a genuinely zero (sibling) block
        // that Minv does not - see make_scalar_branch().
        articulus::Model<T> branch = make_scalar_branch();
        const int branch_nv = branch.nv();
        std::vector<T> branch_q(static_cast<std::size_t>(branch.nq()));
        for (int i = 0; i < branch.nq(); ++i) {
            branch_q[static_cast<std::size_t>(i)] = random.uniform(-1.5, 1.5);
        }
        articulus::Workspace<T> branch_workspace(branch);
        std::vector<T> branch_M(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_minv(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        articulus::crba(branch, branch_workspace, branch_q.data(), branch_M.data());
        articulus::crba_derivatives(branch, branch_workspace, branch_q.data(), branch_minv.data());
        for (int row = 0; row < branch_nv; ++row) {
            for (int column = 0; column < branch_nv; ++column) {
                T sum { };
                for (int k = 0; k < branch_nv; ++k) {
                    sum += branch_minv[static_cast<std::size_t>(row) * branch_nv + k]
                        * branch_M[static_cast<std::size_t>(k) * branch_nv + column];
                }
                expect_near(sum, row == column ? T(1) : T(0), 1e-8,
                    "crba_derivatives Minv * M (branching tree)");
            }
        }

        // A fixed (zero-DoF) body in the middle of a chain: descendants below
        // it must still see their ancestors' contribution to Minv.
        {
            articulus::Model<T> fixed_mid;
            fixed_mid.add_root("root");
            const auto add_joint
                = [&](const char* name, int parent, const articulus::JointModel<T>& joint) {
                      const articulus::Mat3<T> inertia_com { 1.0, 0.02, 0.01, 0.02, 1.2, 0.03, 0.01,
                          0.03, 1.4 };
                      return fixed_mid.add_body(name, parent, joint,
                          articulus::SE3<T> { random.rotation(0.7), random.vector(-0.5, 0.5) },
                          articulus::SpatialInertia<T>::from_com(
                              0.9, random.vector(-0.2, 0.2), inertia_com));
                  };
            const int first
                = add_joint("first", 0, articulus::JointModel<T>::revolute(random.axis()));
            const int fixed = add_joint("fixed", first, articulus::JointModel<T>::fixed());
            const int second
                = add_joint("second", fixed, articulus::JointModel<T>::revolute(random.axis()));
            const int third
                = add_joint("third", second, articulus::JointModel<T>::prismatic(random.axis()));
            add_joint("side", fixed, articulus::JointModel<T>::revolute(random.axis()));
            (void)third;
            const int fixed_nv = fixed_mid.nv();
            std::vector<T> fixed_q(static_cast<std::size_t>(fixed_mid.nq()));
            for (auto& value : fixed_q) {
                value = random.uniform(-1.5, 1.5);
            }
            articulus::Workspace<T> fixed_workspace(fixed_mid);
            std::vector<T> fixed_M(static_cast<std::size_t>(fixed_nv) * fixed_nv);
            std::vector<T> fixed_minv(static_cast<std::size_t>(fixed_nv) * fixed_nv);
            articulus::crba(fixed_mid, fixed_workspace, fixed_q.data(), fixed_M.data());
            articulus::crba_derivatives(
                fixed_mid, fixed_workspace, fixed_q.data(), fixed_minv.data());
            for (int row = 0; row < fixed_nv; ++row) {
                for (int column = 0; column < fixed_nv; ++column) {
                    T sum { };
                    for (int k = 0; k < fixed_nv; ++k) {
                        sum += fixed_minv[static_cast<std::size_t>(row) * fixed_nv + k]
                            * fixed_M[static_cast<std::size_t>(k) * fixed_nv + column];
                    }
                    expect_near(sum, row == column ? T(1) : T(0), 1e-8,
                        "crba_derivatives Minv * M (fixed body mid-chain)");
                }
            }
        }

        // rnea_derivatives()/aba_derivatives() on the branching tree too -
        // a pure chain can't exercise the backward pass's ancestor-range /
        // subtree-range dual restriction (every pair of joints in a chain
        // is already an ancestor/descendant pair, so a bug that dropped the
        // subtree-range half entirely could still pass a chain-only check).
        branch.set_gravity({ -1.1, 0.4, -8.9 });
        std::vector<T> branch_v(static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_a(static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_tau(static_cast<std::size_t>(branch_nv));
        for (int i = 0; i < branch_nv; ++i) {
            branch_v[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            branch_a[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            branch_tau[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
        }
        articulus::DerivativeWorkspace<T> branch_derivatives(branch);
        std::vector<T> branch_dtau_dq(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_dtau_dv(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        // Dirty the reused DerivativeWorkspace with an unrelated state first:
        // rnea_derivatives() only clears the scratch entries it accumulates
        // into, so a stale-state bug would show up as a mismatch on the
        // second call, not the first.
        {
            std::vector<T> other_q = branch_q;
            std::vector<T> other_v = branch_v;
            std::vector<T> other_a = branch_a;
            for (int i = 0; i < branch_nv; ++i) {
                other_q[static_cast<std::size_t>(i)] += 0.9;
                other_v[static_cast<std::size_t>(i)]
                    = -2.0 * other_v[static_cast<std::size_t>(i)] + 0.3;
                other_a[static_cast<std::size_t>(i)] = 1.7 - other_a[static_cast<std::size_t>(i)];
            }
            articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives,
                other_q.data(), other_v.data(), other_a.data(), branch_dtau_dq.data(),
                branch_dtau_dv.data());
            // Outputs are dense: structurally zero entries must be rewritten
            // even when the caller's buffers hold stale values.
            std::fill(branch_dtau_dq.begin(), branch_dtau_dq.end(), 1e30);
            std::fill(branch_dtau_dv.begin(), branch_dtau_dv.end(), -1e30);
        }
        articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives, branch_q.data(),
            branch_v.data(), branch_a.data(), branch_dtau_dq.data(), branch_dtau_dv.data());

        for (int column = 0; column < branch_nv; ++column) {
            std::vector<T> q_plus = branch_q;
            std::vector<T> q_minus = branch_q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(branch_nv));
            articulus::Workspace<T> branch_plus_workspace(branch);
            articulus::Workspace<T> branch_minus_workspace(branch);
            articulus::rnea(branch, branch_plus_workspace, q_plus.data(), branch_v.data(),
                branch_a.data(), tau_plus.data());
            articulus::rnea(branch, branch_minus_workspace, q_minus.data(), branch_v.data(),
                branch_a.data(), tau_minus.data());

            std::vector<T> v_plus = branch_v;
            std::vector<T> v_minus = branch_v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_v_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_v_minus(static_cast<std::size_t>(branch_nv));
            articulus::rnea(branch, branch_plus_workspace, branch_q.data(), v_plus.data(),
                branch_a.data(), tau_v_plus.data());
            articulus::rnea(branch, branch_minus_workspace, branch_q.data(), v_minus.data(),
                branch_a.data(), tau_v_minus.data());

            for (int row = 0; row < branch_nv; ++row) {
                const T fd_dq = (tau_plus[static_cast<std::size_t>(row)]
                                    - tau_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(branch_dtau_dq[static_cast<std::size_t>(row) * branch_nv + column],
                    fd_dq, 2e-5, "rnea_derivatives dtau_dq (branching tree)");
                const T fd_dv = (tau_v_plus[static_cast<std::size_t>(row)]
                                    - tau_v_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(branch_dtau_dv[static_cast<std::size_t>(row) * branch_nv + column],
                    fd_dv, 2e-5, "rnea_derivatives dtau_dv (branching tree)");
            }
        }

        // Euler's theorem: the bias force is quadratic in v, so (dtau/dv) v equals
        // 2 (RNEA(q,v,a) - RNEA(q,0,a)) exactly, with no finite-difference step.
        {
            std::vector<T> zero_velocity(static_cast<std::size_t>(branch_nv), T(0));
            std::vector<T> tau_full(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_static(static_cast<std::size_t>(branch_nv));
            articulus::rnea(branch, branch_workspace, branch_q.data(), branch_v.data(),
                branch_a.data(), tau_full.data());
            articulus::rnea(branch, branch_workspace, branch_q.data(), zero_velocity.data(),
                branch_a.data(), tau_static.data());
            for (int row = 0; row < branch_nv; ++row) {
                T product { };
                for (int column = 0; column < branch_nv; ++column) {
                    product += branch_dtau_dv[static_cast<std::size_t>(row) * branch_nv + column]
                        * branch_v[static_cast<std::size_t>(column)];
                }
                expect_near(product,
                    T(2)
                        * (tau_full[static_cast<std::size_t>(row)]
                            - tau_static[static_cast<std::size_t>(row)]),
                    1e-10, "rnea_derivatives dtau_dv homogeneity identity");
            }
        }

        // External forces are constant in each body's own frame; the analytical
        // derivatives must match finite differences of rnea() with them applied.
        {
            std::vector<articulus::SpatialForce<T>> external(
                static_cast<std::size_t>(branch.num_bodies()));
            for (auto& force : external) {
                force.torque = random.vector(-1.0, 1.0);
                force.force = random.vector(-1.0, 1.0);
            }
            std::vector<T> ext_dq(static_cast<std::size_t>(branch_nv) * branch_nv);
            std::vector<T> ext_dv(static_cast<std::size_t>(branch_nv) * branch_nv);
            articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives,
                branch_q.data(), branch_v.data(), branch_a.data(), external.data(), ext_dq.data(),
                ext_dv.data());
            for (int column = 0; column < branch_nv; ++column) {
                std::vector<T> q_plus = branch_q, q_minus = branch_q;
                std::vector<T> v_plus = branch_v, v_minus = branch_v;
                q_plus[static_cast<std::size_t>(column)] += epsilon;
                q_minus[static_cast<std::size_t>(column)] -= epsilon;
                v_plus[static_cast<std::size_t>(column)] += epsilon;
                v_minus[static_cast<std::size_t>(column)] -= epsilon;
                std::vector<T> tq_plus(static_cast<std::size_t>(branch_nv));
                std::vector<T> tq_minus(static_cast<std::size_t>(branch_nv));
                std::vector<T> tv_plus(static_cast<std::size_t>(branch_nv));
                std::vector<T> tv_minus(static_cast<std::size_t>(branch_nv));
                articulus::rnea(branch, branch_workspace, q_plus.data(), branch_v.data(),
                    branch_a.data(), external.data(), tq_plus.data());
                articulus::rnea(branch, branch_workspace, q_minus.data(), branch_v.data(),
                    branch_a.data(), external.data(), tq_minus.data());
                articulus::rnea(branch, branch_workspace, branch_q.data(), v_plus.data(),
                    branch_a.data(), external.data(), tv_plus.data());
                articulus::rnea(branch, branch_workspace, branch_q.data(), v_minus.data(),
                    branch_a.data(), external.data(), tv_minus.data());
                for (int row = 0; row < branch_nv; ++row) {
                    const std::size_t r = static_cast<std::size_t>(row);
                    expect_near(ext_dq[r * branch_nv + column],
                        (tq_plus[r] - tq_minus[r]) / (2.0 * epsilon), 2e-5,
                        "rnea_derivatives dtau_dq with external forces");
                    expect_near(ext_dv[r * branch_nv + column],
                        (tv_plus[r] - tv_minus[r]) / (2.0 * epsilon), 2e-5,
                        "rnea_derivatives dtau_dv with external forces");
                }
            }
        }

        std::vector<T> branch_ddq_dq(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_ddq_dv(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_ddq_dtau(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        articulus::aba_derivatives(branch, branch_workspace, branch_derivatives, branch_q.data(),
            branch_v.data(), branch_tau.data(), branch_ddq_dq.data(), branch_ddq_dv.data(),
            branch_ddq_dtau.data());

        for (int column = 0; column < branch_nv; ++column) {
            std::vector<T> q_plus = branch_q;
            std::vector<T> q_minus = branch_q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_q_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> a_q_minus(static_cast<std::size_t>(branch_nv));
            articulus::Workspace<T> branch_plus_workspace(branch);
            articulus::Workspace<T> branch_minus_workspace(branch);
            articulus::aba(branch, branch_plus_workspace, q_plus.data(), branch_v.data(),
                branch_tau.data(), a_q_plus.data());
            articulus::aba(branch, branch_minus_workspace, q_minus.data(), branch_v.data(),
                branch_tau.data(), a_q_minus.data());

            std::vector<T> v_plus = branch_v;
            std::vector<T> v_minus = branch_v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_v_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> a_v_minus(static_cast<std::size_t>(branch_nv));
            articulus::aba(branch, branch_plus_workspace, branch_q.data(), v_plus.data(),
                branch_tau.data(), a_v_plus.data());
            articulus::aba(branch, branch_minus_workspace, branch_q.data(), v_minus.data(),
                branch_tau.data(), a_v_minus.data());

            std::vector<T> tau_plus = branch_tau;
            std::vector<T> tau_minus = branch_tau;
            tau_plus[static_cast<std::size_t>(column)] += epsilon;
            tau_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_tau_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> a_tau_minus(static_cast<std::size_t>(branch_nv));
            articulus::aba(branch, branch_plus_workspace, branch_q.data(), branch_v.data(),
                tau_plus.data(), a_tau_plus.data());
            articulus::aba(branch, branch_minus_workspace, branch_q.data(), branch_v.data(),
                tau_minus.data(), a_tau_minus.data());

            for (int row = 0; row < branch_nv; ++row) {
                expect_near(branch_ddq_dq[static_cast<std::size_t>(row) * branch_nv + column],
                    (a_q_plus[static_cast<std::size_t>(row)]
                        - a_q_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dq (branching tree)");
                expect_near(branch_ddq_dv[static_cast<std::size_t>(row) * branch_nv + column],
                    (a_v_plus[static_cast<std::size_t>(row)]
                        - a_v_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dv (branching tree)");
                expect_near(branch_ddq_dtau[static_cast<std::size_t>(row) * branch_nv + column],
                    (a_tau_plus[static_cast<std::size_t>(row)]
                        - a_tau_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dtau (branching tree)");
            }
        }

        // ABA derivatives: not a separate recursion, but the chain rule
        // through rnea_derivatives() and crba_derivatives() above - check
        // the composed result against finite differences of aba() directly,
        // rather than re-deriving the same chain rule in the test.
        std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::aba_derivatives(chain, workspace, derivatives, q.data(), v.data(), tau.data(),
            ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_q_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_q_minus(static_cast<std::size_t>(nv));
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            articulus::aba(
                chain, plus_workspace, q_plus.data(), v.data(), tau.data(), a_q_plus.data());
            articulus::aba(
                chain, minus_workspace, q_minus.data(), v.data(), tau.data(), a_q_minus.data());

            std::vector<T> v_plus = v;
            std::vector<T> v_minus = v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_v_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_v_minus(static_cast<std::size_t>(nv));
            articulus::aba(
                chain, plus_workspace, q.data(), v_plus.data(), tau.data(), a_v_plus.data());
            articulus::aba(
                chain, minus_workspace, q.data(), v_minus.data(), tau.data(), a_v_minus.data());

            std::vector<T> tau_plus = tau;
            std::vector<T> tau_minus = tau;
            tau_plus[static_cast<std::size_t>(column)] += epsilon;
            tau_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_tau_minus(static_cast<std::size_t>(nv));
            articulus::aba(
                chain, plus_workspace, q.data(), v.data(), tau_plus.data(), a_tau_plus.data());
            articulus::aba(
                chain, minus_workspace, q.data(), v.data(), tau_minus.data(), a_tau_minus.data());

            for (int row = 0; row < nv; ++row) {
                expect_near(ddq_dq[static_cast<std::size_t>(row) * nv + column],
                    (a_q_plus[static_cast<std::size_t>(row)]
                        - a_q_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dq");
                expect_near(ddq_dv[static_cast<std::size_t>(row) * nv + column],
                    (a_v_plus[static_cast<std::size_t>(row)]
                        - a_v_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dv");
                expect_near(ddq_dtau[static_cast<std::size_t>(row) * nv + column],
                    (a_tau_plus[static_cast<std::size_t>(row)]
                        - a_tau_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dtau");
            }
        }
    }

    // A joint-space inertia that is not positive (a massless body on a revolute
    // joint) must be reported like ABA does: the call throws and every output is
    // NaN, never stale or partly written. crba_derivatives() has no
    // acceleration output, so the failure handler must not touch one.
    void test_inverse_failure_policy()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        model.add_body("massless", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.1), T(0), T(0) } },
            articulus::SpatialInertia<T> { });
        articulus::Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        const T q[] = { T(0.3) };
        const T v[] = { T(0) };
        const T tau[] = { T(0) };

        T minv[] = { T(7) };
        expect_throws([&] { articulus::crba_derivatives(model, workspace, q, minv); },
            "Minv accepted a non-positive joint-space inertia");
        expect(std::isnan(minv[0]), "Minv left a stale value after failing");

        T ddq_dq[] = { T(7) }, ddq_dv[] = { T(7) }, ddq_dtau[] = { T(7) }, a[] = { T(7) };
        expect_throws(
            [&] {
                articulus::aba_derivatives(
                    model, workspace, derivatives, q, v, tau, ddq_dq, ddq_dv, ddq_dtau, a);
            },
            "ABA derivatives accepted a non-positive joint-space inertia");
        expect(std::isnan(ddq_dq[0]) && std::isnan(ddq_dv[0]) && std::isnan(ddq_dtau[0])
                && std::isnan(a[0]),
            "ABA derivatives left a stale value after failing");
    }

    // aba_derivatives()'s sparse chain-rule step (negated_sparse_products,
    // algorithm/aba_derivatives.hpp) has a hand-written AVX2/FMA fast path for both `float`
    // and `double`; test_analytical_derivatives() above only ever instantiates T = double,
    // and its chain/branch models are narrower than either fast path's row-block width, so
    // neither fast path's masked tail (the case where a block only partially fills, e.g. the
    // last block of a model whose nv is not a multiple of the block width) was exercised by
    // any existing test. This checks aba_derivatives() in float on a 40-joint chain: wide
    // enough that the float path's 32-row blocking crosses a block boundary (one full block,
    // one partial/masked block), against central finite differences of aba(), plus a
    // Minv * M = I cross-check of ddq_dtau against the same RNEA-column mass-matrix oracle
    // test_analytical_derivatives() uses.
    void test_aba_derivatives_float_wide_chain()
    {
        using T = float;
        constexpr int n = 40;
        articulus::Model<T> chain;
        chain.add_root();
        int parent = 0;
        std::mt19937 rng(0x51de41f2u);
        std::uniform_real_distribution<T> angle(-0.4F, 0.4F);
        for (int i = 0; i < n; ++i) {
            const articulus::Vec3<T> axis = i % 3 == 0
                ? articulus::Vec3<T> { 1, 0, 0 }
                : (i % 3 == 1 ? articulus::Vec3<T> { 0, 1, 0 } : articulus::Vec3<T> { 0, 0, 1 });
            const auto inertia = articulus::SpatialInertia<T>::from_com(T(1) + T(0.1) * T(i),
                { T(0.05), T(0.02), T(0.01) }, articulus::Mat3<T>::identity());
            articulus::SE3<T> placement = articulus::SE3<T>::identity();
            placement.translation = { T(0.1), T(0), T(0.05) };
            parent = chain.add_body("link" + std::to_string(i), parent,
                articulus::JointModel<T>::revolute(axis), placement, inertia);
        }
        chain.set_gravity({ T(0.7), T(-3.2), T(-9.1) });

        const int nv = chain.nv();
        std::vector<T> q(static_cast<std::size_t>(nv));
        std::vector<T> v(static_cast<std::size_t>(nv));
        std::vector<T> tau(static_cast<std::size_t>(nv));
        for (auto& value : q) {
            value = angle(rng);
        }
        for (auto& value : v) {
            value = angle(rng);
        }
        for (auto& value : tau) {
            value = angle(rng);
        }

        articulus::Workspace<T> workspace(chain);
        articulus::DerivativeWorkspace<T> derivatives(chain);
        std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * nv);
        std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * nv);
        std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * nv);
        articulus::aba_derivatives(chain, workspace, derivatives, q.data(), v.data(), tau.data(),
            ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        articulus::Workspace<T> plus_workspace(chain);
        articulus::Workspace<T> minus_workspace(chain);
        std::vector<T> a_plus(static_cast<std::size_t>(nv));
        std::vector<T> a_minus(static_cast<std::size_t>(nv));
        std::vector<T> a_v_plus(static_cast<std::size_t>(nv));
        std::vector<T> a_v_minus(static_cast<std::size_t>(nv));
        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            articulus::aba(
                chain, plus_workspace, q_plus.data(), v.data(), tau.data(), a_plus.data());
            articulus::aba(
                chain, minus_workspace, q_minus.data(), v.data(), tau.data(), a_minus.data());

            std::vector<T> v_plus = v;
            std::vector<T> v_minus = v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            articulus::aba(
                chain, plus_workspace, q.data(), v_plus.data(), tau.data(), a_v_plus.data());
            articulus::aba(
                chain, minus_workspace, q.data(), v_minus.data(), tau.data(), a_v_minus.data());

            for (int row = 0; row < nv; ++row) {
                const T fd_dq = (a_plus[static_cast<std::size_t>(row)]
                                    - a_minus[static_cast<std::size_t>(row)])
                    / (T(2) * epsilon);
                expect_near(ddq_dq[static_cast<std::size_t>(row) * nv + column], fd_dq, T(5e-2),
                    "aba_derivatives ddq_dq (float, wide chain)");
                const T fd_dv = (a_v_plus[static_cast<std::size_t>(row)]
                                    - a_v_minus[static_cast<std::size_t>(row)])
                    / (T(2) * epsilon);
                expect_near(ddq_dv[static_cast<std::size_t>(row) * nv + column], fd_dv, T(5e-2),
                    "aba_derivatives ddq_dv (float, wide chain)");
            }
        }

        // ddq_dtau = Minv: cross-check it inverts the mass matrix built from RNEA columns
        // (M e_j = RNEA(q,0,e_j) - RNEA(q,0,0)), the same oracle
        // test_analytical_derivatives() uses above.
        std::vector<T> mass_matrix(static_cast<std::size_t>(nv) * nv);
        std::vector<T> zero_v(static_cast<std::size_t>(nv), T(0));
        std::vector<T> basis(static_cast<std::size_t>(nv));
        std::vector<T> tau_column(static_cast<std::size_t>(nv));
        std::vector<T> tau_baseline(static_cast<std::size_t>(nv));
        articulus::rnea(
            chain, workspace, q.data(), zero_v.data(), basis.data(), tau_baseline.data());
        for (int column = 0; column < nv; ++column) {
            std::fill(basis.begin(), basis.end(), T(0));
            basis[static_cast<std::size_t>(column)] = T(1);
            articulus::rnea(
                chain, workspace, q.data(), zero_v.data(), basis.data(), tau_column.data());
            for (int row = 0; row < nv; ++row) {
                mass_matrix[static_cast<std::size_t>(row) * nv + column]
                    = tau_column[static_cast<std::size_t>(row)]
                    - tau_baseline[static_cast<std::size_t>(row)];
            }
        }
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                T sum { };
                for (int k = 0; k < nv; ++k) {
                    sum += ddq_dtau[static_cast<std::size_t>(row) * nv + k]
                        * mass_matrix[static_cast<std::size_t>(k) * nv + column];
                }
                expect_near(sum, row == column ? T(1) : T(0), T(2e-2),
                    "aba_derivatives ddq_dtau (float, wide chain) inverts M");
            }
        }
    }

    // A small model mixing revolute, prismatic, SO(3), and SE(3) joints plus
    // one mimic body, to stress rnea_jvp() beyond make_scalar_chain()'s pure
    // 1-DoF serial case: the multi-DoF joints exercise the general
    // right-trivialized perturbation identity, and the mimic body exercises
    // joint_motion()'s mimic-aware subspace contraction on dq/dv/da, not
    // just on v/a.
    articulus::Model<double> make_jvp_test_model()
    {
        using T = double;
        using articulus::JointModel;
        using articulus::Mat3;
        using articulus::SE3;
        using articulus::SpatialInertia;
        Random random(0x4a1f7e2dULL);
        const auto place
            = [&] { return SE3<T> { random.rotation(0.6), random.vector(-0.5, 0.5) }; };
        const auto link = [&](T mass) {
            return SpatialInertia<T>::from_com(mass, random.vector(-0.2, 0.2),
                Mat3<T> { 0.3, 0.01, 0.0, 0.01, 0.35, 0.02, 0.0, 0.02, 0.4 });
        };
        articulus::Model<T> model;
        model.add_root("root");
        const int j1
            = model.add_body("j1", 0, JointModel<T>::revolute(random.axis()), place(), link(1.0));
        const int j2
            = model.add_body("j2", j1, JointModel<T>::prismatic(random.axis()), place(), link(0.9));
        const int j3 = model.add_body("j3", j2, JointModel<T>::so3(), place(), link(0.8));
        const int j4 = model.add_body("j4", j3, JointModel<T>::se3(), place(), link(0.7));
        model.add_mimic_body(
            "m1", j4, JointModel<T>::revolute(random.axis()), place(), j1, 0.6, -0.1, link(0.3));
        model.add_body("j5", j4, JointModel<T>::revolute(random.axis()), place(), link(0.5));
        model.set_gravity({ 0.5, -1.0, -9.6 });
        return model;
    }

    // Same joint mix as make_jvp_test_model() (revolute, prismatic, SO(3),
    // SE(3)) but no mimic body: aba_jvp() does not support mimic joints yet
    // (mimic ABA is a structurally different cluster recursion), so its own
    // tests need a model it will actually accept.
    articulus::Model<double> make_jvp_test_model_no_mimic()
    {
        using T = double;
        using articulus::JointModel;
        using articulus::Mat3;
        using articulus::SE3;
        using articulus::SpatialInertia;
        Random random(0x6b8e3c45ULL);
        const auto place
            = [&] { return SE3<T> { random.rotation(0.6), random.vector(-0.5, 0.5) }; };
        const auto link = [&](T mass) {
            return SpatialInertia<T>::from_com(mass, random.vector(-0.2, 0.2),
                Mat3<T> { 0.3, 0.01, 0.0, 0.01, 0.35, 0.02, 0.0, 0.02, 0.4 });
        };
        articulus::Model<T> model;
        model.add_root("root");
        const int j1
            = model.add_body("j1", 0, JointModel<T>::revolute(random.axis()), place(), link(1.0));
        const int j2
            = model.add_body("j2", j1, JointModel<T>::prismatic(random.axis()), place(), link(0.9));
        const int j3 = model.add_body("j3", j2, JointModel<T>::so3(), place(), link(0.8));
        const int j4 = model.add_body("j4", j3, JointModel<T>::se3(), place(), link(0.7));
        model.add_body("j5", j4, JointModel<T>::revolute(random.axis()), place(), link(0.5));
        model.set_gravity({ 0.5, -1.0, -9.6 });
        return model;
    }

    // rnea_jvp() must agree with two independent oracles: a central finite
    // difference of rnea() along (dq, dv, da) (manifold-aware via
    // integrate(), so this also covers SO(3)/SE(3) joints correctly), and
    // the already finite-difference-checked full analytical Jacobian
    // (dtau_dq . dq + dtau_dv . dv + M(q) . da). Agreement with the first
    // catches a wrong recursion outright; agreement with the second (an
    // exact, not approximate, equality) additionally catches a merely
    // mismatched sign or frame convention that happens to pass the coarser
    // finite-difference tolerance.
    template <class T>
    void check_rnea_jvp_direction(const articulus::Model<T>& model,
        articulus::Workspace<T>& workspace, articulus::JvpWorkspace<T>& jvp,
        articulus::DerivativeWorkspace<T>& derivatives, const std::vector<T>& q,
        const std::vector<T>& v, const std::vector<T>& a, const std::vector<T>& dq,
        const std::vector<T>& dv, const std::vector<T>& da, const std::string& label)
    {
        const int nv = model.nv();
        const int nq = model.nq();
        std::vector<T> tau(static_cast<std::size_t>(nv));
        std::vector<T> dtau(static_cast<std::size_t>(nv));
        articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
            dv.data(), da.data(), tau.data(), dtau.data());

        std::vector<T> tau_reference(static_cast<std::size_t>(nv));
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau_reference.data());
        for (int row = 0; row < nv; ++row) {
            expect_near(tau[static_cast<std::size_t>(row)],
                tau_reference[static_cast<std::size_t>(row)], T(1e-12),
                label + " rnea_jvp primal tau");
        }

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        std::vector<T> q_plus(static_cast<std::size_t>(nq));
        std::vector<T> q_minus(static_cast<std::size_t>(nq));
        articulus::integrate(model, q.data(), dq.data(), epsilon, q_plus.data());
        articulus::integrate(model, q.data(), dq.data(), -epsilon, q_minus.data());
        std::vector<T> v_plus(static_cast<std::size_t>(nv));
        std::vector<T> v_minus(static_cast<std::size_t>(nv));
        std::vector<T> a_plus(static_cast<std::size_t>(nv));
        std::vector<T> a_minus(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            v_plus[idx] = v[idx] + epsilon * dv[idx];
            v_minus[idx] = v[idx] - epsilon * dv[idx];
            a_plus[idx] = a[idx] + epsilon * da[idx];
            a_minus[idx] = a[idx] - epsilon * da[idx];
        }
        std::vector<T> tau_plus(static_cast<std::size_t>(nv));
        std::vector<T> tau_minus(static_cast<std::size_t>(nv));
        articulus::rnea(
            model, workspace, q_plus.data(), v_plus.data(), a_plus.data(), tau_plus.data());
        articulus::rnea(
            model, workspace, q_minus.data(), v_minus.data(), a_minus.data(), tau_minus.data());
        for (int row = 0; row < nv; ++row) {
            const std::size_t r = static_cast<std::size_t>(row);
            const T fd = (tau_plus[r] - tau_minus[r]) / (T(2) * epsilon);
            expect_near(dtau[r], fd, T(2e-5), label + " rnea_jvp vs finite difference");
        }

        std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
            dtau_dq.data(), dtau_dv.data());
        std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::crba(model, workspace, q.data(), M.data());
        for (int row = 0; row < nv; ++row) {
            T expected { };
            for (int column = 0; column < nv; ++column) {
                const std::size_t index
                    = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                    + static_cast<std::size_t>(column);
                expected += dtau_dq[index] * dq[static_cast<std::size_t>(column)]
                    + dtau_dv[index] * dv[static_cast<std::size_t>(column)]
                    + M[index] * da[static_cast<std::size_t>(column)];
            }
            expect_near(dtau[static_cast<std::size_t>(row)], expected, T(1e-9),
                label + " rnea_jvp vs full Jacobian contraction");
        }
    }

    void test_rnea_jvp()
    {
        using T = double;
        Random random(0x7f5e9a31ULL);

        {
            articulus::Model<T> chain = make_scalar_chain();
            chain.set_gravity({ 0.7, -3.2, -9.1 });
            const int nv = chain.nv();
            std::vector<T> q(static_cast<std::size_t>(chain.nq()));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            for (auto& value : q) {
                value = random.uniform(-2.0, 2.0);
            }
            for (auto& value : v) {
                value = random.uniform(-1.0, 1.0);
            }
            for (auto& value : a) {
                value = random.uniform(-1.0, 1.0);
            }
            articulus::Workspace<T> workspace(chain);
            articulus::JvpWorkspace<T> jvp(chain);
            articulus::DerivativeWorkspace<T> derivatives(chain);
            for (int trial = 0; trial < 3; ++trial) {
                std::vector<T> dq(static_cast<std::size_t>(nv));
                std::vector<T> dv(static_cast<std::size_t>(nv));
                std::vector<T> da(static_cast<std::size_t>(nv));
                for (auto& value : dq) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : dv) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : da) {
                    value = random.uniform(-1.0, 1.0);
                }
                check_rnea_jvp_direction(chain, workspace, jvp, derivatives, q, v, a, dq, dv, da,
                    "rnea_jvp (scalar chain)");
            }
        }

        {
            articulus::Model<T> model = make_jvp_test_model();
            const int nv = model.nv();
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            for (auto& value : v) {
                value = random.uniform(-1.0, 1.0);
            }
            for (auto& value : a) {
                value = random.uniform(-1.0, 1.0);
            }
            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            for (int trial = 0; trial < 3; ++trial) {
                std::vector<T> dq(static_cast<std::size_t>(nv));
                std::vector<T> dv(static_cast<std::size_t>(nv));
                std::vector<T> da(static_cast<std::size_t>(nv));
                for (auto& value : dq) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : dv) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : da) {
                    value = random.uniform(-1.0, 1.0);
                }
                check_rnea_jvp_direction(model, workspace, jvp, derivatives, q, v, a, dq, dv, da,
                    "rnea_jvp (manifold joints + mimic)");
            }

            // dtau/d(external force) has no existing analytical-derivative
            // oracle (rnea_derivatives holds external forces fixed), so this
            // direction is checked against finite differences only.
            std::vector<articulus::SpatialForce<T>> external(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SpatialForce<T>> external_tangent(external.size());
            for (std::size_t i = 0; i < external.size(); ++i) {
                external[i].torque = random.vector(-1.0, 1.0);
                external[i].force = random.vector(-1.0, 1.0);
                external_tangent[i].torque = random.vector(-1.0, 1.0);
                external_tangent[i].force = random.vector(-1.0, 1.0);
            }
            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), zero.data(),
                zero.data(), zero.data(), external.data(), external_tangent.data(), tau.data(),
                dtau.data());

            const T epsilon = articulus::math::constants<T>::finite_difference_step;
            std::vector<articulus::SpatialForce<T>> external_plus(external.size());
            std::vector<articulus::SpatialForce<T>> external_minus(external.size());
            for (std::size_t i = 0; i < external.size(); ++i) {
                external_plus[i].torque = external[i].torque + external_tangent[i].torque * epsilon;
                external_plus[i].force = external[i].force + external_tangent[i].force * epsilon;
                external_minus[i].torque
                    = external[i].torque - external_tangent[i].torque * epsilon;
                external_minus[i].force = external[i].force - external_tangent[i].force * epsilon;
            }
            std::vector<T> tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(nv));
            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), external_plus.data(),
                tau_plus.data());
            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), external_minus.data(),
                tau_minus.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                const T fd = (tau_plus[r] - tau_minus[r]) / (T(2) * epsilon);
                expect_near(dtau[r], fd, T(2e-5), "rnea_jvp external force tangent");
            }
        }
    }

    // crba_mvp() computes M(q).x directly; cross-check against two
    // independent EXACT (not finite-difference) oracles, since M is linear
    // in x so there is no approximation to tolerate: crba()'s own assembled
    // matrix times x, and RNEA's affinity in its acceleration argument
    // (M(q)e = rnea(q, 0, e) - rnea(q, 0, 0)).
    void test_crba_mvp()
    {
        using T = double;
        Random random(0x3d2f9b17ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            for (auto& value : x) {
                value = random.uniform(-1.0, 1.0);
            }

            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> Mx(static_cast<std::size_t>(nv));
            articulus::crba_mvp(model, workspace, jvp, q.data(), x.data(), Mx.data());

            std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::crba(model, workspace, q.data(), M.data());
            for (int row = 0; row < nv; ++row) {
                T expected { };
                for (int column = 0; column < nv; ++column) {
                    expected += M[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                    + static_cast<std::size_t>(column)]
                        * x[static_cast<std::size_t>(column)];
                }
                expect_near(Mx[static_cast<std::size_t>(row)], expected, T(1e-9),
                    "crba_mvp vs crba() matrix-vector product");
            }

            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau_x(static_cast<std::size_t>(nv));
            std::vector<T> tau_zero(static_cast<std::size_t>(nv));
            articulus::rnea(model, workspace, q.data(), zero.data(), x.data(), tau_x.data());
            articulus::rnea(model, workspace, q.data(), zero.data(), zero.data(), tau_zero.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(Mx[r], tau_x[r] - tau_zero[r], T(1e-9),
                    "crba_mvp vs RNEA affinity in acceleration");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
    }

    // aba_jvp() must agree with three independent oracles, exactly as
    // recommended for this exact composition (RNEA-JVP + a matrix-free mass
    // solve reusing aba()'s own cached U/D-factor): the already
    // finite-difference-checked full analytical Jacobian
    // (ddq_dq.dq + ddq_dv.dv + Minv.dtau), a direct central finite
    // difference of aba() (manifold-aware via integrate()), and an exact
    // (not approximate) round trip through rnea_jvp: feeding the computed
    // (dq, dv, dqddot) back in must reproduce dtau exactly, since
    // RNEA(q, v, ABA(q, v, tau)) = tau identically. aba_derivatives() has no
    // external-force-tangent concept (external forces are held fixed), so
    // the Jacobian cross-check uses a zero external-force tangent while the
    // finite-difference and round-trip checks also exercise a nonzero one.
    void test_aba_jvp()
    {
        using T = double;
        Random random(0x9e2a71f3ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            const int bodies = model.num_bodies();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            for (auto* values : { &v, &tau, &dq, &dv, &dtau }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
                }
            }
            std::vector<articulus::SpatialForce<T>> external(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialForce<T>> external_tangent(
                static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                external[static_cast<std::size_t>(body)]
                    = { random.vector(-1.0, 1.0), random.vector(-1.0, 1.0) };
                external_tangent[static_cast<std::size_t>(body)]
                    = { random.vector(-1.0, 1.0), random.vector(-1.0, 1.0) };
            }

            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> qddot(static_cast<std::size_t>(nv));
            std::vector<T> dqddot(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), external.data(), external_tangent.data(), qddot.data(),
                dqddot.data());

            std::vector<T> qddot_reference(static_cast<std::size_t>(nv));
            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), external.data(),
                qddot_reference.data());
            for (int row = 0; row < nv; ++row) {
                expect_near(qddot[static_cast<std::size_t>(row)],
                    qddot_reference[static_cast<std::size_t>(row)], T(1e-12),
                    "aba_jvp primal qddot");
            }

            // Oracle 1: the full analytical Jacobian (zero external-force
            // tangent -- aba_derivatives() has no such input).
            articulus::DerivativeWorkspace<T> derivatives(model);
            std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> acc(static_cast<std::size_t>(nv));
            articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                tau.data(), external.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(),
                acc.data());
            std::vector<T> dqddot_zero_ext(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> no_external_tangent(
                static_cast<std::size_t>(bodies));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), external.data(), no_external_tangent.data(), qddot.data(),
                dqddot_zero_ext.data());
            for (int row = 0; row < nv; ++row) {
                T expected { };
                for (int column = 0; column < nv; ++column) {
                    const std::size_t index
                        = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(column);
                    expected += ddq_dq[index] * dq[static_cast<std::size_t>(column)]
                        + ddq_dv[index] * dv[static_cast<std::size_t>(column)]
                        + ddq_dtau[index] * dtau[static_cast<std::size_t>(column)];
                }
                expect_near(dqddot_zero_ext[static_cast<std::size_t>(row)], expected, T(1e-8),
                    "aba_jvp vs full analytical Jacobian contraction");
            }

            // Oracle 2: central finite difference, with the external-force
            // tangent included this time.
            const T epsilon = articulus::math::constants<T>::finite_difference_step;
            std::vector<T> q_plus(static_cast<std::size_t>(nq));
            std::vector<T> q_minus(static_cast<std::size_t>(nq));
            articulus::integrate(model, q.data(), dq.data(), epsilon, q_plus.data());
            articulus::integrate(model, q.data(), dq.data(), -epsilon, q_minus.data());
            std::vector<T> v_plus(static_cast<std::size_t>(nv));
            std::vector<T> v_minus(static_cast<std::size_t>(nv));
            std::vector<T> tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                v_plus[idx] = v[idx] + epsilon * dv[idx];
                v_minus[idx] = v[idx] - epsilon * dv[idx];
                tau_plus[idx] = tau[idx] + epsilon * dtau[idx];
                tau_minus[idx] = tau[idx] - epsilon * dtau[idx];
            }
            std::vector<articulus::SpatialForce<T>> external_plus(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialForce<T>> external_minus(
                static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                const std::size_t idx = static_cast<std::size_t>(body);
                external_plus[idx].torque
                    = external[idx].torque + external_tangent[idx].torque * epsilon;
                external_plus[idx].force
                    = external[idx].force + external_tangent[idx].force * epsilon;
                external_minus[idx].torque
                    = external[idx].torque - external_tangent[idx].torque * epsilon;
                external_minus[idx].force
                    = external[idx].force - external_tangent[idx].force * epsilon;
            }
            std::vector<T> qddot_plus(static_cast<std::size_t>(nv));
            std::vector<T> qddot_minus(static_cast<std::size_t>(nv));
            articulus::aba(model, workspace, q_plus.data(), v_plus.data(), tau_plus.data(),
                external_plus.data(), qddot_plus.data());
            articulus::aba(model, workspace, q_minus.data(), v_minus.data(), tau_minus.data(),
                external_minus.data(), qddot_minus.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                const T fd = (qddot_plus[r] - qddot_minus[r]) / (T(2) * epsilon);
                expect_near(dqddot[r], fd, T(2e-5), "aba_jvp vs finite difference");
            }

            // Oracle 3: the exact RNEA round trip, with the external-force
            // tangent included.
            std::vector<T> tau_reconstructed(static_cast<std::size_t>(nv));
            std::vector<T> dtau_reconstructed(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), qddot.data(), dq.data(),
                dv.data(), dqddot.data(), external.data(), external_tangent.data(),
                tau_reconstructed.data(), dtau_reconstructed.data());
            for (int row = 0; row < nv; ++row) {
                expect_near(dtau_reconstructed[static_cast<std::size_t>(row)],
                    dtau[static_cast<std::size_t>(row)], T(1e-9), "aba_jvp RNEA round trip");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model_no_mimic());
        check(make_jvp_test_model());
    }

    // crba_jvp() computes M(q)^-1 . x directly; cross-check
    // against two independent EXACT (not finite-difference) oracles, since
    // M^-1 is linear in x so there is no approximation to tolerate:
    // crba_derivatives()'s own dense matrix times x, and aba_jvp with
    // dq = dv = 0 (which the implicit-function-theorem identity reduces to
    // exactly the same matrix-free solve). Covers both plain and mimic
    // models, the latter through the constraint-embedding cluster path.
    void test_crba_jvp()
    {
        using T = double;
        Random random(0x51c8af2eULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            for (auto& value : x) {
                value = random.uniform(-1.0, 1.0);
            }

            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> Mx(static_cast<std::size_t>(nv));
            articulus::crba_jvp(model, workspace, jvp, q.data(), x.data(), Mx.data());

            std::vector<T> Minv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::crba_derivatives(model, workspace, q.data(), Minv.data());
            for (int row = 0; row < nv; ++row) {
                T expected { };
                for (int column = 0; column < nv; ++column) {
                    expected += Minv[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                    + static_cast<std::size_t>(column)]
                        * x[static_cast<std::size_t>(column)];
                }
                expect_near(Mx[static_cast<std::size_t>(row)], expected, T(1e-9),
                    "crba_jvp vs crba_derivatives() matrix-vector product");
            }

            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> v(static_cast<std::size_t>(nv));
            for (auto& value : v) {
                value = random.uniform(-1.0, 1.0);
            }
            std::vector<T> tau(static_cast<std::size_t>(nv));
            for (auto& value : tau) {
                value = random.uniform(-1.0, 1.0);
            }
            std::vector<T> qddot(static_cast<std::size_t>(nv));
            std::vector<T> dqddot(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), zero.data(),
                zero.data(), x.data(), qddot.data(), dqddot.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(Mx[r], dqddot[r], T(1e-9), "crba_jvp vs aba_jvp(dq=dv=0)");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
    }

    // rnea_vjp() must agree with two independent oracles: the dense
    // rnea_derivatives()+crba() Jacobians contracted with tau_bar (an exact,
    // not approximate, equality -- q_bar = dtau_dq^T . tau_bar, v_bar =
    // dtau_dv^T . tau_bar, a_bar = M . tau_bar), and the adjoint
    // dot-product identity against the independent forward-mode rnea_jvp():
    // tau_bar . dtau = q_bar . dq + v_bar . dv + a_bar . da for every
    // tangent direction, which holds to floating-point precision (stronger
    // than a finite-difference check).
    void test_rnea_vjp()
    {
        using T = double;
        Random random(0x2d6f91c8ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> tau_bar(static_cast<std::size_t>(nv));
            for (auto* values : { &v, &a, &tau_bar }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
                }
            }

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> v_bar(static_cast<std::size_t>(nv));
            std::vector<T> a_bar(static_cast<std::size_t>(nv));
            articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar.data(),
                tau.data(), q_bar.data(), v_bar.data(), a_bar.data());

            std::vector<T> tau_reference(static_cast<std::size_t>(nv));
            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau_reference.data());
            for (int row = 0; row < nv; ++row) {
                expect_near(tau[static_cast<std::size_t>(row)],
                    tau_reference[static_cast<std::size_t>(row)], T(1e-12), "rnea_vjp primal tau");
            }

            articulus::DerivativeWorkspace<T> derivatives(model);
            std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
                dtau_dq.data(), dtau_dv.data());
            std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::crba(model, workspace, q.data(), M.data());
            for (int col = 0; col < nv; ++col) {
                T expected_q { }, expected_v { }, expected_a { };
                for (int row = 0; row < nv; ++row) {
                    const std::size_t index
                        = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(col);
                    expected_q += dtau_dq[index] * tau_bar[static_cast<std::size_t>(row)];
                    expected_v += dtau_dv[index] * tau_bar[static_cast<std::size_t>(row)];
                    expected_a += M[index] * tau_bar[static_cast<std::size_t>(row)];
                }
                const std::size_t c = static_cast<std::size_t>(col);
                expect_near(q_bar[c], expected_q, T(1e-8), "rnea_vjp q_bar vs dense Jacobian^T");
                expect_near(v_bar[c], expected_v, T(1e-8), "rnea_vjp v_bar vs dense Jacobian^T");
                expect_near(a_bar[c], expected_a, T(1e-8), "rnea_vjp a_bar vs mass matrix");
            }

            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            for (auto* values : { &dq, &dv, &da }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
                }
            }
            std::vector<T> tau2(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                dv.data(), da.data(), tau2.data(), dtau.data());
            T lhs { }, rhs { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                lhs += tau_bar[idx] * dtau[idx];
                rhs += q_bar[idx] * dq[idx] + v_bar[idx] * dv[idx] + a_bar[idx] * da[idx];
            }
            expect_near(lhs, rhs, T(1e-8), "rnea_vjp/rnea_jvp adjoint dot-product identity");
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
    }

    // aba_vjp() must agree with two independent oracles, mirroring
    // test_aba_jvp(): the dense aba_derivatives() Jacobians contracted with
    // a_bar, and the adjoint dot-product identity against the independent
    // forward-mode aba_jvp(): a_bar . dqddot = tau_bar . dtau + q_bar . dq +
    // v_bar . dv for every tangent direction. Both the mimic and non-mimic
    // cluster paths are checked (unlike aba_jvp's own test, aba_vjp needs no
    // separate "no_mimic" case solely for a model aba_jvp would reject --
    // mimic support here reuses aba_jvp's existing cluster recursion).
    void test_aba_vjp()
    {
        using T = double;
        Random random(0x3a7c4e19ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> a_bar(static_cast<std::size_t>(nv));
            for (auto* values : { &v, &tau, &a_bar }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
                }
            }

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> qddot(static_cast<std::size_t>(nv));
            std::vector<T> tau_bar(static_cast<std::size_t>(nv));
            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> v_bar(static_cast<std::size_t>(nv));
            articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
                qddot.data(), tau_bar.data(), q_bar.data(), v_bar.data());

            std::vector<T> qddot_reference(static_cast<std::size_t>(nv));
            articulus::aba(
                model, workspace, q.data(), v.data(), tau.data(), qddot_reference.data());
            for (int row = 0; row < nv; ++row) {
                expect_near(qddot[static_cast<std::size_t>(row)],
                    qddot_reference[static_cast<std::size_t>(row)], T(1e-12),
                    "aba_vjp primal qddot");
            }

            articulus::DerivativeWorkspace<T> derivatives(model);
            std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                tau.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());
            for (int col = 0; col < nv; ++col) {
                T expected_q { }, expected_v { }, expected_tau { };
                for (int row = 0; row < nv; ++row) {
                    const std::size_t index
                        = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(col);
                    expected_q += ddq_dq[index] * a_bar[static_cast<std::size_t>(row)];
                    expected_v += ddq_dv[index] * a_bar[static_cast<std::size_t>(row)];
                    expected_tau += ddq_dtau[index] * a_bar[static_cast<std::size_t>(row)];
                }
                const std::size_t c = static_cast<std::size_t>(col);
                expect_near(q_bar[c], expected_q, T(1e-7), "aba_vjp q_bar vs dense Jacobian^T");
                expect_near(v_bar[c], expected_v, T(1e-7), "aba_vjp v_bar vs dense Jacobian^T");
                expect_near(tau_bar[c], expected_tau, T(1e-7), "aba_vjp tau_bar vs dense Minv^T");
            }

            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            for (auto* values : { &dq, &dv, &dtau }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
                }
            }
            std::vector<T> qddot2(static_cast<std::size_t>(nv));
            std::vector<T> dqddot(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), qddot2.data(), dqddot.data());
            T lhs { }, rhs { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                lhs += a_bar[idx] * dqddot[idx];
                rhs += tau_bar[idx] * dtau[idx] + q_bar[idx] * dq[idx] + v_bar[idx] * dv[idx];
            }
            expect_near(lhs, rhs, T(1e-7), "aba_vjp/aba_jvp adjoint dot-product identity");
        };

        check(make_scalar_chain());
        check(make_jvp_test_model_no_mimic());
        check(make_jvp_test_model());
    }

    // crba_mvp_vjp/crba_vjp must agree with the adjoint dot-product identity against a
    // central finite difference of crba_mvp()/crba_jvp() themselves (the only oracle
    // available: no other function in this library differentiates M(q) with respect to
    // q, so there is no independent dense reference to contract against), plus their
    // own primal output matching crba_mvp()/crba_jvp() exactly.
    void test_crba_vjp()
    {
        using T = double;
        Random random(0x6c1f0a9dULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            std::vector<T> y_bar(static_cast<std::size_t>(nv));
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dx(static_cast<std::size_t>(nv));
            for (auto* values : { &x, &y_bar, &dq, &dx }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
                }
            }

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            articulus::JvpWorkspace<T> jvpws(model);
            const T epsilon = articulus::math::constants<T>::finite_difference_step;
            std::vector<T> q_plus(static_cast<std::size_t>(nq));
            std::vector<T> q_minus(static_cast<std::size_t>(nq));
            articulus::integrate(model, q.data(), dq.data(), epsilon, q_plus.data());
            articulus::integrate(model, q.data(), dq.data(), -epsilon, q_minus.data());
            std::vector<T> x_plus(static_cast<std::size_t>(nv));
            std::vector<T> x_minus(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                x_plus[idx] = x[idx] + epsilon * dx[idx];
                x_minus[idx] = x[idx] - epsilon * dx[idx];
            }

            // crba_mvp_vjp vs finite difference of crba_mvp.
            std::vector<T> y(static_cast<std::size_t>(nv));
            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> x_bar(static_cast<std::size_t>(nv));
            articulus::crba_mvp_vjp(model, workspace, vjp, q.data(), x.data(), y_bar.data(),
                y.data(), q_bar.data(), x_bar.data());

            std::vector<T> y_direct(static_cast<std::size_t>(nv));
            articulus::crba_mvp(model, workspace, jvpws, q.data(), x.data(), y_direct.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(y[static_cast<std::size_t>(i)], y_direct[static_cast<std::size_t>(i)],
                    T(1e-9), "crba_mvp_vjp primal y vs crba_mvp");
            }

            std::vector<T> y_plus(static_cast<std::size_t>(nv));
            std::vector<T> y_minus(static_cast<std::size_t>(nv));
            articulus::crba_mvp(
                model, workspace, jvpws, q_plus.data(), x_plus.data(), y_plus.data());
            articulus::crba_mvp(
                model, workspace, jvpws, q_minus.data(), x_minus.data(), y_minus.data());
            T lhs { }, rhs { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const T dy = (y_plus[idx] - y_minus[idx]) / (T(2) * epsilon);
                lhs += y_bar[idx] * dy;
                rhs += q_bar[idx] * dq[idx] + x_bar[idx] * dx[idx];
            }
            expect_near(lhs, rhs, T(2e-4), "crba_mvp_vjp adjoint dot-product identity");

            // crba_vjp vs finite difference of crba_jvp.
            std::vector<T> z(static_cast<std::size_t>(nv));
            std::vector<T> qz_bar(static_cast<std::size_t>(nv));
            std::vector<T> xz_bar(static_cast<std::size_t>(nv));
            articulus::crba_vjp(model, workspace, vjp, q.data(), x.data(), y_bar.data(), z.data(),
                qz_bar.data(), xz_bar.data());

            std::vector<T> z_direct(static_cast<std::size_t>(nv));
            articulus::crba_jvp(model, workspace, jvpws, q.data(), x.data(), z_direct.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(z[static_cast<std::size_t>(i)], z_direct[static_cast<std::size_t>(i)],
                    T(1e-9), "crba_vjp primal z vs crba_jvp");
            }

            std::vector<T> z_plus(static_cast<std::size_t>(nv));
            std::vector<T> z_minus(static_cast<std::size_t>(nv));
            articulus::crba_jvp(
                model, workspace, jvpws, q_plus.data(), x_plus.data(), z_plus.data());
            articulus::crba_jvp(
                model, workspace, jvpws, q_minus.data(), x_minus.data(), z_minus.data());
            T lhs2 { }, rhs2 { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const T dz = (z_plus[idx] - z_minus[idx]) / (T(2) * epsilon);
                lhs2 += y_bar[idx] * dz;
                rhs2 += qz_bar[idx] * dq[idx] + xz_bar[idx] * dx[idx];
            }
            expect_near(lhs2, rhs2, T(2e-4), "crba_vjp adjoint dot-product identity");
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
    }

    void run()
    {
        test_model_algorithms_and_edges();
        test_analytical_derivatives();
        test_aba_derivatives_float_wide_chain();
        test_inverse_failure_policy();
        test_rnea_jvp();
        test_crba_mvp();
        test_aba_jvp();
        test_crba_jvp();
        test_rnea_vjp();
        test_aba_vjp();
        test_crba_vjp();
    }

} // namespace articulus_test::property_algorithm
