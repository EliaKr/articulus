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
#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_aba
{

    void test_velocities_accelerations_and_aba()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(2.0, { 0.1, -0.05, 0.2 },
            articulus::Mat3<T> { 0.8, 0.02, 0.01, 0.02, 0.9, 0.03, 0.01, 0.03, 1.1 });
        const int hinge
            = model.add_body("hinge", 0, articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.1 } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> { articulus::SO3<T>::exp({ 0.1, -0.2, 0.05 }), { 0.4, 0.1, 0.0 } },
            inertia);
        const int free = model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> { articulus::SO3<T>::exp({ -0.15, 0.1, 0.2 }), { 0.2, -0.1, 0.3 } },
            inertia);
        const int tool = model.add_frame("tool", free,
            articulus::SE3<T> { articulus::SO3<T>::exp({ 0.0, 0.2, -0.1 }), { 0.25, 0.0, 0.1 } });
        model.add_frame("base_sensor", 0,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.0, 0.0, 0.5 } });
        model.set_gravity({ 0.7, -1.1, -9.2 });

        const articulus::Quaternion<T> ball_rotation
            = articulus::Quaternion<T>::exp({ 0.2, -0.1, 0.3 });
        const articulus::Quaternion<T> free_rotation
            = articulus::Quaternion<T>::exp({ -0.1, 0.15, 0.05 });
        const T q[] = { 0.4, ball_rotation.w, ball_rotation.x, ball_rotation.y, ball_rotation.z,
            free_rotation.w, free_rotation.x, free_rotation.y, free_rotation.z, 0.3, -0.2, 0.1 };
        const T v[] = { 0.6, -0.4, 0.2, 0.3, -0.1, 0.5, -0.2, 0.4, 0.7, -0.3 };
        const T a[] = { -0.2, 0.3, -0.1, 0.4, -0.5, 0.2, 0.1, -0.3, 0.6, -0.4 };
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

        std::vector<T> local_body_jacobian(6 * model.nv());
        std::vector<T> local_frame_jacobian(6 * model.nv());
        articulus::body_jacobian(model, workspace, q, free, local_body_jacobian.data());
        articulus::frame_jacobian(model, workspace, q, tool, local_frame_jacobian.data());
        articulus::SpatialMotion<T> expected_body_velocity;
        articulus::SpatialMotion<T> expected_frame_velocity;
        for (int column = 0; column < model.nv(); ++column) {
            expected_body_velocity.angular.x += local_body_jacobian[6 * column] * v[column];
            expected_body_velocity.angular.y += local_body_jacobian[6 * column + 1] * v[column];
            expected_body_velocity.angular.z += local_body_jacobian[6 * column + 2] * v[column];
            expected_body_velocity.linear.x += local_body_jacobian[6 * column + 3] * v[column];
            expected_body_velocity.linear.y += local_body_jacobian[6 * column + 4] * v[column];
            expected_body_velocity.linear.z += local_body_jacobian[6 * column + 5] * v[column];
            expected_frame_velocity.angular.x += local_frame_jacobian[6 * column] * v[column];
            expected_frame_velocity.angular.y += local_frame_jacobian[6 * column + 1] * v[column];
            expected_frame_velocity.angular.z += local_frame_jacobian[6 * column + 2] * v[column];
            expected_frame_velocity.linear.x += local_frame_jacobian[6 * column + 3] * v[column];
            expected_frame_velocity.linear.y += local_frame_jacobian[6 * column + 4] * v[column];
            expected_frame_velocity.linear.z += local_frame_jacobian[6 * column + 5] * v[column];
        }
        expect_near((expected_body_velocity.angular - body_velocities[free].angular).norm(), 0.0,
            1e-11, "body velocity/Jacobian consistency");
        expect_near((expected_frame_velocity.linear - frame_velocities[tool].linear).norm(), 0.0,
            1e-11, "frame velocity/Jacobian consistency");

        std::vector<T> tau(model.nv());
        std::vector<T> recovered_acceleration(model.nv());
        articulus::rnea(model, workspace, q, v, a, tau.data());
        articulus::aba(model, workspace, q, v, tau.data(), recovered_acceleration.data());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(recovered_acceleration[coordinate], a[coordinate], 2e-10,
                "ABA does not invert RNEA");
        }

        std::vector<articulus::SpatialForce<T>> external_forces(model.num_bodies());
        external_forces[ball] = { { 0.2, -0.1, 0.3 }, { -0.4, 0.5, 0.1 } };
        external_forces[free] = { { -0.3, 0.25, 0.15 }, { 0.1, -0.2, 0.6 } };
        articulus::rnea(model, workspace, q, v, a, external_forces.data(), tau.data());
        articulus::aba(model, workspace, q, v, tau.data(), external_forces.data(),
            recovered_acceleration.data());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(recovered_acceleration[coordinate], a[coordinate], 2e-10,
                "ABA external-force inversion");
        }

        articulus::Model<T> empty;
        articulus::Workspace<T> empty_workspace(empty);
        articulus::aba(empty, empty_workspace, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<T*>(nullptr));
    }

    void test_aba_positive_definite_edge_cases()
    {
        using T = double;

        const auto run_aba = [](const articulus::Model<T>& model) {
            articulus::Workspace<T> workspace(model);
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            std::vector<T> v(static_cast<std::size_t>(model.nv()));
            std::vector<T> tau(static_cast<std::size_t>(model.nv()));
            std::vector<T> a(static_cast<std::size_t>(model.nv()));
            articulus::zero(model, q.data());
            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
            return a;
        };

        // A small but still positive-definite joint-space block should remain
        // usable. This exercises the factorization near its scale-aware
        // rejection threshold without relying on a well-conditioned inertia.
        {
            articulus::Model<T> model;
            model.add_root();
            const T small_mass = articulus::math::constants<T>::epsilon * T(1024);
            model.add_body("small_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    small_mass, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            const std::vector<T> acceleration = run_aba(model);
            expect(acceleration.size() == 3, "small positive-definite ABA dimension");
            for (const T value : acceleration) {
                expect(std::isfinite(value), "small positive-definite ABA returned non-finite");
            }
        }

        // A positive-definite rotational block with one very small principal
        // inertia should also be accepted when it remains above the common
        // numerical threshold.
        {
            articulus::Model<T> model;
            model.add_root();
            const T small_inertia = articulus::math::constants<T>::epsilon * T(1024);
            model.add_body("ill_conditioned_rotation", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(
                        small_inertia, T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(2))));
            const std::vector<T> acceleration = run_aba(model);
            for (const T value : acceleration) {
                expect(std::isfinite(value), "ill-conditioned ABA returned non-finite");
            }
        }

        // The previous generic inverse could accept an indefinite block. ABA
        // must reject it because the articulated-body elimination assumes an
        // SPD joint-space inertia.
        {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("negative_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    T(-1), { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            expect_throws([&] { run_aba(model); }, "indefinite translation inertia accepted");
        }

        // Check the specialized one-DoF path as well; positivity, not merely
        // invertibility, is required there too.
        {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("negative_rotation", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))));
            expect_throws([&] { run_aba(model); }, "negative one-DoF inertia accepted");
        }

        // The tolerance is relative to the size of the body's subtree, so an
        // isolated body with a tiny mass is not singular: it is perfectly
        // conditioned in every unit system.
        {
            articulus::Model<T> model;
            model.add_root();
            const T tiny_mass = articulus::math::constants<T>::epsilon * T(64);
            model.add_body("tiny_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    tiny_mass, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            const std::vector<T> acceleration = run_aba(model);
            for (const T value : acceleration) {
                expect(std::isfinite(value), "isolated tiny-mass ABA returned non-finite");
            }
        }

        // A block whose smallest pivot is below the scale-aware threshold of
        // its own largest entry is numerically singular, even though every
        // entry is positive: the result would be a huge, meaningless
        // acceleration.
        {
            articulus::Model<T> model;
            model.add_root();
            const T tiny_inertia = articulus::math::constants<T>::epsilon * T(64);
            model.add_body("near_singular_rotation", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(
                        tiny_inertia, T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(2))));
            expect_throws([&] { run_aba(model); }, "near-singular joint inertia accepted");
        }
    }

    // A caller that catches the failure must not be able to read stale
    // accelerations: the whole output is NaN when ABA throws.
    template <class T> void test_aba_failure_poisons_output()
    {
        const auto expect_poisoned = [](const articulus::Model<T>& model, const char* label) {
            articulus::Workspace<T> workspace(model);
            std::vector<T> q(static_cast<std::size_t>(model.nq()), T(0));
            std::vector<T> v(static_cast<std::size_t>(model.nv()), T(0));
            std::vector<T> tau(static_cast<std::size_t>(model.nv()), T(0.5));
            std::vector<T> a(static_cast<std::size_t>(model.nv()), T(555));
            expect_throws_as<std::domain_error>(
                [&] { articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data()); },
                std::string(label) + " did not throw");
            for (const T value : a) {
                expect(std::isnan(value), std::string(label) + " left a non-NaN acceleration");
            }
        };

        {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("negative", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(T(1), { T(0), T(0), T(0) },
                    articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))));
            expect_poisoned(model, "negative one-DoF inertia");
        }
        {
            // The failure is found in the leaf, after the pass has already
            // handled healthier joints; those must not keep plausible values.
            articulus::Model<T> model;
            model.add_root();
            const auto good = articulus::SpatialInertia<T>::from_com(T(1), { T(0.1), T(0), T(0) },
                articulus::Mat3<T>(T(0.02), T(0), T(0), T(0), T(0.03), T(0), T(0), T(0), T(0.04)));
            int parent = model.add_body("first", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(), good);
            parent = model.add_body("massless", parent,
                articulus::JointModel<T>::revolute({ 0, 1, 0 }), articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T> { });
            model.add_body("third", parent, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
                articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
            expect_poisoned(model, "massless middle joint");
        }
    }

    // A light link is valid in every scalar type. The previous absolute floor
    // of 128 epsilon rejected joint-space inertias below about 1.5e-5 in
    // float, which includes ordinary small-link inertias.
    template <class T> void test_aba_light_links()
    {
        for (const double inertia_zz : { 1e-3, 1e-5, 1e-6, 1e-7 }) {
            articulus::Model<T> model;
            model.add_root();
            const T izz = static_cast<T>(inertia_zz);
            model.add_body("light", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(T(0.05), { T(0), T(0), T(0) },
                    articulus::Mat3<T>(izz, T(0), T(0), T(0), izz, T(0), T(0), T(0), izz)));
            articulus::Workspace<T> workspace(model);
            const T q[1] = { T(0) };
            const T v[1] = { T(0) };
            const T tau[1] = { T(1e-3) };
            T a[1] = { T(0) };
            articulus::aba(model, workspace, q, v, tau, a);
            const T expected = tau[0] / izz;
            expect_near(a[0], expected, std::abs(expected) * T(1e-4),
                "light-link ABA acceleration mismatch");
        }
    }

    // Two revolute joints with coincident axes (same line, here z) separated
    // by a massless body have no inertia about the first axis that is
    // independent of the second joint, so
    // the first joint-space inertia is exactly zero in exact arithmetic and
    // round-off-sized in floating point. It must be rejected in every scalar
    // type, for inertias of any magnitude.
    template <class T> void test_aba_singular_collinear_joints()
    {
        for (const double scale : { 1e-3, 1.0, 1e3 }) {
            for (int variant = 0; variant < 8; ++variant) {
                articulus::Model<T> model;
                model.add_root();
                model.add_body("massless", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                    articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
                const T s = static_cast<T>(scale) * (T(1) + T(0.07) * static_cast<T>(variant));
                model.add_body("tip", 1, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                    articulus::SE3<T> { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(
                                            T(0.3) + T(0.01) * static_cast<T>(variant))),
                        { T(0), T(0), T(0.3) } },
                    articulus::SpatialInertia<T>::from_com(s, { T(0.1), T(0), T(0) },
                        articulus::Mat3<T>(s * T(0.01), T(0), T(0), T(0), s * T(0.02), T(0), T(0),
                            T(0), s * T(0.03))));
                articulus::Workspace<T> workspace(model);
                const T q[2] = { T(0.3), T(0.4) };
                const T v[2] = { T(0.5), T(-0.2) };
                const T tau[2] = { T(0), T(0) };
                T a[2] = { T(0), T(0) };
                expect_throws([&] { articulus::aba(model, workspace, q, v, tau, a); },
                    "singular collinear-joint model accepted");
            }
        }
    }

    // A heavy trunk must not raise the floor for a light child branch: the
    // tolerance follows the joint's own subtree.
    template <class T> void test_aba_tolerance_is_local_to_subtree()
    {
        articulus::Model<T> model;
        model.add_root();
        const int trunk = model.add_body("trunk", 0,
            articulus::JointModel<T>::revolute({ 0, 0, 1 }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(T(500), { T(0), T(0), T(0) },
                articulus::Mat3<T>(T(50), T(0), T(0), T(0), T(50), T(0), T(0), T(0), T(50))));
        const T izz = T(1e-6);
        model.add_body("finger", trunk, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.5), T(0), T(0) } },
            articulus::SpatialInertia<T>::from_com(T(1e-3), { T(0), T(0), T(0) },
                articulus::Mat3<T>(izz, T(0), T(0), T(0), izz, T(0), T(0), T(0), izz)));
        articulus::Workspace<T> workspace(model);
        const T q[2] = { T(0), T(0) };
        const T v[2] = { T(0), T(0) };
        const T tau[2] = { T(0), T(1e-6) };
        T a[2] = { T(0), T(0) };
        articulus::aba(model, workspace, q, v, tau, a);
        expect(std::isfinite(a[0]) && std::isfinite(a[1]), "light child of heavy trunk rejected");
        expect(model.joint_inertia_tolerance()[2] < model.joint_inertia_tolerance()[1],
            "finger tolerance should be far below the trunk tolerance");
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

    TestCases cases()
    {
        return {
            { "velocities_accelerations_and_aba", [] { test_velocities_accelerations_and_aba(); } },
            { "aba_positive_definite_edge_cases", [] { test_aba_positive_definite_edge_cases(); } },
            { "aba_failure_poisons_output<float>",
                [] { test_aba_failure_poisons_output<float>(); } },
            { "aba_failure_poisons_output<double>",
                [] { test_aba_failure_poisons_output<double>(); } },
            { "aba_light_links<float>", [] { test_aba_light_links<float>(); } },
            { "aba_light_links<double>", [] { test_aba_light_links<double>(); } },
            { "aba_singular_collinear_joints<float>",
                [] { test_aba_singular_collinear_joints<float>(); } },
            { "aba_singular_collinear_joints<double>",
                [] { test_aba_singular_collinear_joints<double>(); } },
            { "aba_tolerance_is_local_to_subtree<float>",
                [] { test_aba_tolerance_is_local_to_subtree<float>(); } },
            { "aba_tolerance_is_local_to_subtree<double>",
                [] { test_aba_tolerance_is_local_to_subtree<double>(); } },
            { "inverse_failure_policy", [] { test_inverse_failure_policy(); } },
        };
    }

} // namespace articulus_test::scalar_aba
