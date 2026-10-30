#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/test_runner.hpp"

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
        articulus::frame_jacobian(model, workspace, q, tool, world_frame_jacobian,
            articulus::ReferenceFrame::LocalWorldAligned);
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
        expect(cached_workspace.has_jacobians(), "joint Jacobian cache is not marked valid");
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
        expect(!cached_workspace.has_jacobians(),
            "joint Jacobian cache was not invalidated with body poses");
    }

    namespace
    {

        constexpr articulus::ReferenceFrame references[] = { articulus::ReferenceFrame::Local,
            articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World };

        const char* reference_name(articulus::ReferenceFrame reference)
        {
            return reference == articulus::ReferenceFrame::Local
                ? "local"
                : (reference == articulus::ReferenceFrame::LocalWorldAligned ? "world-aligned"
                                                                             : "world");
        }

        // Time derivative of every body and frame Jacobian, in every reference convention:
        // against central differences of the Jacobian along q(t) = integrate(q, t v), against
        // the cached-state overload, and (Local) against the spatial acceleration.
        void check_time_derivatives(
            const articulus::Model<double>& model, unsigned seed, const std::string& name)
        {
            using T = double;
            using articulus::ReferenceFrame;
            using articulus::SpatialMotion;
            using articulus::Workspace;
            const int nv = model.nv();
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<T> u(-1.0, 1.0);
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, rng, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(i)] = u(rng);
                a[static_cast<std::size_t>(i)] = u(rng);
            }
            constexpr T h = 1e-6;
            constexpr T tolerance = 2e-6;
            std::vector<T> q_plus(q.size()), q_minus(q.size());
            articulus::integrate(model, q.data(), v.data(), h, q_plus.data());
            articulus::integrate(model, q.data(), v.data(), -h, q_minus.data());
            Workspace<T> workspace(model), other(model);

            std::vector<T> B(6 * static_cast<std::size_t>(nv)), dB(B.size()), B_plus(B.size()),
                B_minus(B.size());
            const int frames = model.num_frames();
            // The cache of joint-column rates (and the joint Jacobian cache it builds).
            Workspace<T> rates(model);
            articulus::compute_jacobians_time_derivative(model, rates, q.data(), v.data());
            expect(rates.has_jacobians() && rates.has_jacobian_rates(), name + " rate cache state");
            for (int target = 1; target < model.num_bodies() + frames; ++target) {
                const bool is_frame = target >= model.num_bodies();
                const int index = is_frame ? target - model.num_bodies() : target;
                for (const ReferenceFrame reference : references) {
                    const std::string label = name + (is_frame ? " frame " : " body ")
                        + std::to_string(index) + " " + reference_name(reference);
                    auto jacobian = [&](const T* configuration, std::vector<T>& output) {
                        if (is_frame) {
                            articulus::frame_jacobian(
                                model, workspace, configuration, index, output.data(), reference);
                        } else {
                            articulus::body_jacobian(
                                model, workspace, configuration, index, output.data(), reference);
                        }
                    };
                    if (is_frame) {
                        articulus::frame_jacobian_time_derivative(
                            model, workspace, q.data(), v.data(), index, dB.data(), reference);
                    } else {
                        articulus::body_jacobian_time_derivative(
                            model, workspace, q.data(), v.data(), index, dB.data(), reference);
                    }
                    jacobian(q_plus.data(), B_plus);
                    jacobian(q_minus.data(), B_minus);
                    for (std::size_t i = 0; i < dB.size(); ++i) {
                        expect_near(dB[i], (B_plus[i] - B_minus[i]) / (2 * h), tolerance,
                            label + " dJ vs FD");
                    }

                    // Cached poses and velocities give the same result.
                    articulus::forward_velocities(model, other, q.data(), v.data());
                    std::vector<T> dB_cached(dB.size());
                    if (is_frame) {
                        articulus::frame_jacobian_time_derivative(
                            model, other, index, dB_cached.data(), reference);
                    } else {
                        articulus::body_jacobian_time_derivative(
                            model, other, index, dB_cached.data(), reference);
                    }
                    for (std::size_t i = 0; i < dB.size(); ++i) {
                        expect_near(dB[i], dB_cached[i], 1e-13, label + " cached dJ");
                    }

                    // The joint-rate cache gives the same result.
                    std::vector<T> dB_rates(dB.size());
                    if (is_frame) {
                        articulus::frame_jacobian_time_derivative(
                            model, rates, index, dB_rates.data(), reference);
                    } else {
                        articulus::body_jacobian_time_derivative(
                            model, rates, index, dB_rates.data(), reference);
                    }
                    for (std::size_t i = 0; i < dB.size(); ++i) {
                        expect_near(dB[i], dB_rates[i], 1e-13, label + " rate-cached dJ");
                    }

                    // Local convention: J a + dJ v is the body/frame spatial acceleration.
                    if (reference == ReferenceFrame::Local) {
                        jacobian(q.data(), B);
                        SpatialMotion<T> acceleration { };
                        articulus::forward_accelerations(
                            model, other, q.data(), v.data(), a.data());
                        articulus::update_frames(model, other);
                        articulus::update_frame_velocities(model, other);
                        articulus::update_frame_accelerations(model, other);
                        acceleration = is_frame ? other.frame_a[index] : other.a[index];
                        T sum[6] { };
                        for (int k = 0; k < nv; ++k) {
                            for (int r = 0; r < 6; ++r) {
                                sum[r] += B[static_cast<std::size_t>(6 * k + r)]
                                        * a[static_cast<std::size_t>(k)]
                                    + dB[static_cast<std::size_t>(6 * k + r)]
                                        * v[static_cast<std::size_t>(k)];
                            }
                        }
                        const T expected[6] = { acceleration.angular.x, acceleration.angular.y,
                            acceleration.angular.z, acceleration.linear.x, acceleration.linear.y,
                            acceleration.linear.z };
                        for (int r = 0; r < 6; ++r) {
                            expect_near(sum[r], expected[r], 1e-10,
                                label + " J a + dJ v = spatial acceleration");
                        }
                    }
                }
            }

            // New velocities invalidate the caches: the next cached query must use them, not the
            // stale rates, and rebuilding the cache gives the same result again.
            std::vector<T> v2(v);
            for (T& value : v2) {
                value *= T(-0.5);
            }
            articulus::forward_velocities(model, rates, q.data(), v2.data());
            expect(!rates.has_jacobian_rates(), name + " rate cache survives new velocities");
            const int last = model.num_bodies() - 1;
            std::vector<T> fresh(dB.size()), stale_free(dB.size());
            articulus::body_jacobian_time_derivative(
                model, workspace, q.data(), v2.data(), last, fresh.data());
            articulus::body_jacobian_time_derivative(model, rates, last, stale_free.data());
            for (std::size_t i = 0; i < fresh.size(); ++i) {
                expect_near(fresh[i], stale_free[i], 1e-13, name + " stale rate cache");
            }
            articulus::compute_jacobians_time_derivative(model, rates);
            expect(rates.has_jacobian_rates(), name + " rate cache rebuilt");
            articulus::body_jacobian_time_derivative(model, rates, last, stale_free.data());
            for (std::size_t i = 0; i < fresh.size(); ++i) {
                expect_near(fresh[i], stale_free[i], 1e-13, name + " rebuilt rate cache");
            }
        }

        void test_time_derivatives()
        {
            for (const bool floating : { false, true }) {
                for (unsigned seed = 1; seed <= 8; ++seed) {
                    const auto tree = random_tree::make_random_tree(
                        50 * seed + (floating ? 3 : 0), floating, 8);
                    for (const bool constrained : { false, true }) {
                        check_time_derivatives(random_tree::build_random(tree, constrained), seed,
                            std::string("random ") + (floating ? "floating " : "fixed ")
                                + (constrained ? "mimic " : "free ") + std::to_string(seed));
                    }
                }
            }
        }

    } // namespace

    TestCases cases()
    {
        return {
            { "frames_and_jacobians", [] { test_frames_and_jacobians(); } },
            { "time_derivatives", [] { test_time_derivatives(); } },
        };
    }

} // namespace articulus_test::scalar_jacobian
