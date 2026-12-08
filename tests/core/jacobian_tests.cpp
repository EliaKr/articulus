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
#include "../support/models.hpp"
#include "../support/random_scalar_models.hpp"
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

        T joint_jacobian[36] { };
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

            // Multi-body and multi-frame time derivatives match single-target calls across all
            // reference frames, both from (q, v) and from cached velocities, and handle empty
            // lists.
            std::vector<int> body_list;
            for (int b = 0; b < model.num_bodies(); ++b) {
                body_list.push_back(b);
            }
            std::vector<int> frame_list;
            for (int f = 0; f < frames; ++f) {
                frame_list.push_back(f);
            }
            const std::size_t stride = dB.size();
            for (const ReferenceFrame reference : references) {
                std::vector<T> multi_b(body_list.size() * stride),
                    multi_b_cached(body_list.size() * stride);
                articulus::body_jacobian_time_derivative(model, workspace, q.data(), v.data(),
                    body_list.data(), static_cast<int>(body_list.size()), multi_b.data(),
                    reference);
                articulus::forward_velocities(model, other, q.data(), v.data());
                articulus::body_jacobian_time_derivative(model, other, body_list.data(),
                    static_cast<int>(body_list.size()), multi_b_cached.data(), reference);
                for (std::size_t k = 0; k < body_list.size(); ++k) {
                    articulus::body_jacobian_time_derivative(
                        model, workspace, q.data(), v.data(), body_list[k], dB.data(), reference);
                    for (std::size_t i = 0; i < stride; ++i) {
                        expect_near(multi_b[k * stride + i], dB[i], 1e-13,
                            name + " multi-body dJ matches single");
                        expect_near(multi_b_cached[k * stride + i], dB[i], 1e-13,
                            name + " cached multi-body dJ matches single");
                    }
                }
                articulus::body_jacobian_time_derivative(model, workspace, q.data(), v.data(),
                    static_cast<const int*>(nullptr), 0, static_cast<T*>(nullptr), reference);
                articulus::body_jacobian_time_derivative(model, other,
                    static_cast<const int*>(nullptr), 0, static_cast<T*>(nullptr), reference);

                std::vector<T> multi_f(frame_list.size() * stride),
                    multi_f_cached(frame_list.size() * stride);
                articulus::frame_jacobian_time_derivative(model, workspace, q.data(), v.data(),
                    frame_list.data(), static_cast<int>(frame_list.size()), multi_f.data(),
                    reference);
                articulus::forward_velocities(model, other, q.data(), v.data());
                articulus::frame_jacobian_time_derivative(model, other, frame_list.data(),
                    static_cast<int>(frame_list.size()), multi_f_cached.data(), reference);
                for (std::size_t k = 0; k < frame_list.size(); ++k) {
                    articulus::frame_jacobian_time_derivative(
                        model, workspace, q.data(), v.data(), frame_list[k], dB.data(), reference);
                    for (std::size_t i = 0; i < stride; ++i) {
                        expect_near(multi_f[k * stride + i], dB[i], 1e-13,
                            name + " multi-frame dJ matches single");
                        expect_near(multi_f_cached[k * stride + i], dB[i], 1e-13,
                            name + " cached multi-frame dJ matches single");
                    }
                }
                articulus::frame_jacobian_time_derivative(model, workspace, q.data(), v.data(),
                    static_cast<const int*>(nullptr), 0, static_cast<T*>(nullptr), reference);
                articulus::frame_jacobian_time_derivative(model, other,
                    static_cast<const int*>(nullptr), 0, static_cast<T*>(nullptr), reference);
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

        void check_velocity_derivatives(
            const articulus::Model<double>& model, unsigned seed, const std::string& name)
        {
            using T = double;
            using articulus::ReferenceFrame;
            using articulus::SpatialMotion;
            using articulus::Workspace;
            const int nq = model.nq();
            const int nv = model.nv();
            std::vector<T> q(static_cast<std::size_t>(nq));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::mt19937_64 rng(0x91e10da5c79a7b1dULL ^ (static_cast<std::uint64_t>(seed) << 11));
            articulus::random_configuration(model, rng, q.data());
            std::uniform_real_distribution<T> vel_dist(-1.2, 1.2);
            for (T& value : v) {
                value = vel_dist(rng);
            }

            Workspace<T> workspace(model), cached(model), with_jac(model), fd_ws(model);
            articulus::forward_velocities(model, cached, q.data(), v.data());
            articulus::forward_velocities(model, with_jac, q.data(), v.data());
            articulus::compute_jacobians(model, with_jac);

            const T h = 1e-6;
            const T fd_tol = 2e-6;
            const std::size_t size = 6 * static_cast<std::size_t>(nv);
            std::vector<T> dv_dq(size), dv_dv(size), cached_dq(size), cached_dv(size), jac_dq(size),
                jac_dv(size), only_dq(size), only_dv(size), expected_J(size);
            std::vector<T> dq_step(static_cast<std::size_t>(nv), T(0));
            std::vector<T> q_plus(static_cast<std::size_t>(nq)),
                q_minus(static_cast<std::size_t>(nq));
            std::vector<SpatialMotion<T>> body_vel_plus(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<SpatialMotion<T>> body_vel_minus(body_vel_plus.size());
            std::vector<SpatialMotion<T>> frame_vel_plus(
                static_cast<std::size_t>(model.num_frames()));
            std::vector<SpatialMotion<T>> frame_vel_minus(frame_vel_plus.size());

            const std::array<ReferenceFrame, 3> references = { ReferenceFrame::Local,
                ReferenceFrame::LocalWorldAligned, ReferenceFrame::World };
            const int bodies = model.num_bodies();
            const int frames = model.num_frames();

            for (const ReferenceFrame reference : references) {
                for (int target = 1; target < bodies + frames; ++target) {
                    const bool is_frame = target >= bodies;
                    const int index = is_frame ? target - bodies : target;
                    const std::string label = name + (is_frame ? " frame " : " body ")
                        + std::to_string(index) + " " + reference_name(reference);

                    if (is_frame) {
                        articulus::frame_velocity_derivatives(model, workspace, q.data(), v.data(),
                            index, dv_dq.data(), dv_dv.data(), reference);
                        articulus::frame_velocity_derivatives(
                            model, cached, index, cached_dq.data(), cached_dv.data(), reference);
                        articulus::frame_velocity_derivatives(
                            model, with_jac, index, jac_dq.data(), jac_dv.data(), reference);
                        articulus::frame_velocity_derivatives(model, cached, index, only_dq.data(),
                            static_cast<T*>(nullptr), reference);
                        articulus::frame_velocity_derivatives(model, cached, index,
                            static_cast<T*>(nullptr), only_dv.data(), reference);
                        articulus::frame_jacobian(
                            model, workspace, q.data(), index, expected_J.data(), reference);
                    } else {
                        articulus::body_velocity_derivatives(model, workspace, q.data(), v.data(),
                            index, dv_dq.data(), dv_dv.data(), reference);
                        articulus::body_velocity_derivatives(
                            model, cached, index, cached_dq.data(), cached_dv.data(), reference);
                        articulus::body_velocity_derivatives(
                            model, with_jac, index, jac_dq.data(), jac_dv.data(), reference);
                        articulus::body_velocity_derivatives(model, cached, index, only_dq.data(),
                            static_cast<T*>(nullptr), reference);
                        articulus::body_velocity_derivatives(model, cached, index,
                            static_cast<T*>(nullptr), only_dv.data(), reference);
                        articulus::body_jacobian(
                            model, workspace, q.data(), index, expected_J.data(), reference);
                    }

                    for (std::size_t i = 0; i < size; ++i) {
                        expect_near(dv_dv[i], expected_J[i], 1e-12, label + " dV/dv == J");
                        expect_near(cached_dq[i], dv_dq[i], 1e-13, label + " cached dV/dq");
                        expect_near(cached_dv[i], dv_dv[i], 1e-13, label + " cached dV/dv");
                        expect_near(jac_dq[i], dv_dq[i], 1e-13, label + " jac-cached dV/dq");
                        expect_near(jac_dv[i], dv_dv[i], 1e-13, label + " jac-cached dV/dv");
                        expect_near(only_dq[i], dv_dq[i], 1e-13, label + " only dV/dq");
                        expect_near(only_dv[i], dv_dv[i], 1e-13, label + " only dV/dv");
                    }
                }

                // Central finite differences along every tangent column.
                for (int col = 0; col < nv; ++col) {
                    std::fill(dq_step.begin(), dq_step.end(), T(0));
                    dq_step[static_cast<std::size_t>(col)] = h;
                    articulus::integrate(model, q.data(), dq_step.data(), T(1), q_plus.data());
                    dq_step[static_cast<std::size_t>(col)] = -h;
                    articulus::integrate(model, q.data(), dq_step.data(), T(1), q_minus.data());

                    articulus::forward_frame_velocities(model, fd_ws, q_plus.data(), v.data(),
                        body_vel_plus.data(), frames > 0 ? frame_vel_plus.data() : nullptr,
                        reference);
                    articulus::forward_frame_velocities(model, fd_ws, q_minus.data(), v.data(),
                        body_vel_minus.data(), frames > 0 ? frame_vel_minus.data() : nullptr,
                        reference);

                    for (int target = 1; target < bodies + frames; ++target) {
                        const bool is_frame = target >= bodies;
                        const int index = is_frame ? target - bodies : target;
                        if (is_frame) {
                            articulus::frame_velocity_derivatives(model, cached, index,
                                dv_dq.data(), static_cast<T*>(nullptr), reference);
                        } else {
                            articulus::body_velocity_derivatives(model, cached, index, dv_dq.data(),
                                static_cast<T*>(nullptr), reference);
                        }
                        const SpatialMotion<T>& vp = is_frame
                            ? frame_vel_plus[static_cast<std::size_t>(index)]
                            : body_vel_plus[static_cast<std::size_t>(index)];
                        const SpatialMotion<T>& vm = is_frame
                            ? frame_vel_minus[static_cast<std::size_t>(index)]
                            : body_vel_minus[static_cast<std::size_t>(index)];
                        const T fd[6] = { (vp.angular.x - vm.angular.x) / (2 * h),
                            (vp.angular.y - vm.angular.y) / (2 * h),
                            (vp.angular.z - vm.angular.z) / (2 * h),
                            (vp.linear.x - vm.linear.x) / (2 * h),
                            (vp.linear.y - vm.linear.y) / (2 * h),
                            (vp.linear.z - vm.linear.z) / (2 * h) };
                        const std::string label = name + (is_frame ? " frame " : " body ")
                            + std::to_string(index) + " " + reference_name(reference) + " col "
                            + std::to_string(col);
                        for (int r = 0; r < 6; ++r) {
                            expect_near(dv_dq[static_cast<std::size_t>(6 * col + r)], fd[r], fd_tol,
                                label + " dV/dq vs FD");
                        }
                    }
                }
            }
        }

        void test_velocity_derivatives()
        {
            for (const bool floating : { false, true }) {
                for (unsigned seed = 1; seed <= 4; ++seed) {
                    const auto tree = random_tree::make_random_tree(
                        50 * seed + (floating ? 3 : 0), floating, 8);
                    for (const bool constrained : { false, true }) {
                        check_velocity_derivatives(random_tree::build_random(tree, constrained),
                            seed,
                            std::string("random ") + (floating ? "floating " : "fixed ")
                                + (constrained ? "mimic " : "free ") + std::to_string(seed));
                    }
                }
            }
        }

    } // namespace

    // J v equals the body and frame velocities, for the Local Jacobians of the floating body and
    // of the `tool` frame.
    void test_velocity_jacobian_consistency()
    {
        using T = double;
        const articulus::Model<T> model = models::hinge_ball_free_chain_with_frames<T>();
        const auto state = models::hinge_ball_free_state<T>();
        const T* q = state.q.data();
        const T* v = state.v.data();
        const int free = 3;
        const int tool = model.frame_index("tool");
        articulus::Workspace<T> workspace(model);
        std::vector<articulus::SpatialMotion<T>> body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> frame_velocities(model.num_frames());
        articulus::forward_frame_velocities(model, workspace, q, v, body_velocities.data(),
            frame_velocities.data(), articulus::ReferenceFrame::Local);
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
    }

    // Local and LocalWorldAligned body and frame Jacobians of a random scalar chain against finite
    // differences of FK.
    void test_scalar_chain_jacobians_finite_difference()
    {
        using T = double;
        articulus::Model<T> chain = make_scalar_chain();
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
        articulus::forward_kinematics(chain, workspace, q.data());
        articulus::update_frames(chain, workspace);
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
    }

    TestCases cases()
    {
        return {
            { "frames_and_jacobians", [] { test_frames_and_jacobians(); } },
            { "time_derivatives", [] { test_time_derivatives(); } },
            { "velocity_derivatives", [] { test_velocity_derivatives(); } },
            { "velocity_jacobian_consistency", [] { test_velocity_jacobian_consistency(); } },
            { "scalar_chain_jacobians_finite_difference",
                [] { test_scalar_chain_jacobians_finite_difference(); } },
        };
    }

} // namespace articulus_test::scalar_jacobian
