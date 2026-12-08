#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/simd_batch_state.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_jacobian
{

    template <class T> articulus::Model<T> make_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute(
                articulus::Vec3<T> { T(0.2), T(-0.3), T(0.7) }.normalized()),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
                { T(0.3), T(-0.1), T(0.2) } });
        const int slider = model.add_body("slider", hinge,
            articulus::JointModel<T>::prismatic(
                articulus::Vec3<T> { T(0.4), T(0.8), T(-0.1) }.normalized()),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.25))),
                { T(-0.2), T(0.15), T(0.1) } });
        const int ball = model.add_body("ball", slider, articulus::JointModel<T>::so3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.15))),
                { T(0.1), T(0.25), T(-0.05) } });
        model.add_frame("tool", ball,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.35))),
                { T(0.2), T(-0.15), T(0.12) } });
        model.add_frame("slider_marker", slider,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.1))),
                { T(-0.08), T(0.04), T(0.06) } });
        return model;
    }

    template <class T> articulus::Model<T> make_free_floating_model()
    {
        articulus::Model<T> model;
        const int base = model.add_free_floating_base("base",
            articulus::SpatialInertia<T>::from_com(
                T(3), { T(0.1), T(-0.05), T(0.08) }, articulus::Mat3<T>::identity()));
        const int hinge = model.add_body("hinge", base,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.1))),
                { T(0.35), T(0.05), T(0.2) } });
        model.add_frame("tool", hinge,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(-0.2))),
                { T(0.12), T(-0.07), T(0.09) } });
        return model;
    }

    template <class T> void make_configuration(const articulus::Model<T>& model, int robot, T* q)
    {
        articulus::zero(model, q);
        const T scale = T(robot + 1);
        q[model.q_index()[1]] = T(0.1) * scale;
        q[model.q_index()[2]] = T(-0.04) * scale;
        const auto ball = articulus::Quaternion<T>::exp(
            articulus::Vec3<T> { T(0.04) * scale, T(-0.03), T(0.02) * scale });
        const int ball_q = model.q_index()[3];
        q[ball_q + 0] = ball.w;
        q[ball_q + 1] = ball.x;
        q[ball_q + 2] = ball.y;
        q[ball_q + 3] = ball.z;
    }

    template <class T>
    void make_free_configuration(const articulus::Model<T>& model, int robot, T* q)
    {
        articulus::zero(model, q);
        const T scale = T(robot + 1);
        const auto rotation = articulus::Quaternion<T>::exp(
            articulus::Vec3<T> { T(0.03) * scale, T(-0.02), T(0.01) * scale });
        q[0] = rotation.w;
        q[1] = rotation.x;
        q[2] = rotation.y;
        q[3] = rotation.z;
        q[4] = T(0.15) * scale;
        q[5] = T(-0.08) * scale;
        q[6] = T(0.04) * scale;
        q[model.q_index()[1]] = T(-0.07) * scale;
    }

    template <class T>
    void expect_batch_jacobian_near(const std::vector<T>& actual, const std::vector<T>& expected,
        int batch_size, T tolerance, const char* message)
    {
        const int columns = static_cast<int>(expected.size() / (6 * batch_size));
        for (int column = 0; column < columns; ++column) {
            for (int row = 0; row < 6; ++row) {
                for (int robot = 0; robot < batch_size; ++robot) {
                    const std::size_t index
                        = static_cast<std::size_t>(robot) * 6 * columns + 6 * column + row;
                    expect_near(actual[index], expected[index], tolerance, message);
                }
            }
        }
    }

    template <class T, int Width>
    void test_jacobian_parity(
        const articulus::Model<T>& model, int target_body, int target_frame, bool free_floating)
    {
        const int batch_size = Width + 3;
        const int nq = model.nq();
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(3e-12);
        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> expected_body_local(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> expected_body_world(expected_body_local.size());
        std::vector<T> expected_frame_local(expected_body_local.size());
        std::vector<T> expected_frame_world(expected_body_local.size());

        articulus::Workspace<T> scalar_workspace(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            if (free_floating) {
                make_free_configuration(model, robot, q_lane.data());
            } else {
                make_configuration(model, robot, q_lane.data());
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(robot) * nq + coordinate] = q_lane[coordinate];
            }

            std::vector<T> body_local(static_cast<std::size_t>(6) * nv);
            std::vector<T> body_world(body_local.size());
            std::vector<T> frame_local(body_local.size());
            std::vector<T> frame_world(body_local.size());
            articulus::body_jacobian(model, scalar_workspace, q_lane.data(), target_body,
                body_local.data(), articulus::ReferenceFrame::Local);
            articulus::body_jacobian(model, scalar_workspace, q_lane.data(), target_body,
                body_world.data(), articulus::ReferenceFrame::LocalWorldAligned);
            articulus::frame_jacobian(model, scalar_workspace, q_lane.data(), target_frame,
                frame_local.data(), articulus::ReferenceFrame::Local);
            articulus::frame_jacobian(model, scalar_workspace, q_lane.data(), target_frame,
                frame_world.data(), articulus::ReferenceFrame::LocalWorldAligned);
            for (int column = 0; column < 6 * nv; ++column) {
                expected_body_local[static_cast<std::size_t>(robot) * 6 * nv + column]
                    = body_local[column];
                expected_body_world[static_cast<std::size_t>(robot) * 6 * nv + column]
                    = body_world[column];
                expected_frame_local[static_cast<std::size_t>(robot) * 6 * nv + column]
                    = frame_local[column];
                expected_frame_world[static_cast<std::size_t>(robot) * 6 * nv + column]
                    = frame_world[column];
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual(expected_body_local.size());
        articulus::simd::body_jacobian(model, workspace, q.data(), target_body, actual.data(),
            articulus::ReferenceFrame::Local);
        expect_batch_jacobian_near(actual, expected_body_local, batch_size, tolerance,
            "SIMD local body Jacobian mismatch");

        articulus::simd::body_jacobian(model, workspace, q.data(), target_body, actual.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        expect_batch_jacobian_near(actual, expected_body_world, batch_size, tolerance,
            "SIMD world body Jacobian mismatch");

        articulus::simd::frame_jacobian(model, workspace, q.data(), target_frame, actual.data(),
            articulus::ReferenceFrame::Local);
        expect_batch_jacobian_near(actual, expected_frame_local, batch_size, tolerance,
            "SIMD local frame Jacobian mismatch");

        articulus::simd::frame_jacobian(model, workspace, q.data(), target_frame, actual.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        expect_batch_jacobian_near(actual, expected_frame_world, batch_size, tolerance,
            "SIMD world frame Jacobian mismatch");

        articulus::simd::Workspace<T, Width> cached_workspace(model, batch_size, 2);
        articulus::simd::forward_kinematics(model, cached_workspace, q.data());
        articulus::simd::compute_jacobians(model, cached_workspace);
        expect(cached_workspace.has_jacobians(), "SIMD Jacobian cache is not valid");
        articulus::simd::body_jacobian(
            model, cached_workspace, target_body, actual.data(), articulus::ReferenceFrame::Local);
        expect_batch_jacobian_near(actual, expected_body_local, batch_size, tolerance,
            "SIMD cached body Jacobian mismatch");
        articulus::simd::frame_jacobian(
            model, cached_workspace, target_frame, actual.data(), articulus::ReferenceFrame::Local);
        expect_batch_jacobian_near(actual, expected_frame_local, batch_size, tolerance,
            "SIMD cached frame Jacobian mismatch");
        cached_workspace.mark_body_poses();
        expect(!cached_workspace.has_jacobians(),
            "SIMD Jacobian cache was not invalidated with body poses");
    }

    template <class T, int Width> void test_batch_view(const articulus::Model<T>& model)
    {
        const int batch_size = Width + 1;
        articulus::BatchState<T> state(model, batch_size);
        for (int robot = 0; robot < batch_size; ++robot) {
            std::vector<T> q_lane(static_cast<std::size_t>(model.nq()));
            make_configuration(model, robot, q_lane.data());
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                state.q_of(robot)[coordinate] = q_lane[coordinate];
            }
        }
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        articulus::simd::BatchView<T, Width> view(model, workspace, state);
        std::vector<T> actual(static_cast<std::size_t>(6) * model.nv() * batch_size);
        articulus::simd::body_jacobian(
            model, view, 3, actual.data(), articulus::ReferenceFrame::LocalWorldAligned);
        expect_finite(actual, "SIMD BatchView Jacobian is not finite");

        articulus::simd::Batch<T, Width> batch(model, batch_size, 2);
        batch.upload_state(state);
        articulus::simd::frame_jacobian(model, batch, 0, articulus::ReferenceFrame::Local);
        batch.download_jacobian(actual);
        expect_finite(actual, "SIMD owning Batch Jacobian is not finite");
    }

    // Time derivative of every body and frame Jacobian, in every reference convention, against
    // the scalar routine robot by robot: random trees (fixed and floating base, with and without
    // mimic joints), a batch that is not a multiple of the pack width, and both the `(q, v)`
    // overloads and the cached-state ones.
    template <class T, int Width>
    void test_time_derivative_parity(
        const articulus::Model<T>& model, unsigned seed, const std::string& name)
    {
        using articulus::ReferenceFrame;
        const int batch_size = Width + 3;
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
        const SimdBatchState<T> state(model, batch_size, seed);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size);
        articulus::Workspace<T> scalar(model);
        std::vector<T> packed(static_cast<std::size_t>(6) * nv * batch_size), cached(packed.size());
        std::vector<T> expected(static_cast<std::size_t>(6) * nv);
        articulus::simd::forward_velocities(
            model, workspace, state.packed_q.data(), state.packed_v.data());
        // The joint-rate cache, built from (q, v) in a second workspace.
        articulus::simd::Workspace<T, Width> rates(model, batch_size);
        articulus::simd::compute_jacobians_time_derivative(
            model, rates, state.packed_q.data(), state.packed_v.data());
        expect(rates.has_jacobians() && rates.has_jacobian_rates(), name + " SIMD rate cache");
        std::vector<T> rate_cached(packed.size());
        std::vector<T> packed_dq(packed.size()), packed_dv(packed.size()), cached_dq(packed.size()),
            cached_dv(packed.size()), only_dq(packed.size());
        std::vector<T> expected_dq(expected.size()), expected_dv(expected.size());

        const int bodies = model.num_bodies();
        for (int target = 1; target < bodies + model.num_frames(); ++target) {
            const bool is_frame = target >= bodies;
            const int index = is_frame ? target - bodies : target;
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                if (is_frame) {
                    articulus::simd::frame_jacobian_time_derivative(model, workspace,
                        state.packed_q.data(), state.packed_v.data(), index, packed.data(),
                        reference);
                    articulus::simd::frame_jacobian_time_derivative(
                        model, workspace, index, cached.data(), reference);
                    articulus::simd::frame_jacobian_time_derivative(
                        model, rates, index, rate_cached.data(), reference);
                    articulus::simd::frame_velocity_derivatives(model, workspace,
                        state.packed_q.data(), state.packed_v.data(), index, packed_dq.data(),
                        packed_dv.data(), reference);
                    articulus::simd::frame_velocity_derivatives(
                        model, rates, index, cached_dq.data(), cached_dv.data(), reference);
                    articulus::simd::frame_velocity_derivatives(model, workspace, index,
                        only_dq.data(), static_cast<T*>(nullptr), reference);
                } else {
                    articulus::simd::body_jacobian_time_derivative(model, workspace,
                        state.packed_q.data(), state.packed_v.data(), index, packed.data(),
                        reference);
                    articulus::simd::body_jacobian_time_derivative(
                        model, workspace, index, cached.data(), reference);
                    articulus::simd::body_jacobian_time_derivative(
                        model, rates, index, rate_cached.data(), reference);
                    articulus::simd::body_velocity_derivatives(model, workspace,
                        state.packed_q.data(), state.packed_v.data(), index, packed_dq.data(),
                        packed_dv.data(), reference);
                    articulus::simd::body_velocity_derivatives(
                        model, rates, index, cached_dq.data(), cached_dv.data(), reference);
                    articulus::simd::body_velocity_derivatives(model, workspace, index,
                        only_dq.data(), static_cast<T*>(nullptr), reference);
                }
                for (int robot = 0; robot < batch_size; ++robot) {
                    const auto r = static_cast<std::size_t>(robot);
                    if (is_frame) {
                        articulus::frame_jacobian_time_derivative(model, scalar, state.q[r].data(),
                            state.v[r].data(), index, expected.data(), reference);
                        articulus::frame_velocity_derivatives(model, scalar, state.q[r].data(),
                            state.v[r].data(), index, expected_dq.data(), expected_dv.data(),
                            reference);
                    } else {
                        articulus::body_jacobian_time_derivative(model, scalar, state.q[r].data(),
                            state.v[r].data(), index, expected.data(), reference);
                        articulus::body_velocity_derivatives(model, scalar, state.q[r].data(),
                            state.v[r].data(), index, expected_dq.data(), expected_dv.data(),
                            reference);
                    }
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        const std::size_t at = robot * expected.size() + i;
                        const std::string label = name + (is_frame ? " frame " : " body ")
                            + std::to_string(index) + " robot " + std::to_string(robot);
                        expect_near(packed[at], expected[i], tolerance, label + " dJ");
                        expect_near(cached[at], expected[i], tolerance, label + " cached dJ");
                        expect_near(
                            rate_cached[at], expected[i], tolerance, label + " rate-cached dJ");
                        expect_near(packed_dq[at], expected_dq[i], tolerance, label + " dV/dq");
                        expect_near(packed_dv[at], expected_dv[i], tolerance, label + " dV/dv");
                        expect_near(
                            cached_dq[at], expected_dq[i], tolerance, label + " cached dV/dq");
                        expect_near(
                            cached_dv[at], expected_dv[i], tolerance, label + " cached dV/dv");
                        expect_near(only_dq[at], expected_dq[i], tolerance, label + " only dV/dq");
                    }
                }
            }
        }

        // New velocities invalidate the caches: the next cached query must use them.
        std::vector<T> v2(state.packed_v);
        for (T& value : v2) {
            value *= T(-0.5);
        }
        articulus::simd::forward_velocities(model, rates, state.packed_q.data(), v2.data());
        expect(!rates.has_jacobian_rates(), name + " SIMD rate cache survives new velocities");
        const int last = bodies - 1;
        articulus::simd::body_jacobian_time_derivative(model, rates, last, cached.data());
        for (int robot = 0; robot < batch_size; ++robot) {
            const auto r = static_cast<std::size_t>(robot);
            std::vector<T> v_robot(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                v_robot[static_cast<std::size_t>(i)] = v2[static_cast<std::size_t>(robot) * nv + i];
            }
            articulus::body_jacobian_time_derivative(
                model, scalar, state.q[r].data(), v_robot.data(), last, expected.data());
            for (std::size_t i = 0; i < expected.size(); ++i) {
                expect_near(cached[robot * expected.size() + i], expected[i], tolerance,
                    name + " stale SIMD rate cache");
            }
        }

        // Multi-body and multi-frame time derivatives match scalar across all reference frames.
        std::vector<int> body_list;
        for (int b = 0; b < bodies; ++b) {
            body_list.push_back(b);
        }
        std::vector<int> frame_list;
        for (int f = 0; f < model.num_frames(); ++f) {
            frame_list.push_back(f);
        }
        const std::size_t stride = expected.size();
        for (const ReferenceFrame reference :
            { ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
            std::vector<T> multi_b(body_list.size() * stride * batch_size),
                multi_b_cached(multi_b.size());
            articulus::simd::body_jacobian_time_derivative(model, workspace, state.packed_q.data(),
                state.packed_v.data(), body_list.data(), static_cast<int>(body_list.size()),
                multi_b.data(), reference);
            articulus::simd::forward_velocities(
                model, rates, state.packed_q.data(), state.packed_v.data());
            articulus::simd::body_jacobian_time_derivative(model, rates, body_list.data(),
                static_cast<int>(body_list.size()), multi_b_cached.data(), reference);
            articulus::simd::body_jacobian_time_derivative(model, workspace, state.packed_q.data(),
                state.packed_v.data(), static_cast<const int*>(nullptr), 0,
                static_cast<T*>(nullptr), reference);
            for (int robot = 0; robot < batch_size; ++robot) {
                const auto r = static_cast<std::size_t>(robot);
                std::vector<T> expected_multi(body_list.size() * stride);
                articulus::body_jacobian_time_derivative(model, scalar, state.q[r].data(),
                    state.v[r].data(), body_list.data(), static_cast<int>(body_list.size()),
                    expected_multi.data(), reference);
                for (std::size_t i = 0; i < expected_multi.size(); ++i) {
                    const std::size_t at = r * expected_multi.size() + i;
                    expect_near(
                        multi_b[at], expected_multi[i], tolerance, name + " SIMD multi-body dJ");
                    expect_near(multi_b_cached[at], expected_multi[i], tolerance,
                        name + " SIMD cached multi-body dJ");
                }
            }

            if (!frame_list.empty()) {
                std::vector<T> multi_f(frame_list.size() * stride * batch_size),
                    multi_f_cached(multi_f.size());
                articulus::simd::frame_jacobian_time_derivative(model, workspace,
                    state.packed_q.data(), state.packed_v.data(), frame_list.data(),
                    static_cast<int>(frame_list.size()), multi_f.data(), reference);
                articulus::simd::forward_velocities(
                    model, rates, state.packed_q.data(), state.packed_v.data());
                articulus::simd::frame_jacobian_time_derivative(model, rates, frame_list.data(),
                    static_cast<int>(frame_list.size()), multi_f_cached.data(), reference);
                articulus::simd::frame_jacobian_time_derivative(model, workspace,
                    state.packed_q.data(), state.packed_v.data(), static_cast<const int*>(nullptr),
                    0, static_cast<T*>(nullptr), reference);
                for (int robot = 0; robot < batch_size; ++robot) {
                    const auto r = static_cast<std::size_t>(robot);
                    std::vector<T> expected_multi(frame_list.size() * stride);
                    articulus::frame_jacobian_time_derivative(model, scalar, state.q[r].data(),
                        state.v[r].data(), frame_list.data(), static_cast<int>(frame_list.size()),
                        expected_multi.data(), reference);
                    for (std::size_t i = 0; i < expected_multi.size(); ++i) {
                        const std::size_t at = r * expected_multi.size() + i;
                        expect_near(multi_f[at], expected_multi[i], tolerance,
                            name + " SIMD multi-frame dJ");
                        expect_near(multi_f_cached[at], expected_multi[i], tolerance,
                            name + " SIMD cached multi-frame dJ");
                    }
                }
            }
        }
    }

    template <int Width> void test_time_derivatives()
    {
        for (const bool floating : { false, true }) {
            for (unsigned seed = 1; seed <= 3; ++seed) {
                const auto tree
                    = random_tree::make_random_tree(50 * seed + (floating ? 3 : 0), floating, 8);
                for (const bool constrained : { false, true }) {
                    const articulus::Model<double> model
                        = random_tree::build_random(tree, constrained);
                    const std::string name = std::string("Width ") + std::to_string(Width)
                        + (floating ? " floating " : " fixed ") + (constrained ? "mimic " : "free ")
                        + std::to_string(seed);
                    test_time_derivative_parity<double, Width>(model, seed, name + " double");
                    test_time_derivative_parity<float, Width>(
                        model.cast<float>(), seed, name + " float");
                }
            }
        }
    }

    // Mimic model: The World Jacobian of the last body.
    template <class T, int Width> void test_mimic_jacobian(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int batch_size = Width + 1;
        const int nv = model.nv();
        const int jacobian_body = model.num_bodies() - 1;
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<T> jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        articulus::simd::body_jacobian(model, workspace, in.q.data(), jacobian_body,
            jacobian.data(), articulus::ReferenceFrame::World);

        articulus::Workspace<T> scalar_workspace(model);
        std::vector<T> expected(jacobian.size());
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> lane(static_cast<std::size_t>(6) * nv);
            articulus::body_jacobian(model, scalar_workspace, in.q_env[environment].data(),
                jacobian_body, lane.data(), articulus::ReferenceFrame::World);
            simd_mimic::scatter(expected, lane, batch_size, environment);
        }
        simd_mimic::expect_batched_near(jacobian, expected, "SIMD mimic Jacobian");
    }

    TestCases cases()
    {
        return {
            { "time_derivatives<1>", [] { test_time_derivatives<1>(); } },
            { "time_derivatives<4>", [] { test_time_derivatives<4>(); } },
            { "time_derivatives<native>",
                [] { test_time_derivatives<articulus::simd::native_width_v<float>>(); } },
            { "jacobian_parity<float, native>(fixed base)",
                [] {
                    test_jacobian_parity<float, articulus::simd::native_width_v<float>>(
                        make_model<float>(), 3, 0, false);
                } },
            { "jacobian_parity<double, native>(fixed base)",
                [] {
                    test_jacobian_parity<double, articulus::simd::native_width_v<double>>(
                        make_model<double>(), 3, 0, false);
                } },
            { "jacobian_parity<float, native>(floating base)",
                [] {
                    test_jacobian_parity<float, articulus::simd::native_width_v<float>>(
                        make_free_floating_model<float>(), 1, 0, true);
                } },
            { "jacobian_parity<double, native>(floating base)",
                [] {
                    test_jacobian_parity<double, articulus::simd::native_width_v<double>>(
                        make_free_floating_model<double>(), 1, 0, true);
                } },
            { "batch_view<float, native>",
                [] {
                    test_batch_view<float, articulus::simd::native_width_v<float>>(
                        make_model<float>());
                } },
            { "batch_view<double, native>",
                [] {
                    test_batch_view<double, articulus::simd::native_width_v<double>>(
                        make_model<double>());
                } },
            { "mimic<float, native>(1)",
                [] { test_mimic_jacobian<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] { test_mimic_jacobian<double, articulus::simd::native_width_v<double>>(1); } },
            { "mimic<double, native>(2)",
                [] { test_mimic_jacobian<double, articulus::simd::native_width_v<double>>(2); } },
            { "mimic<double, 1>(1)", [] { test_mimic_jacobian<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] {
                    test_mimic_jacobian<float, articulus::simd::native_width_v<float>>(1, true);
                } },
            { "mimic<double, native>(2, true)",
                [] {
                    test_mimic_jacobian<double, articulus::simd::native_width_v<double>>(2, true);
                } },
        };
    }

} // namespace articulus_test::simd_jacobian
