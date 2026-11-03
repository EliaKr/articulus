#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/simd.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/frame_kinematics_cases.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_frame_kinematics
{
    using namespace articulus_test::frame_kinematics_cases;

    template <class T> T tolerance_of() { return std::is_same_v<T, float> ? T(2e-3) : T(1e-9); }

    template <class T, int Width>
    Results<T> batch_results(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& workspace, const Inputs<T>& in,
        const std::vector<int>& frames, int batch)
    {
        namespace simd = articulus::simd;
        const int count = static_cast<int>(frames.size());
        Results<T> out(model.nv(), batch, count);
        simd::frame_kinematics(model, workspace, in.q.data(), in.v.data(), in.a.data(),
            frames.data(), count, out.pose.data(), out.velocity.data(), out.acceleration.data());
        simd::frame_kinematics_jvp(model, workspace, in.q.data(), in.v.data(), in.a.data(),
            in.dq.data(), in.dv.data(), in.da.data(), frames.data(), count, out.pose_tangent.data(),
            out.velocity_tangent.data(), out.acceleration_tangent.data());
        simd::frame_kinematics_vjp(model, workspace, in.q.data(), in.v.data(), in.a.data(),
            frames.data(), count, in.pose_bar.data(), in.velocity_bar.data(),
            in.acceleration_bar.data(), out.q_bar.data(), out.v_bar.data(), out.a_bar.data());
        return out;
    }

    template <class T, int Width>
    Results<T> robot_major_results(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& workspace, const Inputs<T>& in,
        const std::vector<int>& frames, int batch)
    {
        namespace rm = articulus::simd::robot_major;
        const int count = static_cast<int>(frames.size());
        const int nq = model.nq(), nv = model.nv(), motions = count * 6, poses = count * 12;
        const auto q = to_robot_major(in.q, nq, batch), v = to_robot_major(in.v, nv, batch),
                   a = to_robot_major(in.a, nv, batch), dq = to_robot_major(in.dq, nv, batch),
                   dv = to_robot_major(in.dv, nv, batch), da = to_robot_major(in.da, nv, batch),
                   pose_bar = to_robot_major(in.pose_bar, motions, batch),
                   velocity_bar = to_robot_major(in.velocity_bar, motions, batch),
                   acceleration_bar = to_robot_major(in.acceleration_bar, motions, batch);
        Results<T> raw(nv, batch, count);
        rm::frame_kinematics(model, workspace, q.data(), v.data(), a.data(), frames.data(), count,
            raw.pose.data(), raw.velocity.data(), raw.acceleration.data());
        rm::frame_kinematics_jvp(model, workspace, q.data(), v.data(), a.data(), dq.data(),
            dv.data(), da.data(), frames.data(), count, raw.pose_tangent.data(),
            raw.velocity_tangent.data(), raw.acceleration_tangent.data());
        rm::frame_kinematics_vjp(model, workspace, q.data(), v.data(), a.data(), frames.data(),
            count, pose_bar.data(), velocity_bar.data(), acceleration_bar.data(), raw.q_bar.data(),
            raw.v_bar.data(), raw.a_bar.data());
        Results<T> out(nv, batch, count);
        out.pose = to_coordinate_major(raw.pose, poses, batch);
        out.velocity = to_coordinate_major(raw.velocity, motions, batch);
        out.acceleration = to_coordinate_major(raw.acceleration, motions, batch);
        out.pose_tangent = to_coordinate_major(raw.pose_tangent, motions, batch);
        out.velocity_tangent = to_coordinate_major(raw.velocity_tangent, motions, batch);
        out.acceleration_tangent = to_coordinate_major(raw.acceleration_tangent, motions, batch);
        out.q_bar = to_coordinate_major(raw.q_bar, nv, batch);
        out.v_bar = to_coordinate_major(raw.v_bar, nv, batch);
        out.a_bar = to_coordinate_major(raw.a_bar, nv, batch);
        return out;
    }

    template <class T, int Width>
    void test_matches_scalar(const articulus::Model<T>& original, int threads)
    {
        const articulus::Model<T> model = with_frames(original);
        const int batch = 4 * Width + 1;
        const std::vector<int> frames { model.num_frames() - 1, model.num_frames() - 2 };
        const Inputs<T> in(model, batch, 2);
        const std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch), model);
        const Results<T> expected = scalar_results(models, in, frames, batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch, threads);
        expect_results_near(
            batch_results(model, workspace, in, frames, batch), expected, tolerance_of<T>());
        expect_results_near(
            robot_major_results(model, workspace, in, frames, batch), expected, tolerance_of<T>());
    }

    // Accelerations and velocities see each robot's joint values only through q, v and a, so the
    // armature and damping of a robot must not change frame kinematics.
    template <class T, int Width> void test_joint_dynamics_do_not_matter()
    {
        const articulus::Model<T> plain = with_frames(models::branching_tree<T>());
        const articulus::Model<T> model = per_robot::with_robot_joint_dynamics(plain, 2);
        const int batch = Width + 1;
        const std::vector<int> frames { model.num_frames() - 1 };
        const Inputs<T> in(model, batch, 1);
        articulus::simd::Workspace<T, Width> workspace(model, batch, 1);
        const std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch), plain);
        expect_results_near(batch_results(model, workspace, in, frames, batch),
            scalar_results(models, in, frames, batch), tolerance_of<T>());
    }

    template <class T, int Width> void test_frame_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        const int batch = 2 * Width + 1;
        const int frame = model.num_frames() - 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const Inputs<T> in(model, batch, 1);
        std::vector<T> bar(nv * 6 * batch);
        for (std::size_t i = 0; i < bar.size(); ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        std::vector<T> expected_J(bar.size()), expected_dJ(bar.size()), expected_q_bar(nv * batch);
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 6),
                J(nv * 6), dJ(nv * 6), q_bar(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)] = in.q[static_cast<std::size_t>(i) * batch + robot];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[i * batch + robot];
            }
            for (std::size_t i = 0; i < nv * 6; ++i) {
                one_bar[i] = bar[i * batch + robot];
            }
            articulus::frame_jacobian_jvp(
                model, scalar, q.data(), dq.data(), frame, J.data(), dJ.data());
            articulus::frame_jacobian_vjp(
                model, scalar, q.data(), frame, one_bar.data(), q_bar.data());
            for (std::size_t i = 0; i < nv * 6; ++i) {
                expected_J[i * batch + robot] = J[i];
                expected_dJ[i * batch + robot] = dJ[i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                expected_q_bar[i * batch + robot] = q_bar[i];
            }
        }
        const auto near = [](const std::vector<T>& x, const std::vector<T>& y, const char* name) {
            for (std::size_t i = 0; i < y.size(); ++i) {
                expect_near(x[i], y[i], tolerance_of<T>(), name);
            }
        };
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        std::vector<T> J(bar.size()), dJ(bar.size()), q_bar(nv * batch);
        articulus::simd::frame_jacobian_jvp(
            model, workspace, in.q.data(), in.dq.data(), frame, J.data(), dJ.data());
        articulus::simd::frame_jacobian_vjp(
            model, workspace, in.q.data(), frame, bar.data(), q_bar.data());
        near(J, expected_J, "batched Jacobian");
        near(dJ, expected_dJ, "batched Jacobian tangent");
        near(q_bar, expected_q_bar, "batched Jacobian cotangent");

        const int dims = model.nv() * 6;
        const auto q_major = to_robot_major(in.q, model.nq(), batch);
        const auto dq_major = to_robot_major(in.dq, model.nv(), batch);
        const auto bar_major = to_robot_major(bar, dims, batch);
        std::vector<T> J_major(bar.size()), dJ_major(bar.size()), q_bar_major(nv * batch);
        articulus::simd::robot_major::frame_jacobian_jvp(model, workspace, q_major.data(),
            dq_major.data(), frame, J_major.data(), dJ_major.data());
        articulus::simd::robot_major::frame_jacobian_vjp(
            model, workspace, q_major.data(), frame, bar_major.data(), q_bar_major.data());
        near(to_coordinate_major(J_major, dims, batch), expected_J, "robot-major Jacobian");
        near(to_coordinate_major(dJ_major, dims, batch), expected_dJ, "robot-major tangent");
        near(
            to_coordinate_major(q_bar_major, model.nv(), batch), expected_q_bar, "robot-major VJP");
    }

    template <class T, int Width> void test_body_jacobian(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const Inputs<T> in(model, batch, 1);
        std::vector<T> bar(nv * 6 * batch);
        for (std::size_t i = 0; i < bar.size(); ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        articulus::Workspace<T> scalar(model);
        const auto near = [](const std::vector<T>& x, const std::vector<T>& y, const char* name) {
            for (std::size_t i = 0; i < y.size(); ++i) {
                expect_near(x[i], y[i], tolerance_of<T>(), name);
            }
        };
        for (const int body : { model.num_bodies() - 1, model.num_bodies() / 2 }) {
            std::vector<T> expected_J(bar.size()), expected_dJ(bar.size()),
                expected_q_bar(nv * batch);
            for (int robot = 0; robot < batch; ++robot) {
                std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 6),
                    J(nv * 6), dJ(nv * 6), q_bar(nv);
                for (int i = 0; i < model.nq(); ++i) {
                    q[static_cast<std::size_t>(i)]
                        = in.q[static_cast<std::size_t>(i) * batch + robot];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    dq[i] = in.dq[i * batch + robot];
                }
                for (std::size_t i = 0; i < nv * 6; ++i) {
                    one_bar[i] = bar[i * batch + robot];
                }
                articulus::body_jacobian_jvp(
                    model, scalar, q.data(), dq.data(), body, J.data(), dJ.data());
                articulus::body_jacobian_vjp(
                    model, scalar, q.data(), body, one_bar.data(), q_bar.data());
                for (std::size_t i = 0; i < nv * 6; ++i) {
                    expected_J[i * batch + robot] = J[i];
                    expected_dJ[i * batch + robot] = dJ[i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    expected_q_bar[i * batch + robot] = q_bar[i];
                }
            }
            std::vector<T> J(bar.size()), dJ(bar.size()), q_bar(nv * batch);
            articulus::simd::body_jacobian_jvp(
                model, workspace, in.q.data(), in.dq.data(), body, J.data(), dJ.data());
            articulus::simd::body_jacobian_vjp(
                model, workspace, in.q.data(), body, bar.data(), q_bar.data());
            near(J, expected_J, "batched body Jacobian");
            near(dJ, expected_dJ, "batched body Jacobian tangent");
            near(q_bar, expected_q_bar, "batched body Jacobian cotangent");

            const int dims = model.nv() * 6;
            const auto q_major = to_robot_major(in.q, model.nq(), batch);
            const auto dq_major = to_robot_major(in.dq, model.nv(), batch);
            const auto bar_major = to_robot_major(bar, dims, batch);
            std::vector<T> J_major(bar.size()), dJ_major(bar.size()), q_bar_major(nv * batch);
            articulus::simd::robot_major::body_jacobian_jvp(model, workspace, q_major.data(),
                dq_major.data(), body, J_major.data(), dJ_major.data());
            articulus::simd::robot_major::body_jacobian_vjp(
                model, workspace, q_major.data(), body, bar_major.data(), q_bar_major.data());
            near(to_coordinate_major(J_major, dims, batch), expected_J, "robot-major Jacobian");
            near(to_coordinate_major(dJ_major, dims, batch), expected_dJ, "robot-major tangent");
            near(to_coordinate_major(q_bar_major, model.nv(), batch), expected_q_bar,
                "robot-major VJP");
        }
    }

    template <class T, int Width> void test_invalid_frame()
    {
        const articulus::Model<T> model = with_frames(models::branching_tree<T>());
        articulus::simd::Workspace<T, Width> workspace(model, 2);
        const Inputs<T> in(model, 2, 1);
        std::vector<T> pose(24);
        const int bad = model.num_frames();
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::simd::frame_kinematics(model, workspace, in.q.data(),
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), &bad, 1,
                    pose.data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr));
            },
            "frame out of range");
    }

    TestCases cases()
    {
        constexpr int float_width = articulus::simd::native_width_v<float>;
        constexpr int double_width = articulus::simd::native_width_v<double>;
        return {
            { "matches_scalar<double, native>",
                [] {
                    test_matches_scalar<double, double_width>(models::branching_tree<double>(), 1);
                    test_matches_scalar<double, double_width>(models::branching_tree<double>(), 3);
                } },
            { "matches_scalar<float, native>",
                [] {
                    test_matches_scalar<float, float_width>(models::branching_tree<float>(), 3);
                } },
            { "matches_scalar<double, 1>",
                [] { test_matches_scalar<double, 1>(models::branching_tree<double>(), 1); } },
            { "matches_scalar_mimic<double, native>",
                [] {
                    test_matches_scalar<double, double_width>(simd_mimic::make_model<double>(), 3);
                } },
            { "matches_scalar_mimic_floating<double, native>",
                [] {
                    test_matches_scalar<double, double_width>(
                        simd_mimic::make_model<double>(true), 3);
                } },
            { "joint_dynamics_do_not_matter<double, native>",
                [] { test_joint_dynamics_do_not_matter<double, double_width>(); } },
            { "frame_jacobian<double, native>",
                [] {
                    test_frame_jacobian<double, double_width>(models::branching_tree<double>());
                } },
            { "frame_jacobian_mimic<double, native>",
                [] {
                    test_frame_jacobian<double, double_width>(simd_mimic::make_model<double>());
                } },
            { "frame_jacobian_mimic_floating<double, native>",
                [] {
                    test_frame_jacobian<double, double_width>(simd_mimic::make_model<double>(true));
                } },
            { "body_jacobian<double, native>",
                [] {
                    test_body_jacobian<double, double_width>(models::branching_tree<double>());
                } },
            { "body_jacobian_mimic<double, native>",
                [] {
                    test_body_jacobian<double, double_width>(simd_mimic::make_model<double>());
                } },
            { "body_jacobian_mimic_floating<double, native>",
                [] {
                    test_body_jacobian<double, double_width>(simd_mimic::make_model<double>(true));
                } },
            { "invalid_frame<double, native>", [] { test_invalid_frame<double, double_width>(); } },
        };
    }

} // namespace articulus_test::simd_frame_kinematics
