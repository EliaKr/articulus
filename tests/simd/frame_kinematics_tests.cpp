#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/simd/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/simd.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/models.hpp"
#include "../support/parity/frame_kinematics.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_frame_kinematics
{
    using namespace articulus_test::frame_kinematics_cases;
    using namespace articulus_test::parity;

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
        const Inputs<T> in(model, batch, 1);
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        run_frame_jacobian_parity(
            model, in, batch, tolerance_of<T>(), "batched",
            [&](int frame, const std::vector<T>& bar, std::vector<T>& J, std::vector<T>& dJ,
                std::vector<T>& q_bar) {
                articulus::simd::frame_jacobian_jvp(
                    model, workspace, in.q.data(), in.dq.data(), frame, J.data(), dJ.data());
                articulus::simd::frame_jacobian_vjp(
                    model, workspace, in.q.data(), frame, bar.data(), q_bar.data());
            },
            [&](int frame, articulus::ReferenceFrame reference, std::vector<T>& J,
                std::vector<T>& dJ) {
                articulus::simd::frame_jacobian_jvp(model, workspace, in.q.data(), in.dq.data(),
                    frame, J.data(), dJ.data(), reference);
            });
    }

    template <class T, int Width> void test_body_jacobian(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const Inputs<T> in(model, batch, 1);
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        run_body_jacobian_parity(model, in, batch, tolerance_of<T>(), "batched",
            [&](int body, const std::vector<T>& bar, std::vector<T>& J, std::vector<T>& dJ,
                std::vector<T>& q_bar) {
                articulus::simd::body_jacobian_jvp(
                    model, workspace, in.q.data(), in.dq.data(), body, J.data(), dJ.data());
                articulus::simd::body_jacobian_vjp(
                    model, workspace, in.q.data(), body, bar.data(), q_bar.data());
            });
    }

    template <class T, int Width> void test_multi_body_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch = 7;
        const Inputs<T> in(model, batch, 3);
        articulus::simd::Workspace<T, Width> workspace(model, batch);
        run_multi_body_jacobian_parity(
            model, in, batch, tolerance_of<T>(), "batched",
            [&](const std::vector<int>& bodies, const std::vector<T>& bar,
                articulus::ReferenceFrame reference, std::vector<T>& J, std::vector<T>& dJ,
                std::vector<T>& q_bar) {
                const int count = static_cast<int>(bodies.size());
                articulus::simd::body_jacobian_jvp(model, workspace, in.q.data(), in.dq.data(),
                    bodies.data(), count, J.data(), dJ.data(), reference);
                articulus::simd::body_jacobian_vjp(model, workspace, in.q.data(), bodies.data(),
                    count, bar.data(), q_bar.data(), reference);
            },
            [&](articulus::ReferenceFrame reference, std::vector<T>& empty_q_bar) {
                articulus::simd::body_jacobian_jvp(model, workspace, in.q.data(), in.dq.data(),
                    static_cast<const int*>(nullptr), 0, static_cast<T*>(nullptr),
                    static_cast<T*>(nullptr), reference);
                articulus::simd::body_jacobian_vjp(model, workspace, in.q.data(),
                    static_cast<const int*>(nullptr), 0, static_cast<const T*>(nullptr),
                    empty_q_bar.data(), reference);
            });
    }

    template <class T, int Width> void test_frame_acceleration_derivatives()
    {
        const auto model = with_frames(models::branching_tree<T>());
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> sws(model, batch, 2);
        run_frame_accel_derivatives_parity(model, batch, 1e-10, "simd",
            [&](const Inputs<T>& in, const std::vector<int>& frames, articulus::ReferenceFrame ref,
                std::vector<T>& acc, std::vector<T>& da_dq, std::vector<T>& da_dv,
                std::vector<T>& da_da) {
                articulus::simd::frame_acceleration_derivatives(model, sws, in.q.data(),
                    in.v.data(), in.a.data(), frames.data(), static_cast<int>(frames.size()),
                    da_dq.data(), da_dv.data(), da_da.data(), acc.data(), ref);
            });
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
            { "multi_body_jacobian<double, native>",
                [] {
                    test_multi_body_jacobian<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "multi_body_jacobian<float, native>",
                [] {
                    test_multi_body_jacobian<float, float_width>(models::branching_tree<float>());
                } },
            { "multi_body_jacobian_mimic<double, native>",
                [] {
                    test_multi_body_jacobian<double, double_width>(
                        simd_mimic::make_model<double>());
                } },
            { "multi_body_jacobian_mimic_floating<double, native>",
                [] {
                    test_multi_body_jacobian<double, double_width>(
                        simd_mimic::make_model<double>(true));
                } },
            { "frame_acceleration_derivatives<double, native>",
                [] { test_frame_acceleration_derivatives<double, double_width>(); } },
            { "invalid_frame<double, native>", [] { test_invalid_frame<double, double_width>(); } },
        };
    }

} // namespace articulus_test::simd_frame_kinematics
