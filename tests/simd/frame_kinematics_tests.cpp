#include <articulus/algorithm/simd/frame_kinematics.hpp>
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

    template <class T>
    std::vector<T> to_robot_major(const std::vector<T>& values, int dimension, int batch)
    {
        std::vector<T> result(values.size());
        for (int robot = 0; robot < batch; ++robot) {
            for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                result[static_cast<std::size_t>(robot) * dimension + coordinate]
                    = values[static_cast<std::size_t>(coordinate) * batch + robot];
            }
        }
        return result;
    }

    template <class T>
    std::vector<T> to_coordinate_major(const std::vector<T>& values, int dimension, int batch)
    {
        std::vector<T> result(values.size());
        for (int robot = 0; robot < batch; ++robot) {
            for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                result[static_cast<std::size_t>(coordinate) * batch + robot]
                    = values[static_cast<std::size_t>(robot) * dimension + coordinate];
            }
        }
        return result;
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

    template <class T, int Width> void test_center_of_mass_vjp(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const Inputs<T> in(model, batch, 1);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> com_bar(3 * static_cast<std::size_t>(batch)), q_bar(nv * batch),
            expected(nv * batch);
        for (std::size_t i = 0; i < com_bar.size(); ++i) {
            com_bar[i] = T(0.2) + T(0.1) * T(i % 7);
        }
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), bar(3), out(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)] = in.q[static_cast<std::size_t>(i) * batch + robot];
            }
            for (int i = 0; i < 3; ++i) {
                bar[static_cast<std::size_t>(i)]
                    = com_bar[static_cast<std::size_t>(i) * batch + robot];
            }
            articulus::center_of_mass_vjp(model, scalar, q.data(), bar.data(), out.data());
            for (std::size_t i = 0; i < nv; ++i) {
                expected[i * batch + robot] = out[i];
            }
        }
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        articulus::simd::center_of_mass_vjp(
            model, workspace, in.q.data(), com_bar.data(), q_bar.data());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(q_bar[i], expected[i], tolerance_of<T>(), "center of mass VJP");
        }
        const auto q_major = to_robot_major(in.q, model.nq(), batch);
        const auto bar_major = to_robot_major(com_bar, 3, batch);
        std::vector<T> major(expected.size());
        articulus::simd::robot_major::center_of_mass_vjp(
            model, workspace, q_major.data(), bar_major.data(), major.data());
        const auto back = to_coordinate_major(major, model.nv(), batch);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(back[i], expected[i], tolerance_of<T>(), "robot-major center of mass VJP");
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
            { "center_of_mass_vjp<double, native>",
                [] {
                    test_center_of_mass_vjp<double, double_width>(models::branching_tree<double>());
                } },
            { "center_of_mass_vjp_mimic<double, native>",
                [] {
                    test_center_of_mass_vjp<double, double_width>(simd_mimic::make_model<double>());
                } },
            { "invalid_frame<double, native>", [] { test_invalid_frame<double, double_width>(); } },
        };
    }

} // namespace articulus_test::simd_frame_kinematics
