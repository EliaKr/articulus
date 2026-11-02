#include <articulus/algorithm/simd/center_of_mass.hpp>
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

    template <class T, int Width>
    void test_frame_jacobian_and_center_of_mass(const articulus::Model<T>& original)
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
        std::vector<T> expected_com(3 * static_cast<std::size_t>(batch)),
            expected_tangent(3 * static_cast<std::size_t>(batch));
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
            articulus::Vec3<T> com, velocity;
            articulus::center_of_mass(model, scalar, q.data(), dq.data(), &com, &velocity);
            const std::size_t r = static_cast<std::size_t>(robot) * 3;
            expected_com[r] = com.x;
            expected_com[r + 1] = com.y;
            expected_com[r + 2] = com.z;
            expected_tangent[r] = velocity.x;
            expected_tangent[r + 1] = velocity.y;
            expected_tangent[r + 2] = velocity.z;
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

        std::vector<T> com(expected_com.size()), tangent(expected_com.size());
        articulus::simd::robot_major::center_of_mass(
            model, workspace, q_major.data(), dq_major.data(), com.data(), tangent.data());
        near(com, expected_com, "center of mass");
        near(tangent, expected_tangent, "center of mass tangent");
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

    template <class T, int Width>
    void test_center_of_mass_jacobian(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const Inputs<T> in(model, batch, 1);
        std::vector<T> bar(nv * 3 * batch);
        for (std::size_t i = 0; i < bar.size(); ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        std::vector<T> expected_J(bar.size()), expected_dJ(bar.size()), expected_q_bar(nv * batch);
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 3),
                J(nv * 3), dJ(nv * 3), q_bar(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)] = in.q[static_cast<std::size_t>(i) * batch + robot];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[i * batch + robot];
            }
            for (std::size_t i = 0; i < nv * 3; ++i) {
                one_bar[i] = bar[i * batch + robot];
            }
            articulus::center_of_mass_jacobian_jvp(
                model, scalar, q.data(), dq.data(), J.data(), dJ.data());
            articulus::center_of_mass_jacobian_vjp(
                model, scalar, q.data(), one_bar.data(), q_bar.data());
            for (std::size_t i = 0; i < nv * 3; ++i) {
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
        articulus::simd::center_of_mass_jacobian_jvp(
            model, workspace, in.q.data(), in.dq.data(), J.data(), dJ.data());
        articulus::simd::center_of_mass_jacobian_vjp(
            model, workspace, in.q.data(), bar.data(), q_bar.data());
        near(J, expected_J, "batched COM Jacobian");
        near(dJ, expected_dJ, "batched COM Jacobian tangent");
        near(q_bar, expected_q_bar, "batched COM Jacobian cotangent");

        const int dims = model.nv() * 3;
        const auto q_major = to_robot_major(in.q, model.nq(), batch);
        const auto dq_major = to_robot_major(in.dq, model.nv(), batch);
        const auto bar_major = to_robot_major(bar, dims, batch);
        std::vector<T> J_major(bar.size()), dJ_major(bar.size()), q_bar_major(nv * batch);
        articulus::simd::robot_major::center_of_mass_jacobian_jvp(
            model, workspace, q_major.data(), dq_major.data(), J_major.data(), dJ_major.data());
        articulus::simd::robot_major::center_of_mass_jacobian_vjp(
            model, workspace, q_major.data(), bar_major.data(), q_bar_major.data());
        near(to_coordinate_major(J_major, dims, batch), expected_J, "robot-major COM Jacobian");
        near(to_coordinate_major(dJ_major, dims, batch), expected_dJ, "robot-major COM tangent");
        near(to_coordinate_major(q_bar_major, model.nv(), batch), expected_q_bar,
            "robot-major COM VJP");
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
            { "frame_jacobian_and_com<double, native>",
                [] {
                    test_frame_jacobian_and_center_of_mass<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "frame_jacobian_and_com_mimic<double, native>",
                [] {
                    test_frame_jacobian_and_center_of_mass<double, double_width>(
                        simd_mimic::make_model<double>());
                } },
            { "frame_jacobian_and_com_mimic_floating<double, native>",
                [] {
                    test_frame_jacobian_and_center_of_mass<double, double_width>(
                        simd_mimic::make_model<double>(true));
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
            { "center_of_mass_jacobian<double, native>",
                [] {
                    test_center_of_mass_jacobian<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "center_of_mass_massive_root<double, native>",
                [] {
                    const auto model = models::with_massive_root(models::branching_tree<double>());
                    test_center_of_mass_jacobian<double, double_width>(model);
                    test_center_of_mass_vjp<double, double_width>(model);
                    test_frame_jacobian_and_center_of_mass<double, double_width>(model);
                } },
            { "center_of_mass_jacobian_mimic<double, native>",
                [] {
                    test_center_of_mass_jacobian<double, double_width>(
                        simd_mimic::make_model<double>());
                } },
            { "center_of_mass_jacobian_mimic_floating<double, native>",
                [] {
                    test_center_of_mass_jacobian<double, double_width>(
                        simd_mimic::make_model<double>(true));
                } },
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
