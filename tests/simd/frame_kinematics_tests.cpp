#include <articulus/algorithm/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/frame_kinematics_derivatives.hpp>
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
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[robot * nv + i];
            }
            for (std::size_t i = 0; i < nv * 6; ++i) {
                one_bar[i] = bar[robot * nv * 6 + i];
            }
            articulus::frame_jacobian_jvp(
                model, scalar, q.data(), dq.data(), frame, J.data(), dJ.data());
            articulus::frame_jacobian_vjp(
                model, scalar, q.data(), frame, one_bar.data(), q_bar.data());
            for (std::size_t i = 0; i < nv * 6; ++i) {
                expected_J[robot * nv * 6 + i] = J[i];
                expected_dJ[robot * nv * 6 + i] = dJ[i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                expected_q_bar[robot * nv + i] = q_bar[i];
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
        for (const auto reference :
            { articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            for (int robot = 0; robot < batch; ++robot) {
                std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), J1(nv * 6),
                    dJ1(nv * 6);
                for (int i = 0; i < model.nq(); ++i) {
                    q[static_cast<std::size_t>(i)]
                        = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    dq[i] = in.dq[robot * nv + i];
                }
                articulus::frame_jacobian_jvp(
                    model, scalar, q.data(), dq.data(), frame, J1.data(), dJ1.data(), reference);
                for (std::size_t i = 0; i < nv * 6; ++i) {
                    expected_J[robot * nv * 6 + i] = J1[i];
                    expected_dJ[robot * nv * 6 + i] = dJ1[i];
                }
            }
            articulus::simd::frame_jacobian_jvp(
                model, workspace, in.q.data(), in.dq.data(), frame, J.data(), dJ.data(), reference);
            near(J, expected_J, "batched expressed Jacobian");
            near(dJ, expected_dJ, "batched expressed Jacobian tangent");
        }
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
                        = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    dq[i] = in.dq[robot * nv + i];
                }
                for (std::size_t i = 0; i < nv * 6; ++i) {
                    one_bar[i] = bar[robot * nv * 6 + i];
                }
                articulus::body_jacobian_jvp(
                    model, scalar, q.data(), dq.data(), body, J.data(), dJ.data());
                articulus::body_jacobian_vjp(
                    model, scalar, q.data(), body, one_bar.data(), q_bar.data());
                for (std::size_t i = 0; i < nv * 6; ++i) {
                    expected_J[robot * nv * 6 + i] = J[i];
                    expected_dJ[robot * nv * 6 + i] = dJ[i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    expected_q_bar[robot * nv + i] = q_bar[i];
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
        }
    }

    template <class T, int Width> void test_multi_body_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch = 7;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::vector<int> bodies { model.num_bodies() - 1, model.num_bodies() / 2, 0 };
        const std::size_t count = bodies.size();
        const std::size_t stride = nv * 6;
        const std::size_t robot_stride = count * stride;
        const Inputs<T> in(model, batch, 3);
        std::vector<T> bar(robot_stride * batch);
        for (std::size_t i = 0; i < bar.size(); ++i) {
            bar[i] = T(0.1) * T(i % 13) - T(0.5);
        }
        articulus::simd::Workspace<T, Width> workspace(model, batch);
        articulus::Workspace<T> scalar(model);
        const auto near = [](const std::vector<T>& x, const std::vector<T>& y, const char* name) {
            for (std::size_t i = 0; i < y.size(); ++i) {
                expect_near(x[i], y[i], tolerance_of<T>(), name);
            }
        };
        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            std::vector<T> expected_J(bar.size()), expected_dJ(bar.size()),
                expected_q_bar(nv * batch);
            for (int robot = 0; robot < batch; ++robot) {
                std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv),
                    one_bar(robot_stride), J(robot_stride), dJ(robot_stride), q_bar(nv);
                for (int i = 0; i < model.nq(); ++i) {
                    q[static_cast<std::size_t>(i)]
                        = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    dq[i] = in.dq[robot * nv + i];
                }
                for (std::size_t i = 0; i < robot_stride; ++i) {
                    one_bar[i] = bar[robot * robot_stride + i];
                }
                articulus::body_jacobian_jvp(model, scalar, q.data(), dq.data(), bodies.data(),
                    static_cast<int>(count), J.data(), dJ.data(), reference);
                articulus::body_jacobian_vjp(model, scalar, q.data(), bodies.data(),
                    static_cast<int>(count), one_bar.data(), q_bar.data(), reference);
                for (std::size_t i = 0; i < robot_stride; ++i) {
                    expected_J[robot * robot_stride + i] = J[i];
                    expected_dJ[robot * robot_stride + i] = dJ[i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    expected_q_bar[robot * nv + i] = q_bar[i];
                }
            }
            std::vector<T> J(bar.size()), dJ(bar.size()), q_bar(nv * batch);
            articulus::simd::body_jacobian_jvp(model, workspace, in.q.data(), in.dq.data(),
                bodies.data(), static_cast<int>(count), J.data(), dJ.data(), reference);
            articulus::simd::body_jacobian_vjp(model, workspace, in.q.data(), bodies.data(),
                static_cast<int>(count), bar.data(), q_bar.data(), reference);
            near(J, expected_J, "batched multi-body Jacobian");
            near(dJ, expected_dJ, "batched multi-body Jacobian tangent");
            near(q_bar, expected_q_bar, "batched multi-body Jacobian cotangent");

            // Empty body list.
            std::vector<T> empty_q_bar(nv * batch, T(1));
            articulus::simd::body_jacobian_jvp(model, workspace, in.q.data(), in.dq.data(),
                static_cast<const int*>(nullptr), 0, static_cast<T*>(nullptr),
                static_cast<T*>(nullptr), reference);
            articulus::simd::body_jacobian_vjp(model, workspace, in.q.data(),
                static_cast<const int*>(nullptr), 0, static_cast<const T*>(nullptr),
                empty_q_bar.data(), reference);
            near(empty_q_bar, std::vector<T>(nv * batch, T(0)),
                "empty batched multi-body VJP zeros q_bar");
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
                [] {
                    const auto model = with_frames(models::branching_tree<double>());
                    const int batch = 2 * double_width + 1;
                    const std::vector<int> frames { model.num_frames() - 1,
                        model.num_frames() - 2 };
                    const int fc = static_cast<int>(frames.size()), nv = model.nv(),
                              nq = model.nq();
                    const Inputs<double> in(model, batch, fc);
                    articulus::simd::Workspace<double, double_width> sws(model, batch, 2);
                    articulus::Workspace<double> ws(model);
                    const std::size_t per_robot = static_cast<std::size_t>(fc) * nv * 6;
                    for (const auto ref : { articulus::ReferenceFrame::Local,
                             articulus::ReferenceFrame::LocalWorldAligned,
                             articulus::ReferenceFrame::World }) {
                        std::vector<double> acc(batch * fc * 6), da_dq(batch * per_robot),
                            da_dv(batch * per_robot), da_da(batch * per_robot);
                        articulus::simd::frame_acceleration_derivatives(model, sws, in.q.data(),
                            in.v.data(), in.a.data(), frames.data(), fc, da_dq.data(), da_dv.data(),
                            da_da.data(), acc.data(), ref);
                        std::vector<double> r_acc(batch * fc * 6), r_dq(batch * per_robot),
                            r_dv(batch * per_robot), r_da(batch * per_robot);
                        for (int r = 0; r < batch; ++r) {
                            articulus::frame_acceleration_derivatives(model, ws,
                                in.q.data() + r * nq, in.v.data() + r * nv, in.a.data() + r * nv,
                                frames.data(), fc, r_dq.data() + r * per_robot,
                                r_dv.data() + r * per_robot, r_da.data() + r * per_robot,
                                r_acc.data() + r * fc * 6, ref);
                        }
                        expect_all_near_relative(
                            acc, r_acc, 1e-10, "simd frame_acceleration_derivatives acc");
                        expect_all_near_relative(
                            da_dq, r_dq, 1e-10, "simd frame_acceleration_derivatives da_dq");
                        expect_all_near_relative(
                            da_dv, r_dv, 1e-10, "simd frame_acceleration_derivatives da_dv");
                        expect_all_near_relative(
                            da_da, r_da, 1e-10, "simd frame_acceleration_derivatives da_da");
                    }
                } },
            { "invalid_frame<double, native>", [] { test_invalid_frame<double, double_width>(); } },
        };
    }

} // namespace articulus_test::simd_frame_kinematics
