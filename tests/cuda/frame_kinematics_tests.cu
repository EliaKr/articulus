#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/frame_kinematics_derivatives.hpp>
#include <articulus/cuda.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/frame_kinematics_cases.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace
{
    using namespace articulus_test;
    using namespace articulus_test::frame_kinematics_cases;

    template <class T> T tolerance_of() { return std::is_same_v<T, float> ? T(5e-3) : T(1e-9); }

    template <class T>
    Results<T> batch_results(const articulus::cuda::DeviceModel<T>& device_model,
        articulus::cuda::Batch<T>& batch, const articulus::Model<T>& model, const Inputs<T>& in,
        const std::vector<int>& frames, int batch_size)
    {
        const int count = static_cast<int>(frames.size());
        const int motions = count * 6;
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        state.v = in.v;
        state.a = in.a;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        batch.upload_dv(in.dv);
        batch.upload_da(in.da);

        const std::size_t entries = static_cast<std::size_t>(motions) * batch_size;
        DeviceArray<T> pose(static_cast<std::size_t>(count) * 12 * batch_size), velocity(entries),
            acceleration(entries), pose_tangent(entries), velocity_tangent(entries),
            acceleration_tangent(entries), pose_bar(in.pose_bar), velocity_bar(in.velocity_bar),
            acceleration_bar(in.acceleration_bar);
        articulus::cuda::frame_kinematics(
            device_model, batch, frames, pose.data, velocity.data, acceleration.data, nullptr);
        articulus::cuda::frame_kinematics_jvp(device_model, batch, frames, pose_tangent.data,
            velocity_tangent.data, acceleration_tangent.data, nullptr);
        articulus::cuda::frame_kinematics_vjp(device_model, batch, frames, pose_bar.data,
            velocity_bar.data, acceleration_bar.data, nullptr);

        const std::size_t n = static_cast<std::size_t>(model.nv()) * batch_size;
        std::vector<T> q_bar(n), v_bar(n), a_bar(n);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "synchronize");
        articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                           n * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        articulus::cuda::detail::check(cudaMemcpy(v_bar.data(), batch.rnea_vjp_v_bar_device(),
                                           n * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        articulus::cuda::detail::check(cudaMemcpy(a_bar.data(), batch.rnea_vjp_a_bar_device(),
                                           n * sizeof(T), cudaMemcpyDeviceToHost),
            "download");

        Results<T> out(model.nv(), batch_size, count);
        out.pose = pose.download();
        out.velocity = velocity.download();
        out.acceleration = acceleration.download();
        out.pose_tangent = pose_tangent.download();
        out.velocity_tangent = velocity_tangent.download();
        out.acceleration_tangent = acceleration_tangent.download();
        out.q_bar = q_bar;
        out.v_bar = v_bar;
        out.a_bar = a_bar;
        return out;
    }

    template <class T> void test_matches_scalar(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const std::vector<int> frames { model.num_frames() - 1, model.num_frames() - 2 };
        const Inputs<T> in(model, batch_size, 2);
        const std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch_size), model);
        const Results<T> expected = scalar_results(models, in, frames, batch_size);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        expect_results_near(batch_results(device_model, batch, model, in, frames, batch_size),
            expected, tolerance_of<T>());
        // Another list of frames replaces the one on the device.
        const std::vector<int> one { model.num_frames() - 1 };
        const Inputs<T> single(model, batch_size, 1);
        expect_results_near(batch_results(device_model, batch, model, single, one, batch_size),
            scalar_results(models, single, one, batch_size), tolerance_of<T>());
    }

    template <class T> void test_frame_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const int frame = model.num_frames() - 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 6 * batch_size;
        const Inputs<T> in(model, batch_size, 1);
        std::vector<T> bar(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        std::vector<T> expected_J(entries), expected_dJ(entries), expected_q_bar(nv * batch_size);
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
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
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        const std::vector<T> zeros(entries, T(0));
        DeviceArray<T> J(zeros), dJ(zeros), device_bar(bar);
        articulus::cuda::frame_jacobian_jvp(device_model, batch, frame, J.data, dJ.data, nullptr);
        articulus::cuda::frame_jacobian_vjp(device_model, batch, frame, device_bar.data, nullptr);
        const std::vector<T> J_host = J.download(), dJ_host = dJ.download();
        std::vector<T> q_bar(expected_q_bar.size());
        articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                           q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        for (std::size_t i = 0; i < entries; ++i) {
            expect_near(J_host[i], expected_J[i], tolerance_of<T>(), "device Jacobian");
            expect_near(dJ_host[i], expected_dJ[i], tolerance_of<T>(), "device Jacobian tangent");
        }
        for (std::size_t i = 0; i < q_bar.size(); ++i) {
            expect_near(
                q_bar[i], expected_q_bar[i], tolerance_of<T>(), "device Jacobian cotangent");
        }
        for (const auto reference :
            { articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            for (int robot = 0; robot < batch_size; ++robot) {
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
            DeviceArray<T> J_ref(zeros), dJ_ref(zeros);
            articulus::cuda::frame_jacobian_jvp(
                device_model, batch, frame, J_ref.data, dJ_ref.data, reference, nullptr);
            const std::vector<T> J_ref_host = J_ref.download(), dJ_ref_host = dJ_ref.download();
            for (std::size_t i = 0; i < entries; ++i) {
                expect_near(
                    J_ref_host[i], expected_J[i], tolerance_of<T>(), "device expressed Jacobian");
                expect_near(dJ_ref_host[i], expected_dJ[i], tolerance_of<T>(),
                    "device expressed Jacobian tangent");
            }
        }
    }

    // Two bodies on one batch in turn, since the batch keeps the last body's support, and a frame
    // of the first between them, whose index must not read as the body's.
    template <class T> void test_body_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 6 * batch_size;
        const Inputs<T> in(model, batch_size, 1);
        std::vector<T> bar(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        articulus::Workspace<T> scalar(model);
        for (const int body : { model.num_bodies() - 1, model.num_bodies() / 2 }) {
            std::vector<T> expected_J(entries), expected_dJ(entries),
                expected_q_bar(nv * batch_size);
            for (int robot = 0; robot < batch_size; ++robot) {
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
            const auto check = [&](const std::vector<T>& seed, const std::vector<T>& want_J,
                                   const std::vector<T>& want_dJ) {
                const std::vector<T> zeros(entries, T(0));
                DeviceArray<T> J(zeros), dJ(zeros), frame_J(zeros), device_bar(seed);
                articulus::cuda::frame_jacobian_jvp(device_model, batch, model.num_frames() - 1,
                    frame_J.data, static_cast<T*>(nullptr), nullptr);
                articulus::cuda::body_jacobian_jvp(
                    device_model, batch, body, J.data, dJ.data, nullptr);
                articulus::cuda::body_jacobian_vjp(
                    device_model, batch, body, device_bar.data, nullptr);
                const std::vector<T> J_host = J.download(), dJ_host = dJ.download();
                std::vector<T> q_bar(expected_q_bar.size());
                articulus::cuda::detail::check(
                    cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                        q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
                    "download");
                for (std::size_t i = 0; i < entries; ++i) {
                    expect_near(J_host[i], want_J[i], tolerance_of<T>(), "device body Jacobian");
                    expect_near(dJ_host[i], want_dJ[i], tolerance_of<T>(), "device body tangent");
                }
                for (std::size_t i = 0; i < q_bar.size(); ++i) {
                    expect_near(
                        q_bar[i], expected_q_bar[i], tolerance_of<T>(), "device body cotangent");
                }
            };
            check(bar, expected_J, expected_dJ);
        }
    }

    template <class T> void test_multi_body_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::vector<int> bodies { model.num_bodies() - 1, model.num_bodies() / 2, 0 };
        const std::size_t count = bodies.size();
        const std::size_t robot_stride = count * nv * 6;
        const std::size_t entries = robot_stride * batch_size;
        const Inputs<T> in(model, batch_size, 3);
        std::vector<T> bar(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            bar[i] = T(0.1) * T(i % 13) - T(0.5);
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        articulus::Workspace<T> scalar(model);
        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            std::vector<T> expected_J(entries), expected_dJ(entries),
                expected_q_bar(nv * batch_size);
            for (int robot = 0; robot < batch_size; ++robot) {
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
            const std::vector<T> ones(entries, T(1));
            DeviceArray<T> J(ones), dJ(ones), device_bar(bar);
            articulus::cuda::body_jacobian_jvp(
                device_model, batch, bodies, J.data, dJ.data, reference, nullptr);
            articulus::cuda::body_jacobian_vjp(
                device_model, batch, bodies, device_bar.data, reference, nullptr);
            const std::vector<T> J_host = J.download(), dJ_host = dJ.download();
            std::vector<T> q_bar(expected_q_bar.size());
            articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                               q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
                "download");
            for (std::size_t i = 0; i < entries; ++i) {
                expect_near(
                    J_host[i], expected_J[i], tolerance_of<T>(), "device multi-body Jacobian");
                expect_near(
                    dJ_host[i], expected_dJ[i], tolerance_of<T>(), "device multi-body tangent");
            }
            for (std::size_t i = 0; i < q_bar.size(); ++i) {
                expect_near(
                    q_bar[i], expected_q_bar[i], tolerance_of<T>(), "device multi-body cotangent");
            }

            // Empty body list.
            const std::vector<int> empty;
            articulus::cuda::body_jacobian_jvp(device_model, batch, empty, static_cast<T*>(nullptr),
                static_cast<T*>(nullptr), reference, nullptr);
            articulus::cuda::body_jacobian_vjp(
                device_model, batch, empty, static_cast<const T*>(nullptr), reference, nullptr);
            articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                               q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
                "download empty");
            for (std::size_t i = 0; i < q_bar.size(); ++i) {
                expect_near(q_bar[i], T(0), tolerance_of<T>(), "empty device multi-body VJP");
            }
        }
    }

    template <class T> void test_invalid_frame()
    {
        const articulus::Model<T> model = with_frames(models::branching_tree<T>());
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 2);
        DeviceArray<T> pose(24);
        const std::vector<int> bad { model.num_frames() };
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::cuda::frame_kinematics(device_model, batch, bad, pose.data,
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr), nullptr);
            },
            "frame out of range");
    }

} // namespace

articulus_test::TestCases cuda_frame_kinematics_cases()
{
    return {
        { "matches_scalar<double>",
            [] { test_matches_scalar<double>(models::branching_tree<double>()); } },
        { "matches_scalar<float>",
            [] { test_matches_scalar<float>(models::branching_tree<float>()); } },
        { "matches_scalar_mimic<double>",
            [] { test_matches_scalar<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "matches_scalar_mimic_floating<double>",
            [] { test_matches_scalar<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "frame_acceleration_derivatives<double>",
            [] {
                const auto model = with_frames(models::branching_tree<double>());
                constexpr int batch_size = 13;
                const std::vector<int> frames { model.num_frames() - 1, model.num_frames() - 2 };
                const int fc = static_cast<int>(frames.size()), nv = model.nv(), nq = model.nq();
                const Inputs<double> in(model, batch_size, fc);
                articulus::cuda::DeviceModel<double> device(model);
                articulus::cuda::Batch<double> batch(device, batch_size);
                articulus::BatchState<double> state(model, batch_size);
                state.q = in.q;
                state.v = in.v;
                state.a = in.a;
                batch.upload_state(state);
                articulus::Workspace<double> ws(model);
                const std::size_t per_robot = static_cast<std::size_t>(fc) * nv * 6;
                for (const auto ref : { articulus::ReferenceFrame::Local,
                         articulus::ReferenceFrame::LocalWorldAligned,
                         articulus::ReferenceFrame::World }) {
                    DeviceArray<double> d_acc(batch_size * fc * 6),
                        d_dq(batch_size * per_robot), d_dv(batch_size * per_robot),
                        d_da(batch_size * per_robot);
                    articulus::cuda::frame_acceleration_derivatives(device, batch, frames,
                        d_dq.data, d_dv.data, d_da.data, d_acc.data, ref, nullptr);
                    std::vector<double> r_acc(batch_size * fc * 6), r_dq(batch_size * per_robot),
                        r_dv(batch_size * per_robot), r_da(batch_size * per_robot);
                    for (int r = 0; r < batch_size; ++r) {
                        articulus::frame_acceleration_derivatives(model, ws, in.q.data() + r * nq,
                            in.v.data() + r * nv, in.a.data() + r * nv, frames.data(), fc,
                            r_dq.data() + r * per_robot, r_dv.data() + r * per_robot,
                            r_da.data() + r * per_robot, r_acc.data() + r * fc * 6, ref);
                    }
                    expect_all_near_relative(
                        d_acc.download(), r_acc, 1e-10, "cuda frame_acceleration_derivatives acc");
                    expect_all_near_relative(
                        d_dq.download(), r_dq, 1e-10, "cuda frame_acceleration_derivatives da_dq");
                    expect_all_near_relative(
                        d_dv.download(), r_dv, 1e-10, "cuda frame_acceleration_derivatives da_dv");
                    expect_all_near_relative(
                        d_da.download(), r_da, 1e-10, "cuda frame_acceleration_derivatives da_da");
                }
            } },
        { "frame_jacobian<double>",
            [] { test_frame_jacobian<double>(models::branching_tree<double>()); } },
        { "frame_jacobian_mimic<double>",
            [] { test_frame_jacobian<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "frame_jacobian_mimic_floating<double>",
            [] { test_frame_jacobian<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "body_jacobian<double>",
            [] { test_body_jacobian<double>(models::branching_tree<double>()); } },
        { "body_jacobian_mimic<double>",
            [] { test_body_jacobian<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "body_jacobian_mimic_floating<double>",
            [] { test_body_jacobian<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "multi_body_jacobian<double>",
            [] { test_multi_body_jacobian<double>(models::branching_tree<double>()); } },
        { "multi_body_jacobian<float>",
            [] { test_multi_body_jacobian<float>(models::branching_tree<float>()); } },
        { "multi_body_jacobian_mimic<double>",
            [] { test_multi_body_jacobian<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "multi_body_jacobian_mimic_floating<double>",
            [] { test_multi_body_jacobian<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "invalid_frame<double>", [] { test_invalid_frame<double>(); } },
    };
}
