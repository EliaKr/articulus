#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/cuda.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/parity/frame_kinematics.hpp"
#include "../support/test_runner.hpp"

namespace
{
    using namespace articulus_test;
    using namespace articulus_test::frame_kinematics_cases;
    using namespace articulus_test::parity;

    template <class T> T tolerance_of() { return std::is_same_v<T, float> ? T(5e-3) : T(1e-9); }

    template <class T> void download_q_bar(articulus::cuda::Batch<T>& batch, std::vector<T>& q_bar)
    {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "synchronize");
        articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                           q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
    }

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
        const Inputs<T> in(model, batch_size, 1);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        run_frame_jacobian_parity(
            model, in, batch_size, tolerance_of<T>(), "device",
            [&](int frame, const std::vector<T>& bar, std::vector<T>& J_host,
                std::vector<T>& dJ_host, std::vector<T>& q_bar) {
                const std::vector<T> zeros(J_host.size(), T(0));
                DeviceArray<T> J(zeros), dJ(zeros), device_bar(bar);
                articulus::cuda::frame_jacobian_jvp(
                    device_model, batch, frame, J.data, dJ.data, nullptr);
                articulus::cuda::frame_jacobian_vjp(
                    device_model, batch, frame, device_bar.data, nullptr);
                J_host = J.download();
                dJ_host = dJ.download();
                download_q_bar(batch, q_bar);
            },
            [&](int frame, articulus::ReferenceFrame reference, std::vector<T>& J_host,
                std::vector<T>& dJ_host) {
                const std::vector<T> zeros(J_host.size(), T(0));
                DeviceArray<T> J(zeros), dJ(zeros);
                articulus::cuda::frame_jacobian_jvp(
                    device_model, batch, frame, J.data, dJ.data, reference, nullptr);
                J_host = J.download();
                dJ_host = dJ.download();
            });
    }

    // Two bodies on one batch in turn, since the batch keeps the last body's support, and a frame
    // of the first between them, whose index must not read as the body's.
    template <class T> void test_body_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const Inputs<T> in(model, batch_size, 1);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        run_body_jacobian_parity(model, in, batch_size, tolerance_of<T>(), "device",
            [&](int body, const std::vector<T>& bar, std::vector<T>& J_host,
                std::vector<T>& dJ_host, std::vector<T>& q_bar) {
                const std::vector<T> zeros(J_host.size(), T(0));
                DeviceArray<T> J(zeros), dJ(zeros), frame_J(zeros), device_bar(bar);
                articulus::cuda::frame_jacobian_jvp(device_model, batch, model.num_frames() - 1,
                    frame_J.data, static_cast<T*>(nullptr), nullptr);
                articulus::cuda::body_jacobian_jvp(
                    device_model, batch, body, J.data, dJ.data, nullptr);
                articulus::cuda::body_jacobian_vjp(
                    device_model, batch, body, device_bar.data, nullptr);
                J_host = J.download();
                dJ_host = dJ.download();
                download_q_bar(batch, q_bar);
            });
    }

    template <class T> void test_multi_body_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const Inputs<T> in(model, batch_size, 3);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        run_multi_body_jacobian_parity(
            model, in, batch_size, tolerance_of<T>(), "device",
            [&](const std::vector<int>& bodies, const std::vector<T>& bar,
                articulus::ReferenceFrame reference, std::vector<T>& J_host,
                std::vector<T>& dJ_host, std::vector<T>& q_bar) {
                const std::vector<T> ones(J_host.size(), T(1));
                DeviceArray<T> J(ones), dJ(ones), device_bar(bar);
                articulus::cuda::body_jacobian_jvp(
                    device_model, batch, bodies, J.data, dJ.data, reference, nullptr);
                articulus::cuda::body_jacobian_vjp(
                    device_model, batch, bodies, device_bar.data, reference, nullptr);
                J_host = J.download();
                dJ_host = dJ.download();
                download_q_bar(batch, q_bar);
            },
            [&](articulus::ReferenceFrame reference, std::vector<T>& empty_q_bar) {
                const std::vector<int> empty;
                articulus::cuda::body_jacobian_jvp(device_model, batch, empty,
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr), reference, nullptr);
                articulus::cuda::body_jacobian_vjp(
                    device_model, batch, empty, static_cast<const T*>(nullptr), reference, nullptr);
                download_q_bar(batch, empty_q_bar);
            });
    }

    template <class T> void test_frame_acceleration_derivatives()
    {
        const auto model = with_frames(models::branching_tree<T>());
        constexpr int batch_size = 13;
        articulus::cuda::DeviceModel<T> device(model);
        articulus::cuda::Batch<T> batch(device, batch_size);
        run_frame_accel_derivatives_parity(model, batch_size, 1e-10, "cuda",
            [&](const Inputs<T>& in, const std::vector<int>& frames, articulus::ReferenceFrame ref,
                std::vector<T>& acc, std::vector<T>& da_dq, std::vector<T>& da_dv,
                std::vector<T>& da_da) {
                articulus::BatchState<T> state(model, batch_size);
                state.q = in.q;
                state.v = in.v;
                state.a = in.a;
                batch.upload_state(state);
                DeviceArray<T> d_acc(acc.size()), d_dq(da_dq.size()), d_dv(da_dv.size()),
                    d_da(da_da.size());
                articulus::cuda::frame_acceleration_derivatives(device, batch, frames, d_dq.data,
                    d_dv.data, d_da.data, d_acc.data, ref, nullptr);
                acc = d_acc.download();
                da_dq = d_dq.download();
                da_dv = d_dv.download();
                da_da = d_da.download();
            });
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
            [] { test_frame_acceleration_derivatives<double>(); } },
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
