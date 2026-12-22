#include <articulus/cuda.hpp>

#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/center_of_mass_jvp.hpp>
#include <articulus/algorithm/center_of_mass_vjp.hpp>

#include <cuda_runtime_api.h>

#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_batch_state.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/frame_kinematics_cases.hpp"
#include "../support/models.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

    void sync()
    {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA center-of-mass sync");
    }

    // The CUDA center of mass, its Jacobian and their time derivatives against the scalar
    // routines, robot by robot (random tree, fixed or floating base, with or without mimic
    // joints; the CUDA kernels test for mimic joints at run time).
    template <class T>
    void check_parity(const articulus::Model<T>& model, unsigned seed, const std::string& name)
    {
        const int batch_size = 37;
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);
        articulus_test::CudaBatchState<T> data(model, batch_size, seed);

        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        batch.upload_state(data.state);

        // Position first, then velocity (reusing the cached poses), then acceleration.
        std::vector<T> com(static_cast<std::size_t>(3) * batch_size), vcom(com), acom(com);
        articulus::cuda::center_of_mass(device_model, batch);
        sync();
        batch.download_center_of_mass(com);
        articulus::cuda::center_of_mass_velocity(device_model, batch);
        sync();
        batch.download_center_of_mass_velocity(vcom);
        articulus::cuda::center_of_mass_acceleration(device_model, batch);
        sync();
        batch.download_center_of_mass_acceleration(acom);
        // The earlier results are still valid: the state did not change.
        std::vector<T> com_again(com.size());
        batch.download_center_of_mass(com_again);

        std::vector<T> jacobian(static_cast<std::size_t>(3) * nv * batch_size),
            derivative(jacobian);
        articulus::cuda::center_of_mass_jacobian(device_model, batch);
        articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
        sync();
        batch.download_center_of_mass_jacobian(jacobian);
        batch.download_center_of_mass_jacobian_time_derivative(derivative);

        // The joint-rate cache gives the same COM Jacobian derivative.
        articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
        articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
        sync();
        std::vector<T> derivative_rates(derivative.size());
        batch.download_center_of_mass_jacobian_time_derivative(derivative_rates);
        for (std::size_t i = 0; i < derivative.size(); ++i) {
            expect_near(derivative_rates[i], derivative[i], tolerance,
                name + " rate-cached COM Jacobian derivative");
        }

        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            const auto r = static_cast<std::size_t>(robot);
            articulus::Vec3<T> c, vc, ac;
            articulus::center_of_mass(
                model, scalar, data.q[r].data(), data.v[r].data(), data.a[r].data(), &c, &vc, &ac);
            const std::string label = name + " robot " + std::to_string(robot);
            for (int i = 0; i < 3; ++i) {
                const std::size_t at = static_cast<std::size_t>(robot) * 3 + i;
                expect_near(com[at], c[i], tolerance, label + " COM");
                expect_near(com_again[at], c[i], tolerance, label + " COM after velocity");
                expect_near(vcom[at], vc[i], tolerance, label + " COM velocity");
                expect_near(acom[at], ac[i], tolerance, label + " COM acceleration");
            }
            std::vector<T> j(static_cast<std::size_t>(3) * nv), dj(j.size());
            articulus::center_of_mass_jacobian(model, scalar, data.q[r].data(), j.data());
            articulus::center_of_mass_jacobian_time_derivative(
                model, scalar, data.q[r].data(), data.v[r].data(), dj.data());
            for (std::size_t entry = 0; entry < j.size(); ++entry) {
                const std::size_t at = robot * j.size() + entry;
                expect_near(jacobian[at], j[entry], tolerance, label + " COM Jacobian");
                expect_near(
                    derivative[at], dj[entry], tolerance, label + " COM Jacobian derivative");
            }
        }
    }

    using articulus_test::DeviceArray;
    using articulus_test::frame_kinematics_cases::Inputs;
    namespace cuda_mimic = articulus_test::cuda_mimic;
    namespace models = articulus_test::models;

    template <class T> T tolerance_of() { return std::is_same_v<T, float> ? T(5e-3) : T(1e-9); }

    template <class T> void test_center_of_mass_vjp(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const Inputs<T> in(model, batch_size, 1);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> com_bar(3 * static_cast<std::size_t>(batch_size)), expected(nv * batch_size);
        for (std::size_t i = 0; i < com_bar.size(); ++i) {
            com_bar[i] = T(0.2) + T(0.1) * T(i % 7);
        }
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), bar(3), out(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
            }
            for (int i = 0; i < 3; ++i) {
                bar[static_cast<std::size_t>(i)] = com_bar[static_cast<std::size_t>(robot) * 3 + i];
            }
            articulus::center_of_mass_vjp(model, scalar, q.data(), bar.data(), out.data());
            for (std::size_t i = 0; i < nv; ++i) {
                expected[robot * nv + i] = out[i];
            }
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        DeviceArray<T> device_bar(com_bar);
        articulus::cuda::center_of_mass_vjp(device_model, batch, device_bar.data, nullptr);
        std::vector<T> q_bar(expected.size());
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "synchronize");
        articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                           q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(q_bar[i], expected[i], tolerance_of<T>(), "center of mass VJP");
        }
    }

    template <class T> void test_center_of_mass_jacobian(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 3 * batch_size;
        const Inputs<T> in(model, batch_size, 1);
        std::vector<T> bar(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        std::vector<T> expected_J(entries), expected_dJ(entries), expected_q_bar(nv * batch_size);
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 3),
                J(nv * 3), dJ(nv * 3), q_bar(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[robot * nv + i];
            }
            for (std::size_t i = 0; i < nv * 3; ++i) {
                one_bar[i] = bar[robot * nv * 3 + i];
            }
            articulus::center_of_mass_jacobian_jvp(
                model, scalar, q.data(), dq.data(), J.data(), dJ.data());
            articulus::center_of_mass_jacobian_vjp(
                model, scalar, q.data(), one_bar.data(), q_bar.data());
            for (std::size_t i = 0; i < nv * 3; ++i) {
                expected_J[robot * nv * 3 + i] = J[i];
                expected_dJ[robot * nv * 3 + i] = dJ[i];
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
        const auto check = [&](const std::vector<T>& device_seed, const std::vector<T>& want_J,
                               const std::vector<T>& want_dJ, const std::vector<T>& want_q_bar) {
            const std::vector<T> zeros(entries, T(0));
            DeviceArray<T> J(zeros), dJ(zeros), device_bar(device_seed);
            articulus::cuda::center_of_mass_jacobian_jvp(
                device_model, batch, J.data, dJ.data, nullptr);
            articulus::cuda::center_of_mass_jacobian_vjp(
                device_model, batch, device_bar.data, nullptr);
            const std::vector<T> J_host = J.download(), dJ_host = dJ.download();
            std::vector<T> q_bar(want_q_bar.size());
            articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                               q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
                "download");
            for (std::size_t i = 0; i < entries; ++i) {
                expect_near(J_host[i], want_J[i], tolerance_of<T>(), "device COM Jacobian");
                expect_near(dJ_host[i], want_dJ[i], tolerance_of<T>(), "device COM tangent");
            }
            for (std::size_t i = 0; i < q_bar.size(); ++i) {
                expect_near(q_bar[i], want_q_bar[i], tolerance_of<T>(), "device COM cotangent");
            }
        };
        check(bar, expected_J, expected_dJ, expected_q_bar);
    }

} // namespace

// One case per random tree and precision: fixed/floating base, free/mimic-constrained.
articulus_test::TestCases cuda_center_of_mass_cases()
{
    articulus_test::TestCases cases;
    for (const bool floating : { false, true }) {
        for (unsigned seed = 1; seed <= 4; ++seed) {
            for (const bool constrained : { false, true }) {
                const std::string name = std::string(floating ? "floating " : "fixed ")
                    + (constrained ? "mimic " : "free ") + std::to_string(seed);
                const auto model = [floating, seed, constrained] {
                    const auto tree = articulus_test::random_tree::make_random_tree(
                        50 * seed + (floating ? 3 : 0), floating, 8);
                    return articulus_test::random_tree::build_random(tree, constrained);
                };
                cases.push_back({ "parity<double>[" + name + "]",
                    [=] { check_parity<double>(model(), seed, "CUDA " + name + " double"); } });
                cases.push_back({ "parity<float>[" + name + "]", [=] {
                                     check_parity<float>(
                                         model().cast<float>(), seed, "CUDA " + name + " float");
                                 } });
            }
        }
    }
    cases.push_back({ "center_of_mass_jacobian<double>",
        [] { test_center_of_mass_jacobian<double>(models::branching_tree<double>()); } });
    cases.push_back({ "center_of_mass_massive_root<double>", [] {
                         const auto model
                             = models::with_massive_root(models::branching_tree<double>());
                         test_center_of_mass_jacobian<double>(model);
                         test_center_of_mass_vjp<double>(model);
                     } });
    cases.push_back({ "center_of_mass_jacobian_mimic<double>", [] {
                         test_center_of_mass_jacobian<double>(
                             cuda_mimic::make_mimic_model<double>(false));
                     } });
    cases.push_back({ "center_of_mass_jacobian_mimic_floating<double>",
        [] { test_center_of_mass_jacobian<double>(cuda_mimic::make_mimic_model<double>(true)); } });
    cases.push_back({ "center_of_mass_vjp<double>",
        [] { test_center_of_mass_vjp<double>(models::branching_tree<double>()); } });
    cases.push_back({ "center_of_mass_vjp_mimic<double>",
        [] { test_center_of_mass_vjp<double>(cuda_mimic::make_mimic_model<double>(false)); } });
    cases.push_back({ "center_of_mass_vel_acc_vjp<double>", [] {
                         const auto model = models::floating_hinge<double>();
                         constexpr int batch_size = 13;
                         const int nq = model.nq(), nv = model.nv();
                         const Inputs<double> in(model, batch_size, 1);
                         std::vector<double> com_bar(batch_size * 3), vel_bar(batch_size * 3),
                             acc_bar(batch_size * 3);
                         for (int i = 0; i < batch_size * 3; ++i) {
                             com_bar[i] = 0.2 * static_cast<double>((i % 7) - 3);
                             vel_bar[i] = -0.15 * static_cast<double>((i % 5) - 2);
                             acc_bar[i] = 0.25 * static_cast<double>((i % 9) - 4);
                         }
                         articulus::cuda::DeviceModel<double> device(model);
                         articulus::cuda::Batch<double> batch(device, batch_size);
                         articulus::BatchState<double> state(model, batch_size);
                         state.q = in.q;
                         state.v = in.v;
                         state.a = in.a;
                         batch.upload_state(state);
                         DeviceArray<double> d_cb(com_bar), d_vb(vel_bar), d_ab(acc_bar);
                         const std::size_t n = static_cast<std::size_t>(batch_size) * nv;
                         std::vector<double> q_bar(n), v_bar(n), a_bar(n);
                         std::vector<double> r_qb(n), r_vb(n), r_ab(n);
                         articulus::Workspace<double> ws(model);
                         articulus::VjpWorkspace<double> vjp_ws(model);

                         // center_of_mass_velocity_vjp
                         articulus::cuda::center_of_mass_velocity_vjp(
                             device, batch, d_cb.data, d_vb.data, nullptr);
                         articulus::cuda::detail::check(cudaDeviceSynchronize(), "sync com vel vjp");
                         articulus::cuda::detail::check(
                             cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                 n * sizeof(double), cudaMemcpyDeviceToHost),
                             "dl q_bar");
                         articulus::cuda::detail::check(
                             cudaMemcpy(v_bar.data(), batch.rnea_vjp_v_bar_device(),
                                 n * sizeof(double), cudaMemcpyDeviceToHost),
                             "dl v_bar");
                         for (int r = 0; r < batch_size; ++r) {
                             articulus::center_of_mass_vjp(model, ws, in.q.data() + r * nq,
                                 in.v.data() + r * nv, com_bar.data() + r * 3,
                                 vel_bar.data() + r * 3, r_qb.data() + r * nv,
                                 r_vb.data() + r * nv);
                         }
                         articulus_test::expect_all_near_relative(
                             q_bar, r_qb, 1e-10, "cuda center_of_mass_velocity_vjp q_bar");
                         articulus_test::expect_all_near_relative(
                             v_bar, r_vb, 1e-10, "cuda center_of_mass_velocity_vjp v_bar");

                         // center_of_mass_acceleration_vjp
                         articulus::cuda::center_of_mass_acceleration_vjp(
                             device, batch, d_cb.data, d_vb.data, d_ab.data, nullptr);
                         articulus::cuda::detail::check(cudaDeviceSynchronize(), "sync com acc vjp");
                         articulus::cuda::detail::check(
                             cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                 n * sizeof(double), cudaMemcpyDeviceToHost),
                             "dl q_bar");
                         articulus::cuda::detail::check(
                             cudaMemcpy(v_bar.data(), batch.rnea_vjp_v_bar_device(),
                                 n * sizeof(double), cudaMemcpyDeviceToHost),
                             "dl v_bar");
                         articulus::cuda::detail::check(
                             cudaMemcpy(a_bar.data(), batch.rnea_vjp_a_bar_device(),
                                 n * sizeof(double), cudaMemcpyDeviceToHost),
                             "dl a_bar");
                         for (int r = 0; r < batch_size; ++r) {
                             articulus::center_of_mass_vjp(model, ws, vjp_ws, in.q.data() + r * nq,
                                 in.v.data() + r * nv, in.a.data() + r * nv, com_bar.data() + r * 3,
                                 vel_bar.data() + r * 3, acc_bar.data() + r * 3,
                                 r_qb.data() + r * nv, r_vb.data() + r * nv, r_ab.data() + r * nv);
                         }
                         articulus_test::expect_all_near_relative(
                             q_bar, r_qb, 1e-10, "cuda center_of_mass_acceleration_vjp q_bar");
                         articulus_test::expect_all_near_relative(
                             v_bar, r_vb, 1e-10, "cuda center_of_mass_acceleration_vjp v_bar");
                         articulus_test::expect_all_near_relative(
                             a_bar, r_ab, 1e-10, "cuda center_of_mass_acceleration_vjp a_bar");
                     } });
    return cases;
}
