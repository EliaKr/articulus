#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

// Production CUDA library smoke test: links against `articulus::cuda` directly
// (built with ARTICULUS_ENABLE_RUNTIME_VALIDATION=0) to exercise the exact
// unchecked paths shipped to users, including C1 std::vector download resizing,
// unconditional std::vector upload size validation, and multi-regime parity.
namespace
{
    namespace cu = articulus::cuda;

    struct DefaultRegimeConfigGuard
    {
        explicit DefaultRegimeConfigGuard(const cu::DefaultRegimeConfig& config)
        {
            cu::set_default_regime_config(config);
        }

        DefaultRegimeConfigGuard(const DefaultRegimeConfigGuard&) = delete;
        DefaultRegimeConfigGuard& operator=(const DefaultRegimeConfigGuard&) = delete;

        ~DefaultRegimeConfigGuard() { cu::reset_default_regime_config(); }
    };

    template <class T>
    void verify_poses_near(const std::vector<articulus::SE3<T>>& actual,
        const std::vector<articulus::SE3<T>>& expected, T tol, const std::string& label)
    {
        articulus_test::expect(actual.size() == expected.size(), label + ": size mismatch");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            articulus_test::expect_pose_near(
                actual[i], expected[i], tol, label + "[" + std::to_string(i) + "]");
        }
    }

    template <class T> void test_production_cuda_smoke()
    {
        const auto model = articulus_test::make_all_joints_model<T>();
        constexpr int B = 5;
        const int nq = model.nq();
        const int nv = model.nv();
        const int nb = model.num_bodies();
        const int nf = model.num_frames();
        const T tol = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);

        articulus::BatchState<T> state(model, B);
        std::vector<T> q0(static_cast<std::size_t>(nq));
        std::vector<T> v_step(static_cast<std::size_t>(nv));
        articulus::neutral(model, q0.data());
        for (int env = 0; env < B; ++env) {
            const T s = T(env + 1) / T(B + 1);
            for (int k = 0; k < nv; ++k) {
                v_step[k] = T(0.15) * std::sin(T(k + 1) * T(0.37) + s);
            }
            articulus::integrate(model, q0.data(), v_step.data(), T(1), state.q_of(env));
            for (int k = 0; k < nv; ++k) {
                state.v_of(env)[k] = T(0.08) * std::cos(T(k + 1) * T(0.29) + s);
                state.a_of(env)[k] = T(0.06) * std::sin(T(k + 1) * T(0.41) - s);
                state.tau_of(env)[k] = T(0.12) * std::cos(T(k + 1) * T(0.23) + s);
            }
        }

        // Scalar CPU references for all B environments (robot-major layout).
        articulus::Workspace<T> ws(model);
        const std::size_t body_stride = static_cast<std::size_t>(nb);
        const std::size_t frame_stride = static_cast<std::size_t>(nf);
        const std::size_t mat_stride = static_cast<std::size_t>(nv) * nv;
        const std::size_t vec_stride = static_cast<std::size_t>(nv);
        const std::size_t jcom_stride = static_cast<std::size_t>(3) * nv;

        std::vector<articulus::SE3<T>> ref_body_poses(static_cast<std::size_t>(B) * body_stride);
        std::vector<articulus::SE3<T>> ref_frame_poses(static_cast<std::size_t>(B) * frame_stride);
        std::vector<T> ref_M(static_cast<std::size_t>(B) * mat_stride);
        std::vector<T> ref_Minv(static_cast<std::size_t>(B) * mat_stride);
        std::vector<T> ref_tau(static_cast<std::size_t>(B) * vec_stride);
        std::vector<T> ref_jcom(static_cast<std::size_t>(B) * jcom_stride);
        for (int env = 0; env < B; ++env) {
            const auto e = static_cast<std::size_t>(env);
            articulus::forward_kinematics(
                model, ws, state.q_of(env), ref_body_poses.data() + e * body_stride);
            articulus::update_frames(model, ws, ref_frame_poses.data() + e * frame_stride);
            articulus::crba(model, ws, state.q_of(env), ref_M.data() + e * mat_stride);
            articulus::inverse_mass_matrix(
                model, ws, state.q_of(env), ref_Minv.data() + e * mat_stride);
            articulus::rnea(model, ws, state.q_of(env), state.v_of(env), state.a_of(env),
                ref_tau.data() + e * vec_stride);
            articulus::center_of_mass_jacobian(
                model, ws, state.q_of(env), ref_jcom.data() + e * jcom_stride);
        }

        cu::DeviceModel<T> device_model(model);

        // Exercise all 3 regimes on the production library + empty std::vector downloads (C1)
        for (const auto regime : { cu::LaunchConfig::Regime::thread, cu::LaunchConfig::Regime::warp,
                 cu::LaunchConfig::Regime::block }) {
            cu::LaunchConfig cfg = cu::LaunchConfig::automatic_config();
            cfg.regime = regime;
            cu::Batch<T> batch(device_model, B, cfg);
            batch.upload_state(state);
            batch.upload_tau(state);

            // C1 upload safety: short std::vector must throw even with validation OFF
            std::vector<T> short_vec(1, T(0));
            articulus_test::expect_throws_as<std::invalid_argument>(
                [&] { batch.upload_external_forces(short_vec); },
                "prod CUDA upload_external_forces accepts short vector");
            articulus_test::expect_throws_as<std::invalid_argument>(
                [&] { batch.upload_dq(short_vec); }, "prod CUDA upload_dq accepts short vector");
            articulus_test::expect_throws_as<std::invalid_argument>(
                [&] { batch.upload_tau_bar(short_vec); },
                "prod CUDA upload_tau_bar accepts short vector");

            // C1 download safety: default-constructed empty std::vector must resize cleanly
            cu::forward_kinematics(device_model, batch);
            cu::update_frames(device_model, batch);
            std::vector<articulus::SE3<T>> body_poses;
            std::vector<articulus::SE3<T>> frame_poses;
            batch.download_body_poses(body_poses);
            batch.download_frame_poses(frame_poses);
            verify_poses_near(body_poses, ref_body_poses, tol, "prod CUDA body_poses parity");
            verify_poses_near(frame_poses, ref_frame_poses, tol, "prod CUDA frame_poses parity");

            cu::crba(device_model, batch);
            std::vector<T> M;
            batch.download_mass_matrix(M);
            articulus_test::verify_vector_near(M, ref_M, tol, "prod CUDA CRBA parity");

            cu::inverse_mass_matrix(device_model, batch);
            std::vector<T> Minv;
            batch.download_inverse_mass_matrix(Minv);
            articulus_test::verify_vector_near(Minv, ref_Minv, tol, "prod CUDA Minv parity");

            cu::rnea(device_model, batch);
            std::vector<T> tau(static_cast<std::size_t>(B) * nv);
            batch.download_tau(tau.data());
            articulus_test::verify_vector_near(tau, ref_tau, tol, "prod CUDA RNEA parity");

            cu::center_of_mass_jacobian(device_model, batch);
            std::vector<T> jcom;
            batch.download_center_of_mass_jacobian(jcom);
            articulus_test::verify_vector_near(
                jcom, ref_jcom, tol, "prod CUDA center_of_mass_jacobian parity");
        }

        // Exercise per-Batch LaunchConfig crossover/block-thread overrides and
        // process-wide DefaultRegimeConfig on the fly.
        {
            cu::LaunchConfig cfg = cu::LaunchConfig::automatic_config();
            cfg.cooperative_batch_limit = 1; // forces ThreadPerItem for B = 5
            cu::Batch<T> batch(device_model, B, cfg);
            batch.upload_state(state);
            batch.upload_tau(state);
            cu::rnea(device_model, batch);
            std::vector<T> tau(static_cast<std::size_t>(B) * nv);
            batch.download_tau(tau.data());
            articulus_test::verify_vector_near(
                tau, ref_tau, tol, "prod CUDA cooperative_batch_limit=1 RNEA");

            // Flip on the fly to cooperative BlockPerItem with custom block_threads
            cfg.regime = cu::LaunchConfig::Regime::block;
            cfg.cooperative_batch_limit = 4096;
            cfg.cooperative_block_threads = 128;
            batch.set_launch_config(cfg);
            cu::rnea(device_model, batch);
            batch.download_tau(tau.data());
            articulus_test::verify_vector_near(
                tau, ref_tau, tol, "prod CUDA cooperative_block_threads=128 RNEA");

            // Process-wide DefaultRegimeConfig round-trip + automatic Batch pickup
            {
                cu::DefaultRegimeConfig global_cfg;
                global_cfg.regime = cu::LaunchConfig::Regime::warp;
                global_cfg.cooperative_batch_limit = 256;
                global_cfg.cooperative_block_threads = 96;
                const DefaultRegimeConfigGuard guard(global_cfg);
                const auto got = cu::default_regime_config();
                articulus_test::expect(got.regime == cu::LaunchConfig::Regime::warp
                        && got.cooperative_batch_limit == 256
                        && got.cooperative_block_threads == 96,
                    "default_regime_config round-trip");

                cu::Batch<T> auto_batch(device_model, B, cu::LaunchConfig::automatic_config());
                auto_batch.upload_state(state);
                auto_batch.upload_tau(state);
                cu::rnea(device_model, auto_batch);
                auto_batch.download_tau(tau.data());
                articulus_test::verify_vector_near(
                    tau, ref_tau, tol, "prod CUDA global DefaultRegimeConfig RNEA");
            }
            const auto reset_got = cu::default_regime_config();
            articulus_test::expect(reset_got.regime == cu::LaunchConfig::Regime::automatic
                    && reset_got.cooperative_batch_limit == 0
                    && reset_got.cooperative_block_threads == 0,
                "reset_default_regime_config");
        }
    }

    articulus_test::TestCases prod_cases()
    {
        return {
            { "all_joints<float>", [] { test_production_cuda_smoke<float>(); } },
            { "all_joints<double>", [] { test_production_cuda_smoke<double>(); } },
        };
    }
} // namespace

int main(int argc, char** argv)
{
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count <= 0) {
        std::cout << "articulus CUDA prod smoke tests: skipped (no CUDA device)\n";
        return 77;
    }

    return articulus_test::run_tests(
        "articulus CUDA prod smoke tests", { { "prod_smoke", &prod_cases } }, argc, argv);
}
