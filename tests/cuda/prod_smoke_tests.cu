#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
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

    template <class T> void test_production_cuda_smoke()
    {
        const auto model = articulus_test::make_all_joints_model<T>();
        constexpr int B = 5;
        const int nq = model.nq();
        const int nv = model.nv();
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

        // Scalar CPU reference for env 0
        articulus::Workspace<T> ws(model);
        std::vector<T> ref_M(static_cast<std::size_t>(nv) * nv);
        std::vector<T> ref_Minv(static_cast<std::size_t>(nv) * nv);
        std::vector<T> ref_tau(static_cast<std::size_t>(nv));
        articulus::crba(model, ws, state.q_of(0), ref_M.data());
        articulus::inverse_mass_matrix(model, ws, state.q_of(0), ref_Minv.data());
        articulus::rnea(model, ws, state.q_of(0), state.v_of(0), state.a_of(0), ref_tau.data());

        cu::DeviceModel<T> device_model(model);

        // Exercise all 3 regimes on the production library + empty std::vector downloads (C1)
        for (const auto regime : { cu::LaunchConfig::Regime::thread,
                 cu::LaunchConfig::Regime::warp, cu::LaunchConfig::Regime::block }) {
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
                [&] { batch.upload_dq(short_vec); },
                "prod CUDA upload_dq accepts short vector");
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
            articulus_test::expect(
                body_poses.size() == static_cast<std::size_t>(B) * model.num_bodies(),
                "prod CUDA download_body_poses size");
            articulus_test::expect(
                frame_poses.size() == static_cast<std::size_t>(B) * model.num_frames(),
                "prod CUDA download_frame_poses size");

            cu::crba(device_model, batch);
            std::vector<T> M;
            batch.download_mass_matrix(M);
            articulus_test::expect(M.size() == static_cast<std::size_t>(B) * nv * nv,
                "prod CUDA download_mass_matrix size");
            for (int i = 0; i < nv * nv; ++i) {
                articulus_test::expect_near(M[i], ref_M[i], tol, "prod CUDA CRBA parity");
            }

            cu::inverse_mass_matrix(device_model, batch);
            std::vector<T> Minv;
            batch.download_inverse_mass_matrix(Minv);
            articulus_test::expect(Minv.size() == static_cast<std::size_t>(B) * nv * nv,
                "prod CUDA download_inverse_mass_matrix size");
            for (int i = 0; i < nv * nv; ++i) {
                articulus_test::expect_near(Minv[i], ref_Minv[i], tol, "prod CUDA Minv parity");
            }

            cu::rnea(device_model, batch);
            std::vector<T> tau(static_cast<std::size_t>(B) * nv);
            batch.download_tau(tau.data());
            for (int i = 0; i < nv; ++i) {
                articulus_test::expect_near(tau[i], ref_tau[i], tol, "prod CUDA RNEA parity");
            }

            cu::center_of_mass_jacobian(device_model, batch);
            std::vector<T> jcom;
            batch.download_center_of_mass_jacobian(jcom);
            articulus_test::expect(jcom.size() == static_cast<std::size_t>(B) * 3 * nv,
                "prod CUDA download_center_of_mass_jacobian size");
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
            for (int i = 0; i < nv; ++i) {
                articulus_test::expect_near(
                    tau[i], ref_tau[i], tol, "prod CUDA cooperative_batch_limit=1 RNEA");
            }

            // Flip on the fly to cooperative BlockPerItem with custom block_threads
            cfg.regime = cu::LaunchConfig::Regime::block;
            cfg.cooperative_batch_limit = 4096;
            cfg.cooperative_block_threads = 128;
            batch.set_launch_config(cfg);
            cu::rnea(device_model, batch);
            batch.download_tau(tau.data());
            for (int i = 0; i < nv; ++i) {
                articulus_test::expect_near(
                    tau[i], ref_tau[i], tol, "prod CUDA cooperative_block_threads=128 RNEA");
            }

            // Process-wide DefaultRegimeConfig round-trip + automatic Batch pickup
            cu::DefaultRegimeConfig global_cfg;
            global_cfg.regime = cu::LaunchConfig::Regime::warp;
            global_cfg.cooperative_batch_limit = 256;
            global_cfg.cooperative_block_threads = 96;
            cu::set_default_regime_config(global_cfg);
            const auto got = cu::default_regime_config();
            articulus_test::expect(got.regime == cu::LaunchConfig::Regime::warp
                    && got.cooperative_batch_limit == 256 && got.cooperative_block_threads == 96,
                "default_regime_config round-trip");

            cu::Batch<T> auto_batch(device_model, B, cu::LaunchConfig::automatic_config());
            auto_batch.upload_state(state);
            auto_batch.upload_tau(state);
            cu::rnea(device_model, auto_batch);
            auto_batch.download_tau(tau.data());
            for (int i = 0; i < nv; ++i) {
                articulus_test::expect_near(
                    tau[i], ref_tau[i], tol, "prod CUDA global DefaultRegimeConfig RNEA");
            }
            cu::reset_default_regime_config();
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
