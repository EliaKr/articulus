#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/cuda/detail/aba_factors.hpp>
#include <articulus/algorithm/cuda/detail/centroidal_center.hpp>
#include <articulus/algorithm/cuda/detail/rnea_state.hpp>
#include <articulus/algorithm/cuda/detail/step_factors.hpp>
#include <articulus/algorithm/cuda/kept_factors.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect;
using articulus_test::expect_near;

namespace
{

} // namespace

// The scalar backend is the oracle; this isolates the device kernels' context, indexing
// and Batch layout. aba_vjp()/rnea_vjp() legitimately share a_data()/tau_data() with the
// primal algorithms (see articulus::cuda::aba_vjp's docs): run aba_vjp() first, download
// its results, re-upload the original (q, v, a, tau), then run rnea_vjp(). batch_size is
// not a multiple of a block size, to exercise a partial trailing block.
template <class T> void test_cuda_vjp_match_scalar()
{
    const articulus::Model<T> model = articulus_test::models::branching_tree<T>();
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();

    articulus::BatchState<T> state(model, batch_size);
    articulus::Workspace<T> workspace(model);
    articulus::VjpWorkspace<T> vjp(model);
    std::vector<T> tau_bar(static_cast<std::size_t>(nv) * batch_size), a_bar(tau_bar);
    std::vector<T> e_tau(tau_bar), e_q_bar(tau_bar), e_v_bar(tau_bar), e_a_bar(tau_bar),
        e_a(tau_bar), e_tau_bar_out(tau_bar), e_q_bar2(tau_bar), e_v_bar2(tau_bar);

    for (int environment = 0; environment < batch_size; ++environment) {
        const T scale = T(environment % 9 + 1);
        std::vector<T> q(static_cast<std::size_t>(nq));
        articulus::neutral(model, q.data());
        const auto ball_rotation
            = articulus::Quaternion<T>::exp({ T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
        const auto free_rotation
            = articulus::Quaternion<T>::exp({ T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
        q[0] = T(0.1) * scale;
        q[1] = ball_rotation.w;
        q[2] = ball_rotation.x;
        q[3] = ball_rotation.y;
        q[4] = ball_rotation.z;
        q[5] = free_rotation.w;
        q[6] = free_rotation.x;
        q[7] = free_rotation.y;
        q[8] = free_rotation.z;
        q[9] = T(0.03) * scale;
        q[10] = T(-0.02) * scale;
        q[11] = T(0.01) * scale;
        q[12] = T(-0.2) * scale;
        q[13] = T(0.15) * scale;
        std::vector<T> v(static_cast<std::size_t>(nv)), a(v), tau(v), tau_bar_env(v), a_bar_env(v);
        for (int dof = 0; dof < nv; ++dof) {
            v[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
            a[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
            tau[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
            tau_bar_env[dof] = T(0.15) * T((dof * 2 + environment * 5) % 8 - 4);
            a_bar_env[dof] = T(0.25) * T((dof * 11 + environment * 7) % 13 - 6);
            state.v_of(environment)[dof] = v[dof];
            state.a_of(environment)[dof] = a[dof];
            state.tau_of(environment)[dof] = tau[dof];
            const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
            tau_bar[idx] = tau_bar_env[static_cast<std::size_t>(dof)];
            a_bar[idx] = a_bar_env[static_cast<std::size_t>(dof)];
        }
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            state.q_of(environment)[coordinate] = q[coordinate];
        }

        std::vector<T> tau_out(static_cast<std::size_t>(nv)), q_bar(tau_out), v_bar(tau_out),
            a_bar_out(tau_out);
        articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar_env.data(),
            tau_out.data(), q_bar.data(), v_bar.data(), a_bar_out.data());
        std::vector<T> aba_a(static_cast<std::size_t>(nv)), tau_bar_out(aba_a), q_bar2(aba_a),
            v_bar2(aba_a);
        articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar_env.data(),
            aba_a.data(), tau_bar_out.data(), q_bar2.data(), v_bar2.data());

        for (int dof = 0; dof < nv; ++dof) {
            const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
            e_tau[idx] = tau_out[static_cast<std::size_t>(dof)];
            e_q_bar[idx] = q_bar[static_cast<std::size_t>(dof)];
            e_v_bar[idx] = v_bar[static_cast<std::size_t>(dof)];
            e_a_bar[idx] = a_bar_out[static_cast<std::size_t>(dof)];
            e_a[idx] = aba_a[static_cast<std::size_t>(dof)];
            e_tau_bar_out[idx] = tau_bar_out[static_cast<std::size_t>(dof)];
            e_q_bar2[idx] = q_bar2[static_cast<std::size_t>(dof)];
            e_v_bar2[idx] = v_bar2[static_cast<std::size_t>(dof)];
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    batch.upload_state(state);
    batch.upload_tau(state);
    batch.upload_tau_bar(tau_bar);
    batch.upload_a_bar(a_bar);

    const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
    const auto compare
        = [&](const std::vector<T>& actual, const std::vector<T>& expected, const char* message) {
              for (std::size_t index = 0; index < expected.size(); ++index) {
                  expect_near(actual[index], expected[index], tolerance, message);
              }
          };

    articulus::cuda::aba_vjp(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA ABA-VJP synchronization");
    std::vector<T> a, tau_bar_out, q_bar2, v_bar2;
    batch.download(batch.a_data(), a);
    batch.download(batch.aba_vjp_tau_bar_device(), tau_bar_out);
    batch.download(batch.aba_vjp_q_bar_device(), q_bar2);
    batch.download(batch.aba_vjp_v_bar_device(), v_bar2);
    compare(a, e_a, "CUDA aba_vjp a differs from CPU");
    compare(tau_bar_out, e_tau_bar_out, "CUDA aba_vjp tau_bar differs from CPU");
    compare(q_bar2, e_q_bar2, "CUDA aba_vjp q_bar differs from CPU");
    compare(v_bar2, e_v_bar2, "CUDA aba_vjp v_bar differs from CPU");

    // rnea_vjp() legitimately overwrites tau_data() (same as plain rnea()): restore the
    // original (q, v, a, tau) this test uploaded before checking it.
    batch.upload_state(state);
    batch.upload_tau(state);
    articulus::cuda::rnea_vjp(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA RNEA-VJP synchronization");

    std::vector<T> tau, q_bar, v_bar, a_bar_out;
    batch.download(batch.tau_data(), tau);
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar);
    batch.download(batch.rnea_vjp_v_bar_device(), v_bar);
    batch.download(batch.rnea_vjp_a_bar_device(), a_bar_out);
    compare(tau, e_tau, "CUDA rnea_vjp tau differs from CPU");
    compare(q_bar, e_q_bar, "CUDA rnea_vjp q_bar differs from CPU");
    compare(v_bar, e_v_bar, "CUDA rnea_vjp v_bar differs from CPU");
    compare(a_bar_out, e_a_bar, "CUDA rnea_vjp a_bar differs from CPU");
}

// Oracle: the scalar mass_matvec_vjp/inverse_mass_matvec_vjp (themselves already verified against
// the adjoint dot-product identity via finite differences, see
// articulus/algorithm/mass_matvec_vjp.hpp). Isolates the device kernels' context, indexing and
// Batch scratch buffers. batch_size is not a multiple of a block size.
template <class T> void test_cuda_inverse_mass_matvec_vjp_match_scalar()
{
    const articulus::Model<T> model = articulus_test::models::branching_tree<T>();
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();

    articulus::BatchState<T> state(model, batch_size);
    articulus::Workspace<T> workspace(model);
    articulus::VjpWorkspace<T> vjp(model);
    std::vector<T> x(static_cast<std::size_t>(nv) * batch_size), y_bar(x);
    std::vector<T> e_y(x), e_q_bar(x), e_x_bar(x), e_z(x), e_qz_bar(x), e_xz_bar(x);

    for (int environment = 0; environment < batch_size; ++environment) {
        const T scale = T(environment % 9 + 1);
        std::vector<T> q(static_cast<std::size_t>(nq));
        articulus::neutral(model, q.data());
        const auto ball_rotation
            = articulus::Quaternion<T>::exp({ T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
        const auto free_rotation
            = articulus::Quaternion<T>::exp({ T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
        q[0] = T(0.1) * scale;
        q[1] = ball_rotation.w;
        q[2] = ball_rotation.x;
        q[3] = ball_rotation.y;
        q[4] = ball_rotation.z;
        q[5] = free_rotation.w;
        q[6] = free_rotation.x;
        q[7] = free_rotation.y;
        q[8] = free_rotation.z;
        q[9] = T(0.03) * scale;
        q[10] = T(-0.02) * scale;
        q[11] = T(0.01) * scale;
        q[12] = T(-0.2) * scale;
        q[13] = T(0.15) * scale;
        std::vector<T> x_env(static_cast<std::size_t>(nv)), y_bar_env(x_env);
        for (int dof = 0; dof < nv; ++dof) {
            x_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
            y_bar_env[dof] = T(0.15) * T((dof * 2 + environment * 5) % 8 - 4);
            const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
            x[idx] = x_env[static_cast<std::size_t>(dof)];
            y_bar[idx] = y_bar_env[static_cast<std::size_t>(dof)];
        }
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            state.q_of(environment)[coordinate] = q[coordinate];
        }

        std::vector<T> y(static_cast<std::size_t>(nv)), q_bar(y), x_bar(y);
        articulus::mass_matvec_vjp(model, workspace, vjp, q.data(), x_env.data(), y_bar_env.data(),
            y.data(), q_bar.data(), x_bar.data());
        std::vector<T> z(static_cast<std::size_t>(nv)), qz_bar(z), xz_bar(z);
        articulus::inverse_mass_matvec_vjp(model, workspace, vjp, q.data(), x_env.data(),
            y_bar_env.data(), z.data(), qz_bar.data(), xz_bar.data());

        for (int dof = 0; dof < nv; ++dof) {
            const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
            e_y[idx] = y[static_cast<std::size_t>(dof)];
            e_q_bar[idx] = q_bar[static_cast<std::size_t>(dof)];
            e_x_bar[idx] = x_bar[static_cast<std::size_t>(dof)];
            e_z[idx] = z[static_cast<std::size_t>(dof)];
            e_qz_bar[idx] = qz_bar[static_cast<std::size_t>(dof)];
            e_xz_bar[idx] = xz_bar[static_cast<std::size_t>(dof)];
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    batch.upload_state(state);

    const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
    const auto compare
        = [&](const std::vector<T>& actual, const std::vector<T>& expected, const char* message) {
              for (std::size_t index = 0; index < expected.size(); ++index) {
                  expect_near(actual[index], expected[index], tolerance, message);
              }
          };

    batch.upload_da(x);
    batch.upload_inverse_mass_matvec_vjp_y_bar(y_bar);
    articulus::cuda::mass_matvec_vjp(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA mass-matvec-VJP synchronization");
    std::vector<T> y, q_bar, x_bar;
    batch.download(batch.mass_matvec_Mx_device(), y);
    batch.download(batch.mass_matvec_vjp_q_bar_device(), q_bar);
    batch.download(batch.mass_matvec_vjp_x_bar_device(), x_bar);
    compare(y, e_y, "CUDA mass_matvec_vjp y differs from CPU");
    compare(q_bar, e_q_bar, "CUDA mass_matvec_vjp q_bar differs from CPU");
    compare(x_bar, e_x_bar, "CUDA mass_matvec_vjp x_bar differs from CPU");

    batch.upload_dtau(x);
    batch.upload_inverse_mass_matvec_vjp_y_bar(y_bar);
    articulus::cuda::inverse_mass_matvec_vjp(device_model, batch);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA inverse-mass-matvec-VJP synchronization");
    std::vector<T> z, qz_bar, xz_bar;
    batch.download(batch.inverse_mass_matvec_z_device(), z);
    batch.download(batch.inverse_mass_matvec_vjp_q_bar_device(), qz_bar);
    batch.download(batch.inverse_mass_matvec_vjp_x_bar_device(), xz_bar);
    compare(z, e_z, "CUDA inverse_mass_matvec_vjp z differs from CPU");
    compare(qz_bar, e_qz_bar, "CUDA inverse_mass_matvec_vjp q_bar differs from CPU");
    compare(xz_bar, e_xz_bar, "CUDA inverse_mass_matvec_vjp x_bar differs from CPU");
}

// Mimic model: rnea_vjp and aba_vjp with the external force applied.
template <class T> void test_cuda_mimic_vjp(bool floating = false)
{
    articulus_test::cuda_mimic::MimicBatch<T> m(floating);
    const int nv = m.model.nv();
    constexpr int batch_size = articulus_test::cuda_mimic::MimicBatch<T>::batch_size;
    articulus::Workspace<T> workspace(m.model);
    articulus::VjpWorkspace<T> vjp(m.model);
    std::vector<std::vector<T>> expected(
        8, std::vector<T>(static_cast<std::size_t>(nv) * batch_size));
    for (int environment = 0; environment < batch_size; ++environment) {
        const auto& q = m.q[environment];
        const auto& v = m.v[environment];
        const auto& external = m.external_env[environment];
        std::vector<std::vector<T>> lane(8, std::vector<T>(static_cast<std::size_t>(nv)));
        articulus::rnea_vjp(m.model, workspace, vjp, q.data(), v.data(), m.a[environment].data(),
            m.tau_bar[environment].data(), external.data(), lane[0].data(), lane[1].data(),
            lane[2].data(), lane[3].data());
        articulus::aba_vjp(m.model, workspace, vjp, q.data(), v.data(), m.tau[environment].data(),
            m.a_bar[environment].data(), external.data(), lane[4].data(), lane[5].data(),
            lane[6].data(), lane[7].data());
        for (std::size_t output = 0; output < lane.size(); ++output) {
            m.scatter(expected[output], lane[output], environment);
        }
    }

    // aba_vjp() must run before rnea_vjp() since both legitimately share
    // a_data()/tau_data() with the primal algorithms (see articulus::cuda::aba_vjp's
    // docs); restore the original (q, v, a, tau) before rnea_vjp() runs.
    m.batch.upload_tau_bar(m.tau_bar_batch);
    m.batch.upload_a_bar(m.a_bar_batch);
    articulus::cuda::aba_vjp(m.device_model, m.batch);
    m.sync();
    std::vector<T> aba_vjp_a_batch, aba_vjp_tau_bar_batch, aba_vjp_q_bar_batch, aba_vjp_v_bar_batch;
    m.batch.download(m.batch.a_data(), aba_vjp_a_batch);
    m.batch.download(m.batch.aba_vjp_tau_bar_device(), aba_vjp_tau_bar_batch);
    m.batch.download(m.batch.aba_vjp_q_bar_device(), aba_vjp_q_bar_batch);
    m.batch.download(m.batch.aba_vjp_v_bar_device(), aba_vjp_v_bar_batch);
    m.compare(aba_vjp_a_batch, expected[4], "CUDA mimic aba_vjp a differs from CPU");
    m.compare(aba_vjp_tau_bar_batch, expected[5], "CUDA mimic aba_vjp tau_bar differs from CPU");
    m.compare(aba_vjp_q_bar_batch, expected[6], "CUDA mimic aba_vjp q_bar differs from CPU");
    m.compare(aba_vjp_v_bar_batch, expected[7], "CUDA mimic aba_vjp v_bar differs from CPU");

    m.batch.upload_state(m.state);
    m.batch.upload_tau(m.state);
    articulus::cuda::rnea_vjp(m.device_model, m.batch);
    m.sync();
    std::vector<T> rnea_vjp_tau_batch, rnea_vjp_q_bar_batch, rnea_vjp_v_bar_batch,
        rnea_vjp_a_bar_batch;
    m.batch.download(m.batch.tau_data(), rnea_vjp_tau_batch);
    m.batch.download(m.batch.rnea_vjp_q_bar_device(), rnea_vjp_q_bar_batch);
    m.batch.download(m.batch.rnea_vjp_v_bar_device(), rnea_vjp_v_bar_batch);
    m.batch.download(m.batch.rnea_vjp_a_bar_device(), rnea_vjp_a_bar_batch);
    m.compare(rnea_vjp_tau_batch, expected[0], "CUDA mimic rnea_vjp tau differs from CPU");
    m.compare(rnea_vjp_q_bar_batch, expected[1], "CUDA mimic rnea_vjp q_bar differs from CPU");
    m.compare(rnea_vjp_v_bar_batch, expected[2], "CUDA mimic rnea_vjp v_bar differs from CPU");
    m.compare(rnea_vjp_a_bar_batch, expected[3], "CUDA mimic rnea_vjp a_bar differs from CPU");
}

// The kept-factorization pair (algorithm/cuda/detail/aba_factors.hpp) must give cuda::aba_vjp()'s a
// and cotangents, with the batch's state, accelerations and workspace overwritten by another ABA
// call between the two halves (so the backward reads only the kept array), with external forces,
// on the plain and mimic paths, with and without the block-scratch kernels.
template <class T>
void test_cuda_aba_vjp_from_factors(const articulus::Model<T>& model, bool block_scratch)
{
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();
    const int bodies = model.num_bodies();
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
    const auto make_state = [&] {
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::random_configuration(model, rng, state.q_of(environment));
            for (int dof = 0; dof < nv; ++dof) {
                state.v_of(environment)[dof] = uniform(rng);
                state.tau_of(environment)[dof] = uniform(rng);
            }
        }
        (void)nq;
        return state;
    };
    const articulus::BatchState<T> state = make_state();
    const articulus::BatchState<T> other = make_state();
    std::vector<T> a_bar(static_cast<std::size_t>(nv) * batch_size);
    for (T& value : a_bar) {
        value = uniform(rng);
    }
    std::vector<T> external(static_cast<std::size_t>(6) * bodies * batch_size);
    for (T& value : external) {
        value = uniform(rng);
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::LaunchConfig config = articulus::cuda::LaunchConfig::automatic_config();
    config.block_scratch = block_scratch;
    articulus::cuda::Batch<T> batch(device_model, batch_size, config);
    const auto upload = [&](const articulus::BatchState<T>& values) {
        batch.upload_state(values);
        batch.upload_tau(values);
        batch.upload_external_forces(external);
        batch.upload_a_bar(a_bar);
    };
    const auto sync = [] {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "kept-factor synchronization");
    };

    upload(state);
    articulus::cuda::aba_vjp(device_model, batch);
    sync();
    std::vector<T> a_reference, tau_bar_reference, q_bar_reference, v_bar_reference;
    batch.download(batch.a_data(), a_reference);
    batch.download(batch.aba_vjp_tau_bar_device(), tau_bar_reference);
    batch.download(batch.aba_vjp_q_bar_device(), q_bar_reference);
    batch.download(batch.aba_vjp_v_bar_device(), v_bar_reference);

    const auto layout = articulus::cuda::detail::aba_factor_layout(batch);
    T* kept = nullptr;
    articulus::cuda::detail::check(
        cudaMalloc(&kept, layout.entries() * sizeof(T)), "cudaMalloc kept factors");
    articulus::cuda::detail::aba_keep_factors(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> a;
    batch.download(batch.a_data(), a);
    upload(other);
    articulus::cuda::aba(device_model, batch);
    upload(state);
    articulus::cuda::detail::aba_vjp_from_factors(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> tau_bar, q_bar, v_bar;
    batch.download(batch.aba_vjp_tau_bar_device(), tau_bar);
    batch.download(batch.aba_vjp_q_bar_device(), q_bar);
    batch.download(batch.aba_vjp_v_bar_device(), v_bar);
    cudaFree(kept);

    const T tolerance = std::is_same_v<T, float> ? T(1e-3) : T(1e-10);
    for (std::size_t i = 0; i < a_reference.size(); ++i) {
        expect_near(a[i], a_reference[i], tolerance, "CUDA kept-factor aba a");
        expect_near(tau_bar[i], tau_bar_reference[i], tolerance, "CUDA kept-factor tau_bar");
        expect_near(q_bar[i], q_bar_reference[i], tolerance, "CUDA kept-factor q_bar");
        expect_near(v_bar[i], v_bar_reference[i], tolerance, "CUDA kept-factor v_bar");
    }
}

template <class T> void test_cuda_aba_vjp_from_factors_models()
{
    for (const bool block_scratch : { true, false }) {
        test_cuda_aba_vjp_from_factors<T>(
            articulus_test::models::branching_tree<T>(), block_scratch);
        test_cuda_aba_vjp_from_factors<T>(
            articulus_test::cuda_mimic::make_mimic_model<T>(false), block_scratch);
        test_cuda_aba_vjp_from_factors<T>(
            articulus_test::cuda_mimic::make_mimic_model<T>(true), block_scratch);
    }
}

// The kept-state pair (algorithm/cuda/detail/rnea_state.hpp) must give cuda::rnea_vjp()'s tau and
// cotangents, as test_cuda_aba_vjp_from_factors does for ABA.
template <class T> void test_cuda_rnea_vjp_from_state(const articulus::Model<T>& model)
{
    constexpr int batch_size = 37;
    const int nv = model.nv();
    const int bodies = model.num_bodies();
    std::mt19937_64 rng(13);
    std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
    const auto make_state = [&] {
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::random_configuration(model, rng, state.q_of(environment));
            for (int dof = 0; dof < nv; ++dof) {
                state.v_of(environment)[dof] = uniform(rng);
                state.a_of(environment)[dof] = uniform(rng);
            }
        }
        return state;
    };
    const articulus::BatchState<T> state = make_state();
    const articulus::BatchState<T> other = make_state();
    std::vector<T> tau_bar(static_cast<std::size_t>(nv) * batch_size);
    for (T& value : tau_bar) {
        value = uniform(rng);
    }
    std::vector<T> external(static_cast<std::size_t>(6) * bodies * batch_size);
    for (T& value : external) {
        value = uniform(rng);
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    const auto upload = [&](const articulus::BatchState<T>& values) {
        batch.upload_state(values);
        batch.upload_external_forces(external);
        batch.upload_tau_bar(tau_bar);
    };
    const auto sync = [] {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "kept-state synchronization");
    };

    upload(state);
    articulus::cuda::rnea_vjp(device_model, batch);
    sync();
    std::vector<T> tau_reference, q_bar_reference, v_bar_reference, a_bar_reference;
    batch.download(batch.tau_data(), tau_reference);
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar_reference);
    batch.download(batch.rnea_vjp_v_bar_device(), v_bar_reference);
    batch.download(batch.rnea_vjp_a_bar_device(), a_bar_reference);

    const auto layout = articulus::cuda::detail::rnea_state_layout(batch);
    T* kept = nullptr;
    articulus::cuda::detail::check(
        cudaMalloc(&kept, layout.entries() * sizeof(T)), "cudaMalloc kept state");
    articulus::cuda::detail::rnea_keep_state(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> tau;
    batch.download(batch.tau_data(), tau);
    upload(other);
    articulus::cuda::rnea(device_model, batch);
    upload(state);
    articulus::cuda::detail::rnea_vjp_from_state(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> q_bar, v_bar, a_bar;
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar);
    batch.download(batch.rnea_vjp_v_bar_device(), v_bar);
    batch.download(batch.rnea_vjp_a_bar_device(), a_bar);
    cudaFree(kept);

    const T tolerance = std::is_same_v<T, float> ? T(1e-4) : T(1e-12);
    for (std::size_t i = 0; i < tau_reference.size(); ++i) {
        expect_near(tau[i], tau_reference[i], tolerance, "CUDA kept-state rnea tau");
        expect_near(q_bar[i], q_bar_reference[i], tolerance, "CUDA kept-state q_bar");
        expect_near(v_bar[i], v_bar_reference[i], tolerance, "CUDA kept-state v_bar");
        expect_near(a_bar[i], a_bar_reference[i], tolerance, "CUDA kept-state a_bar");
    }

    // nonlinear_effects kept state
    articulus::cuda::detail::check(
        cudaMalloc(&kept, layout.entries() * sizeof(T)), "cudaMalloc kept nle state");
    upload(state);
    articulus::cuda::nonlinear_effects_vjp(device_model, batch);
    sync();
    std::vector<T> nle_ref, nle_q_ref, nle_v_ref;
    batch.download(batch.tau_data(), nle_ref);
    batch.download(batch.rnea_vjp_q_bar_device(), nle_q_ref);
    batch.download(batch.rnea_vjp_v_bar_device(), nle_v_ref);
    articulus::cuda::detail::nonlinear_effects_keep_state(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> nle_kept;
    batch.download(batch.tau_data(), nle_kept);
    upload(other);
    articulus::cuda::nonlinear_effects(device_model, batch);
    upload(state);
    articulus::cuda::detail::nonlinear_effects_vjp_from_state(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> nle_q, nle_v;
    batch.download(batch.rnea_vjp_q_bar_device(), nle_q);
    batch.download(batch.rnea_vjp_v_bar_device(), nle_v);
    for (std::size_t i = 0; i < nle_ref.size(); ++i) {
        expect_near(nle_kept[i], nle_ref[i], tolerance, "CUDA kept-state nle y");
        expect_near(nle_q[i], nle_q_ref[i], tolerance, "CUDA kept-state nle q_bar");
        expect_near(nle_v[i], nle_v_ref[i], tolerance, "CUDA kept-state nle v_bar");
    }

    // generalized_gravity kept state
    upload(state);
    articulus::cuda::generalized_gravity_vjp(device_model, batch);
    sync();
    std::vector<T> g_ref, g_q_ref;
    batch.download(batch.tau_data(), g_ref);
    batch.download(batch.rnea_vjp_q_bar_device(), g_q_ref);
    articulus::cuda::detail::generalized_gravity_keep_state(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> g_kept;
    batch.download(batch.tau_data(), g_kept);
    upload(other);
    articulus::cuda::generalized_gravity(device_model, batch);
    upload(state);
    articulus::cuda::detail::generalized_gravity_vjp_from_state(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> g_q;
    batch.download(batch.rnea_vjp_q_bar_device(), g_q);
    cudaFree(kept);
    for (std::size_t i = 0; i < g_ref.size(); ++i) {
        expect_near(g_kept[i], g_ref[i], tolerance, "CUDA kept-state gravity y");
        expect_near(g_q[i], g_q_ref[i], tolerance, "CUDA kept-state gravity q_bar");
    }
}

template <class T> void test_cuda_rnea_vjp_from_state_models()
{
    test_cuda_rnea_vjp_from_state<T>(articulus_test::models::branching_tree<T>());
    test_cuda_rnea_vjp_from_state<T>(articulus_test::cuda_mimic::make_mimic_model<T>(false));
    test_cuda_rnea_vjp_from_state<T>(articulus_test::cuda_mimic::make_mimic_model<T>(true));
}

// The kept-factorization pair (algorithm/cuda/detail/step_factors.hpp) must give cuda::step()'s
// q_next and v_next and cuda::step_vjp()'s cotangents, with the batch's state and workspace
// overwritten by another step between the two halves, with external forces.
template <class T> void test_cuda_step_from_factors(const articulus::Model<T>& model)
{
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();
    const int bodies = model.num_bodies();
    const T dt = T(0.01);
    std::mt19937_64 rng(17);
    std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
    const auto make_state = [&] {
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::random_configuration(model, rng, state.q_of(environment));
            for (int dof = 0; dof < nv; ++dof) {
                state.v_of(environment)[dof] = uniform(rng);
                state.tau_of(environment)[dof] = uniform(rng);
            }
        }
        return state;
    };
    const articulus::BatchState<T> state = make_state();
    const articulus::BatchState<T> other = make_state();
    std::vector<T> external(static_cast<std::size_t>(6) * bodies * batch_size);
    for (T& value : external) {
        value = uniform(rng);
    }
    const std::size_t nq_size = static_cast<std::size_t>(nq) * batch_size;
    const std::size_t nv_size = static_cast<std::size_t>(nv) * batch_size;
    std::vector<T> q_next_bar(nv_size), v_next_bar(nv_size);
    for (auto* values : { &q_next_bar, &v_next_bar }) {
        for (T& value : *values) {
            value = uniform(rng);
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    const auto upload = [&](const articulus::BatchState<T>& values) {
        batch.upload_state(values);
        batch.upload_tau(values);
        batch.upload_external_forces(external);
    };
    const auto sync = [] {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "kept-factor step synchronization");
    };
    T* device = nullptr;
    const std::size_t outputs = nq_size + 6 * nv_size;
    const std::size_t kept_entries = articulus::cuda::detail::aba_factor_layout(batch).entries();
    articulus::cuda::detail::check(
        cudaMalloc(&device, (outputs + kept_entries) * sizeof(T)), "cudaMalloc step outputs");
    T* q_next = device;
    T* v_next = q_next + nq_size;
    T* q_next_bar_device = v_next + nv_size;
    T* v_next_bar_device = q_next_bar_device + nv_size;
    T* q_bar = v_next_bar_device + nv_size;
    T* v_bar = q_bar + nv_size;
    T* tau_bar = v_bar + nv_size;
    T* kept = tau_bar + nv_size;
    articulus::cuda::detail::check(cudaMemcpy(q_next_bar_device, q_next_bar.data(),
                                       nv_size * sizeof(T), cudaMemcpyHostToDevice),
        "q_next_bar upload");
    articulus::cuda::detail::check(cudaMemcpy(v_next_bar_device, v_next_bar.data(),
                                       nv_size * sizeof(T), cudaMemcpyHostToDevice),
        "v_next_bar upload");
    const auto download = [&](const T* source, std::size_t count) {
        std::vector<T> values(count);
        articulus::cuda::detail::check(
            cudaMemcpy(values.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost),
            "step download");
        return values;
    };

    upload(state);
    articulus::cuda::step(device_model, batch, dt, q_next, v_next);
    const std::vector<T> q_next_reference = download(q_next, nq_size);
    const std::vector<T> v_next_reference = download(v_next, nv_size);
    articulus::cuda::step_vjp(device_model, batch, dt, v_next, q_next_bar_device, v_next_bar_device,
        q_bar, v_bar, tau_bar);
    const std::vector<T> q_bar_reference = download(q_bar, nv_size);
    const std::vector<T> v_bar_reference = download(v_bar, nv_size);
    const std::vector<T> tau_bar_reference = download(tau_bar, nv_size);

    upload(state);
    articulus::cuda::detail::step_keep_factors(
        device_model, batch, dt, q_next, v_next, kept, nullptr);
    sync();
    const std::vector<T> kept_q_next = download(q_next, nq_size);
    const std::vector<T> kept_v_next = download(v_next, nv_size);
    T* other_next = nullptr;
    articulus::cuda::detail::check(
        cudaMalloc(&other_next, (nq_size + nv_size) * sizeof(T)), "cudaMalloc other step");
    upload(other);
    articulus::cuda::step(device_model, batch, dt, other_next, other_next + nq_size);
    upload(state);
    articulus::cuda::detail::step_vjp_from_factors(device_model, batch, dt, v_next,
        q_next_bar_device, v_next_bar_device, q_bar, v_bar, tau_bar, kept, nullptr);
    sync();
    const std::vector<T> kept_q_bar = download(q_bar, nv_size);
    const std::vector<T> kept_v_bar = download(v_bar, nv_size);
    const std::vector<T> kept_tau_bar = download(tau_bar, nv_size);
    cudaFree(other_next);
    cudaFree(device);

    const T tolerance = std::is_same_v<T, float> ? T(1e-3) : T(1e-10);
    for (std::size_t i = 0; i < nq_size; ++i) {
        expect_near(kept_q_next[i], q_next_reference[i], tolerance, "CUDA kept-factor q_next");
    }
    for (std::size_t i = 0; i < nv_size; ++i) {
        expect_near(kept_v_next[i], v_next_reference[i], tolerance, "CUDA kept-factor v_next");
        expect_near(kept_q_bar[i], q_bar_reference[i], tolerance, "CUDA kept-factor step q_bar");
        expect_near(kept_v_bar[i], v_bar_reference[i], tolerance, "CUDA kept-factor step v_bar");
        expect_near(
            kept_tau_bar[i], tau_bar_reference[i], tolerance, "CUDA kept-factor step tau_bar");
    }
}

template <class T> void test_cuda_step_from_factors_models()
{
    test_cuda_step_from_factors<T>(articulus_test::models::branching_tree<T>());
    test_cuda_step_from_factors<T>(articulus_test::cuda_mimic::make_mimic_model<T>(true));
}

// The kept-factorization pair for inverse_mass_matvec (algorithm/cuda/detail/aba_factors.hpp)
// must give cuda::inverse_mass_matvec_vjp()'s z and cotangents, with the batch's state and
// workspace overwritten by another solve between the two halves.
template <class T>
void test_cuda_inverse_mass_matvec_vjp_from_factors(const articulus::Model<T>& model)
{
    constexpr int batch_size = 37;
    const int nv = model.nv();
    std::mt19937_64 rng(19);
    std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
    const auto make_state = [&] {
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::random_configuration(model, rng, state.q_of(environment));
        }
        return state;
    };
    const articulus::BatchState<T> state = make_state();
    const articulus::BatchState<T> other = make_state();
    std::vector<T> x(static_cast<std::size_t>(nv) * batch_size), z_bar(x.size()), x_other(x.size());
    for (auto* values : { &x, &z_bar, &x_other }) {
        for (T& value : *values) {
            value = uniform(rng);
        }
    }
    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    const auto upload = [&](const articulus::BatchState<T>& values, const std::vector<T>& rhs) {
        batch.upload_state(values);
        batch.upload_dtau(rhs);
        batch.upload_inverse_mass_matvec_vjp_y_bar(z_bar);
    };
    const auto sync = [] {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "kept-factor Minv synchronization");
    };

    upload(state, x);
    articulus::cuda::inverse_mass_matvec_vjp(device_model, batch);
    sync();
    std::vector<T> z_reference, q_bar_reference, x_bar_reference;
    batch.download(batch.inverse_mass_matvec_z_device(), z_reference);
    batch.download(batch.inverse_mass_matvec_vjp_q_bar_device(), q_bar_reference);
    batch.download(batch.inverse_mass_matvec_vjp_x_bar_device(), x_bar_reference);

    const auto layout = articulus::cuda::detail::aba_factor_layout(batch);
    T* kept = nullptr;
    articulus::cuda::detail::check(
        cudaMalloc(&kept, layout.entries() * sizeof(T)), "cudaMalloc kept factors");
    articulus::cuda::detail::inverse_mass_matvec_keep_factors(device_model, batch, kept, nullptr);
    sync();
    std::vector<T> z;
    batch.download(batch.inverse_mass_matvec_z_device(), z);
    upload(other, x_other);
    articulus::cuda::inverse_mass_matvec(device_model, batch);
    upload(state, x);
    articulus::cuda::detail::inverse_mass_matvec_vjp_from_factors(
        device_model, batch, kept, nullptr);
    sync();
    std::vector<T> q_bar, x_bar;
    batch.download(batch.inverse_mass_matvec_vjp_q_bar_device(), q_bar);
    batch.download(batch.inverse_mass_matvec_vjp_x_bar_device(), x_bar);
    cudaFree(kept);

    const T tolerance = std::is_same_v<T, float> ? T(1e-3) : T(1e-10);
    for (std::size_t i = 0; i < z_reference.size(); ++i) {
        expect_near(z[i], z_reference[i], tolerance, "CUDA kept-factor Minv x z");
        expect_near(q_bar[i], q_bar_reference[i], tolerance, "CUDA kept-factor Minv x q_bar");
        expect_near(x_bar[i], x_bar_reference[i], tolerance, "CUDA kept-factor Minv x x_bar");
    }
}

template <class T> void test_cuda_inverse_mass_matvec_vjp_from_factors_models()
{
    test_cuda_inverse_mass_matvec_vjp_from_factors<T>(articulus_test::models::branching_tree<T>());
    test_cuda_inverse_mass_matvec_vjp_from_factors<T>(
        articulus_test::cuda_mimic::make_mimic_model<T>(false));
    test_cuda_inverse_mass_matvec_vjp_from_factors<T>(
        articulus_test::cuda_mimic::make_mimic_model<T>(true));
}

// A robot whose kept factorization failed (a massless body followed by a collinear joint: the
// forward poisoned its z) gets NaN cotangents from the kept-factor VJP, never finite garbage.
template <class T> void test_cuda_inverse_mass_matvec_vjp_from_factors_failure()
{
    constexpr int batch_size = 5;
    articulus::Model<T> model;
    model.add_root();
    model.add_body("massless", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
        articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
    model.add_body("tip", 1, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
        articulus::SE3<T> {
            articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.3))), { T(0), T(0), T(0.3) } },
        articulus::SpatialInertia<T>::from_com(T(1), { T(0.1), T(0), T(0) },
            articulus::Mat3<T>(T(0.01), T(0), T(0), T(0), T(0.02), T(0), T(0), T(0), T(0.03))));
    const int nv = model.nv();
    articulus::BatchState<T> state(model, batch_size);
    std::vector<T> x(static_cast<std::size_t>(nv) * batch_size, T(0.5));
    std::vector<T> z_bar(x.size(), T(0.25));
    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    batch.upload_state(state);
    batch.upload_dtau(x);
    batch.upload_inverse_mass_matvec_vjp_y_bar(z_bar);

    const auto layout = articulus::cuda::detail::aba_factor_layout(batch);
    T* kept = nullptr;
    articulus::cuda::detail::check(
        cudaMalloc(&kept, layout.entries() * sizeof(T)), "cudaMalloc kept factors");
    articulus::cuda::detail::inverse_mass_matvec_keep_factors(device_model, batch, kept, nullptr);
    articulus::cuda::detail::inverse_mass_matvec_vjp_from_factors(
        device_model, batch, kept, nullptr);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "kept-factor Minv failure");
    std::vector<T> q_bar, x_bar;
    batch.download(batch.inverse_mass_matvec_vjp_q_bar_device(), q_bar);
    batch.download(batch.inverse_mass_matvec_vjp_x_bar_device(), x_bar);
    cudaFree(kept);
    for (std::size_t i = 0; i < q_bar.size(); ++i) {
        expect(std::isnan(q_bar[i]), "kept-factor Minv VJP of a failed robot: finite q_bar");
        expect(std::isnan(x_bar[i]), "kept-factor Minv VJP of a failed robot: finite x_bar");
    }
}

// The kept-center pair (algorithm/cuda/detail/centroidal_center.hpp) must give
// cuda::centroidal_momentum_vjp()'s h and cotangents, with the batch's state and workspace
// overwritten by another momentum between the two halves.
template <class T>
void test_cuda_centroidal_momentum_vjp_from_center(const articulus::Model<T>& model)
{
    constexpr int batch_size = 37;
    std::mt19937_64 rng(23);
    std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
    const auto make_state = [&] {
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::random_configuration(model, rng, state.q_of(environment));
            for (int i = 0; i < model.nv(); ++i) {
                state.v_of(environment)[i] = uniform(rng);
            }
        }
        return state;
    };
    const articulus::BatchState<T> state = make_state();
    const articulus::BatchState<T> other = make_state();
    const std::size_t wrenches = static_cast<std::size_t>(6) * batch_size;
    std::vector<T> h_bar(wrenches);
    for (T& value : h_bar) {
        value = uniform(rng);
    }
    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    const auto sync = [] {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "kept-center CMM synchronization");
    };
    T* device = nullptr; // h_bar, h, center
    articulus::cuda::detail::check(
        cudaMalloc(&device, 3 * wrenches * sizeof(T)), "cudaMalloc kept center");
    T* const device_h_bar = device;
    T* const device_h = device + wrenches;
    T* const center = device + 2 * wrenches;
    articulus::cuda::detail::check(
        cudaMemcpy(device_h_bar, h_bar.data(), wrenches * sizeof(T), cudaMemcpyHostToDevice),
        "cudaMemcpy h_bar");
    const auto download = [&](const T* source) {
        std::vector<T> values(wrenches);
        articulus::cuda::detail::check(
            cudaMemcpy(values.data(), source, wrenches * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy h");
        return values;
    };

    batch.upload_state(state);
    articulus::cuda::centroidal_momentum_vjp(device_model, batch, device_h_bar, device_h, nullptr);
    sync();
    const std::vector<T> h_reference = download(device_h);
    std::vector<T> q_bar_reference, v_bar_reference;
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar_reference);
    batch.download(batch.rnea_vjp_v_bar_device(), v_bar_reference);

    articulus::cuda::detail::centroidal_momentum_keep_center(
        device_model, batch, device_h, center, nullptr);
    sync();
    const std::vector<T> h = download(device_h);
    batch.upload_state(other);
    articulus::cuda::centroidal_momentum(device_model, batch, device_h, nullptr);
    batch.upload_state(state);
    articulus::cuda::detail::centroidal_momentum_vjp_from_center(
        device_model, batch, center, device_h_bar, nullptr);
    sync();
    std::vector<T> q_bar, v_bar;
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar);
    batch.download(batch.rnea_vjp_v_bar_device(), v_bar);
    cudaFree(device);

    const T tolerance = std::is_same_v<T, float> ? T(1e-3) : T(1e-10);
    for (std::size_t i = 0; i < wrenches; ++i) {
        expect_near(h[i], h_reference[i], tolerance, "CUDA kept-center CMM h");
    }
    for (std::size_t i = 0; i < q_bar_reference.size(); ++i) {
        expect_near(q_bar[i], q_bar_reference[i], tolerance, "CUDA kept-center CMM q_bar");
        expect_near(v_bar[i], v_bar_reference[i], tolerance, "CUDA kept-center CMM v_bar");
    }

    // Also test centroidal_map_transpose_matvec keep_center / vjp_from_center.
    articulus::cuda::detail::check(
        cudaMalloc(&device, 3 * wrenches * sizeof(T)), "cudaMalloc kept center transpose");
    T* const device_f = device;
    T* const device_f_bar = device + wrenches;
    T* const center_t = device + 2 * wrenches;
    articulus::cuda::detail::check(
        cudaMemcpy(device_f, h_bar.data(), wrenches * sizeof(T), cudaMemcpyHostToDevice),
        "cudaMemcpy f");
    batch.upload_state(state);
    batch.upload_tau_bar(state.v);
    articulus::cuda::centroidal_map_transpose_matvec_vjp(
        device_model, batch, device_f, device_f_bar, nullptr);
    sync();
    std::vector<T> y_ref, q_bar_t_ref;
    batch.download(batch.tau_data(), y_ref);
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar_t_ref);
    const std::vector<T> f_bar_ref = download(device_f_bar);

    articulus::cuda::detail::centroidal_map_transpose_matvec_keep_center(
        device_model, batch, device_f, center_t, nullptr);
    sync();
    std::vector<T> y_kept;
    batch.download(batch.tau_data(), y_kept);
    batch.upload_state(other);
    articulus::cuda::centroidal_map_transpose_matvec(device_model, batch, device_f, nullptr);
    batch.upload_state(state);
    batch.upload_tau_bar(state.v);
    articulus::cuda::detail::centroidal_map_transpose_matvec_vjp_from_center(
        device_model, batch, center_t, device_f, device_f_bar, nullptr);
    sync();
    std::vector<T> q_bar_t;
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar_t);
    const std::vector<T> f_bar = download(device_f_bar);
    cudaFree(device);

    for (std::size_t i = 0; i < y_ref.size(); ++i) {
        expect_near(y_kept[i], y_ref[i], tolerance, "CUDA kept-center A_G^T f y");
        expect_near(q_bar_t[i], q_bar_t_ref[i], tolerance, "CUDA kept-center A_G^T f q_bar");
    }
    for (std::size_t i = 0; i < wrenches; ++i) {
        expect_near(f_bar[i], f_bar_ref[i], tolerance, "CUDA kept-center A_G^T f f_bar");
    }

    // Also test centroidal_momentum_time_variation keep_state / vjp_from_state.
    const std::size_t rate_entries = articulus::cuda::detail::centroidal_rate_state_entries(batch);
    T* rate_buf = nullptr;
    articulus::cuda::detail::check(cudaMalloc(&rate_buf, (rate_entries + 2 * wrenches) * sizeof(T)),
        "cudaMalloc kept centroidal rate");
    T* const rate_kept = rate_buf;
    T* const dev_dh_bar = rate_buf + rate_entries;
    T* const dev_dh = dev_dh_bar + wrenches;
    articulus::cuda::detail::check(
        cudaMemcpy(dev_dh_bar, h_bar.data(), wrenches * sizeof(T), cudaMemcpyHostToDevice),
        "cudaMemcpy dh_bar");
    batch.upload_state(state);
    articulus::cuda::centroidal_momentum_time_variation_vjp(
        device_model, batch, dev_dh_bar, dev_dh, nullptr);
    sync();
    const std::vector<T> dh_ref = download(dev_dh);
    std::vector<T> dh_q_ref, dh_v_ref, dh_a_ref;
    batch.download(batch.rnea_vjp_q_bar_device(), dh_q_ref);
    batch.download(batch.rnea_vjp_v_bar_device(), dh_v_ref);
    batch.download(batch.rnea_vjp_a_bar_device(), dh_a_ref);

    articulus::cuda::detail::centroidal_momentum_time_variation_keep_state(
        device_model, batch, dev_dh, rate_kept, nullptr);
    sync();
    const std::vector<T> dh_kept = download(dev_dh);
    batch.upload_state(other);
    articulus::cuda::centroidal_momentum_time_variation(
        device_model, batch, dev_dh, dev_dh, nullptr);
    batch.upload_state(state);
    articulus::cuda::detail::centroidal_momentum_time_variation_vjp_from_state(
        device_model, batch, rate_kept, dev_dh_bar, nullptr);
    sync();
    std::vector<T> dh_q, dh_v, dh_a;
    batch.download(batch.rnea_vjp_q_bar_device(), dh_q);
    batch.download(batch.rnea_vjp_v_bar_device(), dh_v);
    batch.download(batch.rnea_vjp_a_bar_device(), dh_a);
    cudaFree(rate_buf);

    for (std::size_t i = 0; i < wrenches; ++i) {
        expect_near(dh_kept[i], dh_ref[i], tolerance, "CUDA kept-state dh/dt");
    }
    for (std::size_t i = 0; i < dh_q_ref.size(); ++i) {
        expect_near(dh_q[i], dh_q_ref[i], tolerance, "CUDA kept-state dh/dt q_bar");
        expect_near(dh_v[i], dh_v_ref[i], tolerance, "CUDA kept-state dh/dt v_bar");
        expect_near(dh_a[i], dh_a_ref[i], tolerance, "CUDA kept-state dh/dt a_bar");
    }
}

template <class T> void test_cuda_centroidal_momentum_vjp_from_center_models()
{
    test_cuda_centroidal_momentum_vjp_from_center<T>(articulus_test::models::branching_tree<T>());
    test_cuda_centroidal_momentum_vjp_from_center<T>(
        articulus_test::cuda_mimic::make_mimic_model<T>(false));
    test_cuda_centroidal_momentum_vjp_from_center<T>(
        articulus_test::cuda_mimic::make_mimic_model<T>(true));
}

template <class T> void test_cuda_kept_factors_public_api()
{
    namespace acuda = articulus::cuda;
    articulus::Model<T> model = articulus_test::models::branching_tree<T>();
    model.add_frame("kept_factors_tip", model.num_bodies() - 1, articulus::SE3<T>::identity());
    const articulus::ContactSet<T> contacts(model,
        { { model.frame_index("kept_factors_tip"), articulus::ContactKind::Point,
            articulus::ReferenceFrame::LocalWorldAligned } });
    constexpr int batch_size = 9;
    const int nq = model.nq();
    const int nv = model.nv();
    const int mc = contacts.force_dimension();

    articulus::BatchState<T> state(model, batch_size);
    std::vector<T> bar_v(static_cast<std::size_t>(batch_size) * nv, T(0));
    std::vector<T> bar_q(bar_v.size(), T(0));
    std::vector<T> bar_l(static_cast<std::size_t>(batch_size) * mc, T(0));
    for (int r = 0; r < batch_size; ++r) {
        articulus::neutral(model, state.q_of(r));
        state.q_of(r)[0] = T(0.08) * T(r + 1);
        for (int i = 0; i < nv; ++i) {
            state.v_of(r)[i] = T(0.1) * T((i * 3 + r) % 7 - 3);
            state.tau_of(r)[i] = T(0.2) * T((i * 5 + r) % 9 - 4);
            const std::size_t idx = static_cast<std::size_t>(r) * nv + i;
            bar_v[idx] = T(0.15) * T((i * 7 + r) % 11 - 5);
            bar_q[idx] = T(0.12) * T((i * 2 + r) % 5 - 2);
        }
        for (int i = 0; i < mc; ++i) {
            bar_l[static_cast<std::size_t>(r) * mc + i] = T(0.1) * T(i + r + 1);
        }
    }

    acuda::DeviceModel<T> dm(model);
    acuda::Batch<T> batch(dm, batch_size, acuda::LaunchConfig::automatic_config());
    batch.upload_contacts(contacts);
    batch.upload_state(state);
    batch.upload_tau(state);
    batch.upload_a_bar(bar_v);

    const auto sync = [] { acuda::detail::check(cudaDeviceSynchronize(), "kept_factors sync"); };
    const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-11);

    // 1. AbaFactors: aba, inverse_mass_matvec, step.
    acuda::AbaFactors<T> aba_f(batch);
    expect(aba_f.robots() == static_cast<std::size_t>(batch_size)
            && aba_f.nv() == static_cast<std::size_t>(nv) && aba_f.entries() > 0,
        "cuda::AbaFactors metadata");

    acuda::aba_vjp(dm, batch);
    sync();
    std::vector<T> a_r, tb_r, qb_r, vb_r;
    batch.download(batch.a_data(), a_r);
    batch.download(batch.aba_vjp_tau_bar_device(), tb_r);
    batch.download(batch.aba_vjp_q_bar_device(), qb_r);
    batch.download(batch.aba_vjp_v_bar_device(), vb_r);

    batch.upload_state(state);
    batch.upload_tau(state);
    acuda::aba_keep_factors(dm, batch, aba_f);
    acuda::aba_vjp_from_factors(dm, batch, aba_f);
    sync();
    std::vector<T> a_k, tb_k, qb_k, vb_k;
    batch.download(batch.a_data(), a_k);
    batch.download(batch.aba_vjp_tau_bar_device(), tb_k);
    batch.download(batch.aba_vjp_q_bar_device(), qb_k);
    batch.download(batch.aba_vjp_v_bar_device(), vb_k);
    for (std::size_t i = 0; i < a_r.size(); ++i) {
        expect_near(a_k[i], a_r[i], tol, "cuda public aba_keep_factors a");
        expect_near(tb_k[i], tb_r[i], tol, "cuda public aba_vjp_from_factors tau_bar");
        expect_near(qb_k[i], qb_r[i], tol, "cuda public aba_vjp_from_factors q_bar");
        expect_near(vb_k[i], vb_r[i], tol, "cuda public aba_vjp_from_factors v_bar");
    }

    batch.upload_dtau(state.tau);
    batch.upload_inverse_mass_matvec_vjp_y_bar(bar_v);
    acuda::inverse_mass_matvec_vjp(dm, batch);
    sync();
    std::vector<T> z_r, qzb_r, xzb_r;
    batch.download(batch.inverse_mass_matvec_z_device(), z_r);
    batch.download(batch.inverse_mass_matvec_vjp_q_bar_device(), qzb_r);
    batch.download(batch.inverse_mass_matvec_vjp_x_bar_device(), xzb_r);

    acuda::inverse_mass_matvec_keep_factors(dm, batch, aba_f);
    acuda::inverse_mass_matvec_vjp_from_factors(dm, batch, aba_f);
    sync();
    std::vector<T> z_k, qzb_k, xzb_k;
    batch.download(batch.inverse_mass_matvec_z_device(), z_k);
    batch.download(batch.inverse_mass_matvec_vjp_q_bar_device(), qzb_k);
    batch.download(batch.inverse_mass_matvec_vjp_x_bar_device(), xzb_k);
    for (std::size_t i = 0; i < z_r.size(); ++i) {
        expect_near(z_k[i], z_r[i], tol, "cuda public inverse_mass_matvec_keep_factors z");
        expect_near(qzb_k[i], qzb_r[i], tol, "cuda public inverse_mass_matvec_vjp q_bar");
        expect_near(xzb_k[i], xzb_r[i], tol, "cuda public inverse_mass_matvec_vjp x_bar");
    }

    auto alloc_dev = [](std::size_t n) {
        T* p = nullptr;
        acuda::detail::check(cudaMalloc(&p, n * sizeof(T)), "kept_factors dev alloc");
        return p;
    };
    T* d_qn = alloc_dev(static_cast<std::size_t>(batch_size) * nq);
    T* d_vn = alloc_dev(bar_v.size());
    T* d_qb_in = alloc_dev(bar_q.size());
    T* d_vb_in = alloc_dev(bar_v.size());
    T* d_lb_in = alloc_dev(bar_l.size());
    T* d_qb = alloc_dev(bar_v.size());
    T* d_vb = alloc_dev(bar_v.size());
    T* d_tb = alloc_dev(bar_v.size());
    T* d_ca = alloc_dev(bar_v.size());
    T* d_cl = alloc_dev(bar_l.size());
    acuda::detail::check(
        cudaMemcpy(d_qb_in, bar_q.data(), bar_q.size() * sizeof(T), cudaMemcpyHostToDevice),
        "copy bar_q");
    acuda::detail::check(
        cudaMemcpy(d_vb_in, bar_v.data(), bar_v.size() * sizeof(T), cudaMemcpyHostToDevice),
        "copy bar_v");
    acuda::detail::check(
        cudaMemcpy(d_lb_in, bar_l.data(), bar_l.size() * sizeof(T), cudaMemcpyHostToDevice),
        "copy bar_l");

    const T dt = T(0.01);
    batch.upload_state(state);
    batch.upload_tau(state);
    acuda::step_keep_factors(dm, batch, dt, d_qn, d_vn, aba_f);
    acuda::step_vjp_from_factors(
        dm, batch, dt, d_vn, d_qb_in, d_vb_in, d_qb, d_vb, d_tb, aba_f);
    sync();
    std::vector<T> host_qb(bar_v.size());
    acuda::detail::check(
        cudaMemcpy(host_qb.data(), d_qb, bar_v.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "copy step qb");
    expect(std::isfinite(host_qb[0]), "cuda public step_vjp_from_factors finite");

    // 2. ConstrainedAbaFactors: Recursive and Direct, plus solver mismatch rejection.
    for (auto solver : { articulus::ConstraintSolver::Recursive,
             articulus::ConstraintSolver::Direct }) {
        articulus::ConstraintSettings<T> settings;
        settings.solver = solver;
        acuda::ConstrainedAbaFactors<T> cf(dm, batch, solver);
        expect(cf.is_direct() == (solver == articulus::ConstraintSolver::Direct),
            "cuda::ConstrainedAbaFactors::is_direct");

        batch.upload_state(state);
        batch.upload_tau(state);
        acuda::constrained_aba_keep_factors(dm, batch, settings, d_ca, d_cl, nullptr, cf);
        acuda::constrained_aba_vjp_from_factors(
            dm, batch, settings, d_vb_in, d_lb_in, d_cl, d_qb, d_vb, d_tb, nullptr, cf);
        sync();
        acuda::detail::check(
            cudaMemcpy(host_qb.data(), d_qb, bar_v.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "copy constrained_aba qb");
        expect(std::isfinite(host_qb[0]), "cuda public constrained_aba_vjp_from_factors finite");

        batch.upload_state(state);
        batch.upload_tau(state);
        acuda::constrained_step_keep_factors(
            dm, batch, settings, dt, d_qn, d_vn, d_cl, nullptr, cf);
        acuda::constrained_step_vjp_from_factors(dm, batch, settings, dt, d_vn, d_qb_in, d_vb_in,
            d_lb_in, d_cl, d_qb, d_vb, d_tb, nullptr, cf);
        sync();
        acuda::detail::check(
            cudaMemcpy(host_qb.data(), d_qb, bar_v.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "copy constrained_step qb");
        expect(std::isfinite(host_qb[0]), "cuda public constrained_step_vjp_from_factors finite");

        batch.upload_state(state);
        acuda::impulse_dynamics_keep_factors(dm, batch, T(0.2), settings, d_vn, d_cl, cf);
        acuda::impulse_dynamics_vjp_from_factors(
            dm, batch, T(0.2), settings, d_vb_in, d_lb_in, d_cl, d_qb, d_vb, cf);
        sync();
        acuda::detail::check(
            cudaMemcpy(host_qb.data(), d_qb, bar_v.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "copy impulse qb");
        expect(std::isfinite(host_qb[0]), "cuda public impulse_dynamics_vjp_from_factors finite");

        articulus::ConstraintSettings<T> wrong = settings;
        wrong.solver = (solver == articulus::ConstraintSolver::Direct)
            ? articulus::ConstraintSolver::Recursive
            : articulus::ConstraintSolver::Direct;
        articulus_test::expect_throws_as<std::invalid_argument>(
            [&] {
                acuda::constrained_aba_keep_factors(dm, batch, wrong, d_ca, d_cl, nullptr, cf);
            },
            "cuda::ConstrainedAbaFactors solver mismatch must throw");
    }

    cudaFree(d_qn);
    cudaFree(d_vn);
    cudaFree(d_qb_in);
    cudaFree(d_vb_in);
    cudaFree(d_lb_in);
    cudaFree(d_qb);
    cudaFree(d_vb);
    cudaFree(d_tb);
    cudaFree(d_ca);
    cudaFree(d_cl);
}

articulus_test::TestCases cuda_vjp_cases()
{
    return {
        { "vjp_match_scalar<float>", [] { test_cuda_vjp_match_scalar<float>(); } },
        { "vjp_match_scalar<double>", [] { test_cuda_vjp_match_scalar<double>(); } },
        { "inverse_mass_matvec_vjp_match_scalar<float>",
            [] { test_cuda_inverse_mass_matvec_vjp_match_scalar<float>(); } },
        { "inverse_mass_matvec_vjp_match_scalar<double>",
            [] { test_cuda_inverse_mass_matvec_vjp_match_scalar<double>(); } },
        { "mimic<float>", [] { test_cuda_mimic_vjp<float>(); } },
        { "mimic<double>", [] { test_cuda_mimic_vjp<double>(); } },
        { "mimic<float>(floating)", [] { test_cuda_mimic_vjp<float>(true); } },
        { "mimic<double>(floating)", [] { test_cuda_mimic_vjp<double>(true); } },
        { "aba_vjp_from_factors<float>", [] { test_cuda_aba_vjp_from_factors_models<float>(); } },
        { "aba_vjp_from_factors<double>", [] { test_cuda_aba_vjp_from_factors_models<double>(); } },
        { "rnea_vjp_from_state<float>", [] { test_cuda_rnea_vjp_from_state_models<float>(); } },
        { "rnea_vjp_from_state<double>", [] { test_cuda_rnea_vjp_from_state_models<double>(); } },
        { "step_from_factors<float>", [] { test_cuda_step_from_factors_models<float>(); } },
        { "step_from_factors<double>", [] { test_cuda_step_from_factors_models<double>(); } },
        { "inverse_mass_matvec_vjp_from_factors<float>",
            [] { test_cuda_inverse_mass_matvec_vjp_from_factors_models<float>(); } },
        { "inverse_mass_matvec_vjp_from_factors<double>",
            [] { test_cuda_inverse_mass_matvec_vjp_from_factors_models<double>(); } },
        { "inverse_mass_matvec_vjp_from_factors_failure<float>",
            [] { test_cuda_inverse_mass_matvec_vjp_from_factors_failure<float>(); } },
        { "inverse_mass_matvec_vjp_from_factors_failure<double>",
            [] { test_cuda_inverse_mass_matvec_vjp_from_factors_failure<double>(); } },
        { "centroidal_momentum_vjp_from_center<float>",
            [] { test_cuda_centroidal_momentum_vjp_from_center_models<float>(); } },
        { "centroidal_momentum_vjp_from_center<double>",
            [] { test_cuda_centroidal_momentum_vjp_from_center_models<double>(); } },
        { "kept_factors_public_api<double>", [] { test_cuda_kept_factors_public_api<double>(); } },
        { "kept_factors_public_api<float>", [] { test_cuda_kept_factors_public_api<float>(); } },
    };
}
