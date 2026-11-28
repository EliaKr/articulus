#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/cuda/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

} // namespace

// The scalar backend is the oracle; this isolates the device kernels' context, indexing
// and Batch layout. aba_jvp()/rnea_jvp() legitimately share a_data()/tau_data() with the
// primal algorithms (see articulus::cuda::aba_jvp's docs): run aba_jvp() first, download
// its results, re-upload the original (q, v, a, tau), then run rnea_jvp()/mass_matvec()/
// inverse_mass_matvec(). batch_size is not a multiple of a block size, to exercise a
// partial trailing block.
template <class T> void test_cuda_jvp_match_scalar()
{
    const articulus::Model<T> model = articulus_test::models::branching_tree<T>();
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();

    articulus::BatchState<T> state(model, batch_size);
    articulus::Workspace<T> workspace(model);
    articulus::JvpWorkspace<T> jvp(model);
    std::vector<T> dq(static_cast<std::size_t>(nv) * batch_size), dv(dq), dtau(dq), x(dq);
    std::vector<T> e_tau(dq), e_dtau(dq), e_a(dq), e_da(dq), e_Mx(dq), e_z(dq);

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
        std::vector<T> v(static_cast<std::size_t>(nv)), a(v), tau(v), dq_env(v), dv_env(v),
            dtau_env(v);
        for (int dof = 0; dof < nv; ++dof) {
            v[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
            a[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
            tau[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
            dq_env[dof] = T(0.15) * T((dof * 2 + environment * 5) % 8 - 4);
            dv_env[dof] = T(0.25) * T((dof * 11 + environment * 7) % 13 - 6);
            dtau_env[dof] = T(0.35) * T((dof * 13 + environment * 4) % 10 - 5);
            state.v_of(environment)[dof] = v[dof];
            state.a_of(environment)[dof] = a[dof];
            state.tau_of(environment)[dof] = tau[dof];
            const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
            dq[idx] = dq_env[static_cast<std::size_t>(dof)];
            dv[idx] = dv_env[static_cast<std::size_t>(dof)];
            dtau[idx] = dtau_env[static_cast<std::size_t>(dof)];
            // mass_matvec's own x reuses da_ (not dtau_), a separate direction.
            x[idx] = T(0.45) * T((dof * 17 + environment * 9) % 12 - 6);
        }
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            state.q_of(environment)[coordinate] = q[coordinate];
        }

        std::vector<T> x_env(static_cast<std::size_t>(nv));
        for (int dof = 0; dof < nv; ++dof) {
            x_env[static_cast<std::size_t>(dof)]
                = x[static_cast<std::size_t>(environment) * nv + dof];
        }

        std::vector<T> tau_out(static_cast<std::size_t>(nv)), dtau_out(tau_out);
        articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq_env.data(),
            dv_env.data(), x_env.data(), tau_out.data(), dtau_out.data());
        std::vector<T> aba_a(static_cast<std::size_t>(nv)), da(aba_a);
        articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq_env.data(),
            dv_env.data(), dtau_env.data(), aba_a.data(), da.data());
        std::vector<T> Mx(static_cast<std::size_t>(nv));
        articulus::mass_matvec(model, workspace, jvp, q.data(), x_env.data(), Mx.data());
        std::vector<T> z(static_cast<std::size_t>(nv));
        // CUDA's Batch reuses dtau_ (not da_/x) as inverse_mass_matvec's own "x"
        // input, the same role aba_jvp's dtau tangent plays.
        articulus::inverse_mass_matvec(model, workspace, jvp, q.data(), dtau_env.data(), z.data());

        for (int dof = 0; dof < nv; ++dof) {
            const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
            e_tau[idx] = tau_out[static_cast<std::size_t>(dof)];
            e_dtau[idx] = dtau_out[static_cast<std::size_t>(dof)];
            e_a[idx] = aba_a[static_cast<std::size_t>(dof)];
            e_da[idx] = da[static_cast<std::size_t>(dof)];
            e_Mx[idx] = Mx[static_cast<std::size_t>(dof)];
            e_z[idx] = z[static_cast<std::size_t>(dof)];
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    batch.upload_state(state);
    batch.upload_tau(state);
    batch.upload_dq(dq);
    batch.upload_dv(dv);
    batch.upload_da(x);
    batch.upload_dtau(dtau);

    const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
    const auto compare
        = [&](const std::vector<T>& actual, const std::vector<T>& expected, const char* message) {
              for (std::size_t index = 0; index < expected.size(); ++index) {
                  expect_near(actual[index], expected[index], tolerance, message);
              }
          };

    articulus::cuda::aba_jvp(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA ABA-JVP synchronization");
    std::vector<T> a, da;
    batch.download(batch.a_data(), a);
    batch.download(batch.aba_jvp_da_device(), da);
    compare(a, e_a, "CUDA aba_jvp a differs from CPU");
    compare(da, e_da, "CUDA aba_jvp da differs from CPU");

    // rnea_jvp() legitimately overwrites tau_data() (same as plain rnea() then aba()):
    // restore the original (q, v, a, tau) this test uploaded before checking it.
    batch.upload_state(state);
    batch.upload_tau(state);
    articulus::cuda::rnea_jvp(device_model, batch);
    articulus::cuda::mass_matvec(device_model, batch);
    articulus::cuda::inverse_mass_matvec(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA JVP synchronization");

    std::vector<T> tau, dtau_out, Mx, z;
    batch.download(batch.tau_data(), tau);
    batch.download(batch.rnea_jvp_dtau_device(), dtau_out);
    batch.download(batch.mass_matvec_Mx_device(), Mx);
    batch.download(batch.inverse_mass_matvec_z_device(), z);
    compare(tau, e_tau, "CUDA rnea_jvp tau differs from CPU");
    compare(dtau_out, e_dtau, "CUDA rnea_jvp dtau differs from CPU");
    compare(Mx, e_Mx, "CUDA mass_matvec Mx differs from CPU");
    compare(z, e_z, "CUDA inverse_mass_matvec z differs from CPU");
}

// Mimic model: rnea_jvp and aba_jvp (the external force doubling as its own tangent), mass_matvec,
// and inverse_mass_matvec. aba_jvp()'s dtau tangent doubles as inverse_mass_matvec()'s x input
// (same role, see articulus::inverse_mass_matvec_mimic_kernel); mass_matvec()'s x is the separate
// da/x direction.
template <class T> void test_cuda_mimic_jvp(bool floating = false)
{
    articulus_test::cuda_mimic::MimicBatch<T> m(floating);
    const int nv = m.model.nv();
    constexpr int batch_size = articulus_test::cuda_mimic::MimicBatch<T>::batch_size;
    articulus::Workspace<T> workspace(m.model);
    articulus::JvpWorkspace<T> jvp(m.model);
    std::vector<T> e_rnea_jvp_tau(static_cast<std::size_t>(nv) * batch_size),
        e_rnea_jvp_dtau(e_rnea_jvp_tau), e_aba_jvp_a(e_rnea_jvp_tau), e_aba_jvp_da(e_rnea_jvp_tau),
        e_mass_matvec_Mx(e_rnea_jvp_tau), e_inverse_mass_matvec_z(e_rnea_jvp_tau);
    for (int environment = 0; environment < batch_size; ++environment) {
        const auto& q = m.q[environment];
        const auto& v = m.v[environment];
        const auto& external = m.external_env[environment];
        std::vector<T> rnea_jvp_tau(static_cast<std::size_t>(nv)), rnea_jvp_dtau(rnea_jvp_tau),
            aba_jvp_a(rnea_jvp_tau), aba_jvp_da(rnea_jvp_tau), mass_matvec_Mx(rnea_jvp_tau),
            inverse_mass_matvec_z(rnea_jvp_tau);
        articulus::rnea_jvp(m.model, workspace, jvp, q.data(), v.data(), m.a[environment].data(),
            m.dq[environment].data(), m.dv[environment].data(), m.x[environment].data(),
            external.data(), external.data(), rnea_jvp_tau.data(), rnea_jvp_dtau.data());
        articulus::aba_jvp(m.model, workspace, jvp, q.data(), v.data(), m.tau[environment].data(),
            m.dq[environment].data(), m.dv[environment].data(), m.dtau[environment].data(),
            external.data(), external.data(), aba_jvp_a.data(), aba_jvp_da.data());
        articulus::mass_matvec(
            m.model, workspace, jvp, q.data(), m.x[environment].data(), mass_matvec_Mx.data());
        articulus::inverse_mass_matvec(m.model, workspace, jvp, q.data(),
            m.dtau[environment].data(), inverse_mass_matvec_z.data());
        m.scatter(e_rnea_jvp_tau, rnea_jvp_tau, environment);
        m.scatter(e_rnea_jvp_dtau, rnea_jvp_dtau, environment);
        m.scatter(e_aba_jvp_a, aba_jvp_a, environment);
        m.scatter(e_aba_jvp_da, aba_jvp_da, environment);
        m.scatter(e_mass_matvec_Mx, mass_matvec_Mx, environment);
        m.scatter(e_inverse_mass_matvec_z, inverse_mass_matvec_z, environment);
    }

    // aba_jvp() must run before rnea_jvp() since both legitimately share
    // a_data()/tau_data() with the primal algorithms (see articulus::cuda::aba_jvp's
    // docs); restore the original (q, v, a, tau) before rnea_jvp()/mass_matvec()/
    // inverse_mass_matvec() run.
    m.batch.upload_dq(m.dq_batch);
    m.batch.upload_dv(m.dv_batch);
    m.batch.upload_da(m.x_batch);
    m.batch.upload_dtau(m.dtau_batch);
    m.batch.upload_external_force_tangent(m.external);
    articulus::cuda::aba_jvp(m.device_model, m.batch);
    m.sync();
    std::vector<T> aba_jvp_a_batch, aba_jvp_da_batch;
    m.batch.download(m.batch.a_data(), aba_jvp_a_batch);
    m.batch.download(m.batch.aba_jvp_da_device(), aba_jvp_da_batch);
    m.compare(aba_jvp_a_batch, e_aba_jvp_a, "CUDA mimic aba_jvp a differs from CPU");
    m.compare(aba_jvp_da_batch, e_aba_jvp_da, "CUDA mimic aba_jvp da differs from CPU");

    m.batch.upload_state(m.state);
    m.batch.upload_tau(m.state);
    articulus::cuda::rnea_jvp(m.device_model, m.batch);
    articulus::cuda::mass_matvec(m.device_model, m.batch);
    articulus::cuda::inverse_mass_matvec(m.device_model, m.batch);
    m.sync();
    std::vector<T> rnea_jvp_tau_batch, rnea_jvp_dtau_batch, mass_matvec_Mx_batch,
        inverse_mass_matvec_z_batch;
    m.batch.download(m.batch.tau_data(), rnea_jvp_tau_batch);
    m.batch.download(m.batch.rnea_jvp_dtau_device(), rnea_jvp_dtau_batch);
    m.batch.download(m.batch.mass_matvec_Mx_device(), mass_matvec_Mx_batch);
    m.batch.download(m.batch.inverse_mass_matvec_z_device(), inverse_mass_matvec_z_batch);
    m.compare(rnea_jvp_tau_batch, e_rnea_jvp_tau, "CUDA mimic rnea_jvp tau differs from CPU");
    m.compare(rnea_jvp_dtau_batch, e_rnea_jvp_dtau, "CUDA mimic rnea_jvp dtau differs from CPU");
    m.compare(mass_matvec_Mx_batch, e_mass_matvec_Mx, "CUDA mimic mass_matvec Mx differs from CPU");
    m.compare(inverse_mass_matvec_z_batch, e_inverse_mass_matvec_z,
        "CUDA mimic inverse_mass_matvec z differs from CPU");

    // Single-pass mass_matvec_jvp and inverse_mass_matvec_jvp on mimic models (plain & floating).
    std::vector<T> e_mj_y(e_mass_matvec_Mx.size()), e_mj_dy(e_mass_matvec_Mx.size()),
        e_imj_z(e_mass_matvec_Mx.size()), e_imj_dz(e_mass_matvec_Mx.size());
    for (int environment = 0; environment < batch_size; ++environment) {
        std::vector<T> y(nv), dy(nv), z(nv), dz(nv);
        articulus::detail::mass_matvec_jvp(m.model.view(), workspace, jvp, m.q[environment].data(),
            m.a[environment].data(), m.dq[environment].data(), m.x[environment].data(), y.data(),
            dy.data());
        articulus::detail::inverse_mass_matvec_jvp(m.model.view(), workspace, jvp,
            m.q[environment].data(), m.tau[environment].data(), m.dq[environment].data(),
            m.dtau[environment].data(), z.data(), dz.data());
        m.scatter(e_mj_y, y, environment);
        m.scatter(e_mj_dy, dy, environment);
        m.scatter(e_imj_z, z, environment);
        m.scatter(e_imj_dz, dz, environment);
    }
    m.batch.upload_state(m.state);
    m.batch.upload_tau(m.state);
    articulus::cuda::detail::mass_matvec_jvp(m.device_model, m.batch, nullptr);
    m.sync();
    std::vector<T> mj_y, mj_dy;
    m.batch.download(m.batch.tau_data(), mj_y);
    m.batch.download(m.batch.rnea_jvp_dtau_device(), mj_dy);
    m.compare(mj_y, e_mj_y, "CUDA mimic mass_matvec_jvp y differs from CPU");
    m.compare(mj_dy, e_mj_dy, "CUDA mimic mass_matvec_jvp dy differs from CPU");

    m.batch.upload_state(m.state);
    m.batch.upload_tau(m.state);
    articulus::cuda::detail::inverse_mass_matvec_jvp(m.device_model, m.batch, nullptr);
    m.sync();
    std::vector<T> imj_z, imj_dz;
    m.batch.download(m.batch.a_data(), imj_z);
    m.batch.download(m.batch.aba_jvp_da_device(), imj_dz);
    m.compare(imj_z, e_imj_z, "CUDA mimic inverse_mass_matvec_jvp z differs from CPU");
    m.compare(imj_dz, e_imj_dz, "CUDA mimic inverse_mass_matvec_jvp dz differs from CPU");
}

articulus_test::TestCases cuda_jvp_cases()
{
    return {
        { "jvp_match_scalar<float>", [] { test_cuda_jvp_match_scalar<float>(); } },
        { "jvp_match_scalar<double>", [] { test_cuda_jvp_match_scalar<double>(); } },
        { "mimic<float>", [] { test_cuda_mimic_jvp<float>(); } },
        { "mimic<double>", [] { test_cuda_mimic_jvp<double>(); } },
        { "mimic<float>(floating)", [] { test_cuda_mimic_jvp<float>(true); } },
        { "mimic<double>(floating)", [] { test_cuda_mimic_jvp<double>(true); } },
    };
}
