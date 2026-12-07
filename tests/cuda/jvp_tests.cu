#include <articulus/cuda.hpp>

#include "../support/cuda_device_array.hpp"
#include "../support/per_robot_parameters.hpp"
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/configuration_jvp.hpp>
#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/center_of_mass_jvp.hpp>
#include <articulus/algorithm/cuda/centroidal_jvp.hpp>
#include <articulus/algorithm/cuda/coriolis_jvp.hpp>
#include <articulus/algorithm/cuda/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/cuda/energy_jvp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>
#include <articulus/algorithm/cuda/step.hpp>
#include <articulus/algorithm/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/manifold/cuda.hpp>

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

template <class T> void test_cuda_tangent_group_dynamics(bool floating)
{
    const articulus::Model<T> model = articulus_test::cuda_mimic::make_mimic_model<T>(floating);
    const int B = 7;
    const int nv = model.nv();
    const int nq = model.nq();
    const int nb = model.num_bodies();
    const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-10);
    std::mt19937_64 rng(floating ? 0x55aa1234ULL : 0xaa554321ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::vector<T> q(static_cast<std::size_t>(B) * nq);
    for (int b = 0; b < B; ++b) {
        articulus::random_configuration(model, rng, q.data() + static_cast<std::size_t>(b) * nq);
    }
    const std::size_t b_nv = static_cast<std::size_t>(B) * nv;
    std::vector<T> v(b_nv), a(b_nv), tau(b_nv), x(b_nv);
    for (auto& val : v)
        val = static_cast<T>(dist(rng));
    for (auto& val : a)
        val = static_cast<T>(dist(rng));
    for (auto& val : tau)
        val = static_cast<T>(dist(rng));
    for (auto& val : x)
        val = static_cast<T>(dist(rng));
    std::vector<T> ext(static_cast<std::size_t>(B) * nb * 6);
    std::vector<articulus::SpatialForce<T>> ext_sf(static_cast<std::size_t>(B) * nb);
    for (int b = 0; b < B; ++b) {
        for (int body = 0; body < nb; ++body) {
            const std::size_t idx = (static_cast<std::size_t>(b) * nb + body) * 6;
            for (int c = 0; c < 6; ++c) {
                ext[idx + c] = static_cast<T>(0.5 * dist(rng));
            }
            ext_sf[static_cast<std::size_t>(b) * nb + body]
                = { { ext[idx + 0], ext[idx + 1], ext[idx + 2] },
                      { ext[idx + 3], ext[idx + 4], ext[idx + 5] } };
        }
    }

    const auto params = articulus_test::per_robot::make_parameters(model, B);
    std::vector<T> arm(b_nv), damp(b_nv), fric(b_nv), fvel(b_nv);
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < nv; ++i) {
            const std::size_t idx = static_cast<std::size_t>(b) * nv + i;
            arm[idx] = articulus_test::per_robot::varied_armature<T>(i, b);
            damp[idx] = articulus_test::per_robot::varied_damping<T>(i, b);
            fric[idx] = articulus_test::per_robot::varied_friction<T>(i, b);
            fvel[idx] = articulus_test::per_robot::varied_friction_velocity<T>(i, b);
        }
    }

    std::vector<articulus::Model<T>> robot_models;
    std::vector<articulus::Workspace<T>> scalar_ws;
    std::vector<articulus::JvpWorkspace<T>> scalar_jvp;
    robot_models.reserve(static_cast<std::size_t>(B));
    scalar_ws.reserve(static_cast<std::size_t>(B));
    scalar_jvp.reserve(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
        robot_models.push_back(
            articulus_test::per_robot::with_robot_joint_dynamics(params.models[b], b));
        scalar_ws.emplace_back(robot_models.back());
        scalar_jvp.emplace_back(robot_models.back());
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(device_model, B);
    batch.upload_inertias(params.inertias);
    batch.upload_gravity(params.gravity);
    batch.upload_armature(arm);
    batch.upload_damping(damp);
    batch.upload_friction(fric, fvel);

    for (int count : { 1, 3, 5 }) {
        const std::size_t bk_nv = b_nv * static_cast<std::size_t>(count);
        std::vector<T> dq(bk_nv), dv(bk_nv), da(bk_nv), dtau(bk_nv), dx(bk_nv);
        std::vector<T> d_ext(static_cast<std::size_t>(B) * count * nb * 6);
        for (auto& val : dq)
            val = static_cast<T>(dist(rng));
        for (auto& val : dv)
            val = static_cast<T>(dist(rng));
        for (auto& val : da)
            val = static_cast<T>(dist(rng));
        for (auto& val : dtau)
            val = static_cast<T>(dist(rng));
        for (auto& val : dx)
            val = static_cast<T>(dist(rng));
        for (auto& val : d_ext)
            val = static_cast<T>(0.5 * dist(rng));

        articulus_test::DeviceArray<T> d_dq(dq), d_dv(dv), d_da(da), d_dtau(dtau), d_dx(dx),
            d_dext(d_ext);
        articulus_test::DeviceArray<T> d_out(bk_nv), d_out2(bk_nv),
            d_qn(static_cast<std::size_t>(B) * nq), d_vn(b_nv);

        const auto compare
            = [&](const std::vector<T>& got, const std::vector<T>& ref, const char* label) {
                  for (std::size_t i = 0; i < ref.size(); ++i) {
                      articulus_test::expect_near(got[i], ref[i], tol, label);
                  }
              };

        // 1. rnea_jvp
        std::vector<T> ref_p(b_nv), ref_t(bk_nv), got_p(b_nv);
        for (int b = 0; b < B; ++b) {
            const std::size_t b_off = static_cast<std::size_t>(b) * nv;
            const std::size_t g_off = static_cast<std::size_t>(b) * count * nv;
            articulus::rnea_jvp(robot_models[b], scalar_ws[b], scalar_jvp[b],
                q.data() + static_cast<std::size_t>(b) * nq, v.data() + b_off, a.data() + b_off,
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data() + g_off)
                    .with_dv(dv.data() + g_off)
                    .with_da(da.data() + g_off)
                    .with_external_forces(
                        d_ext.data() + static_cast<std::size_t>(b) * count * nb * 6),
                ext_sf.data() + static_cast<std::size_t>(b) * nb, ref_p.data() + b_off,
                ref_t.data() + g_off);
        }
        batch.upload_q(q.data());
        batch.upload_v(v.data());
        batch.upload_a(a.data());
        batch.upload_external_forces(ext);
        articulus::cuda::rnea_jvp(device_model, batch,
            articulus::TangentGroup<T>(count)
                .with_dq(d_dq.data)
                .with_dv(d_dv.data)
                .with_da(d_da.data)
                .with_external_forces(d_dext.data),
            d_out.data);
        batch.download(batch.tau_data(), got_p);
        compare(got_p, ref_p, "CUDA group rnea primal");
        compare(d_out.download(), ref_t, "CUDA group rnea tangent");

        // 2. aba_jvp
        for (int b = 0; b < B; ++b) {
            const std::size_t b_off = static_cast<std::size_t>(b) * nv;
            const std::size_t g_off = static_cast<std::size_t>(b) * count * nv;
            articulus::aba_jvp(robot_models[b], scalar_ws[b], scalar_jvp[b],
                q.data() + static_cast<std::size_t>(b) * nq, v.data() + b_off, tau.data() + b_off,
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data() + g_off)
                    .with_dv(dv.data() + g_off)
                    .with_dtau(dtau.data() + g_off)
                    .with_external_forces(
                        d_ext.data() + static_cast<std::size_t>(b) * count * nb * 6),
                ext_sf.data() + static_cast<std::size_t>(b) * nb, ref_p.data() + b_off,
                ref_t.data() + g_off);
        }
        batch.upload_tau(tau.data());
        articulus::cuda::aba_jvp(device_model, batch,
            articulus::TangentGroup<T>(count)
                .with_dq(d_dq.data)
                .with_dv(d_dv.data)
                .with_dtau(d_dtau.data)
                .with_external_forces(d_dext.data),
            d_out.data);
        batch.download(batch.a_data(), got_p);
        compare(got_p, ref_p, "CUDA group aba primal");
        compare(d_out.download(), ref_t, "CUDA group aba tangent");

        // 3. step_jvp (compare against scalar ABA-JVP + semi-implicit Euler + integrate_jvp)
        const T dt = T(0.01);
        std::vector<T> ref_qn(static_cast<std::size_t>(B) * nq), ref_vn(b_nv), ref_dqn(bk_nv),
            ref_dvn(bk_nv);
        for (int b = 0; b < B; ++b) {
            const std::size_t q_off = static_cast<std::size_t>(b) * nq;
            const std::size_t b_off = static_cast<std::size_t>(b) * nv;
            for (int i = 0; i < nv; ++i) {
                ref_vn[b_off + i] = v[b_off + i] + dt * ref_p[b_off + i];
            }
            for (int j = 0; j < count; ++j) {
                const std::size_t j_off = (static_cast<std::size_t>(b) * count + j) * nv;
                for (int i = 0; i < nv; ++i) {
                    ref_dvn[j_off + i] = dv[j_off + i] + dt * ref_t[j_off + i];
                }
                articulus::integrate_jvp(robot_models[b], q.data() + q_off, ref_vn.data() + b_off,
                    dt, dq.data() + j_off, ref_dvn.data() + j_off, ref_qn.data() + q_off,
                    ref_dqn.data() + j_off);
            }
        }
        articulus::cuda::step_jvp(device_model, batch, dt,
            articulus::TangentGroup<T>(count)
                .with_dq(d_dq.data)
                .with_dv(d_dv.data)
                .with_dtau(d_dtau.data)
                .with_external_forces(d_dext.data),
            d_qn.data, d_vn.data, d_out.data, d_out2.data);
        compare(d_qn.download(), ref_qn, "CUDA group step q_next");
        compare(d_vn.download(), ref_vn, "CUDA group step v_next");
        compare(d_out.download(), ref_dqn, "CUDA group step dq_next");
        compare(d_out2.download(), ref_dvn, "CUDA group step dv_next");

        // 4. nonlinear_effects_jvp
        for (int b = 0; b < B; ++b) {
            const std::size_t b_off = static_cast<std::size_t>(b) * nv;
            const std::size_t g_off = static_cast<std::size_t>(b) * count * nv;
            articulus::nonlinear_effects_jvp(robot_models[b], scalar_ws[b], scalar_jvp[b],
                q.data() + static_cast<std::size_t>(b) * nq, v.data() + b_off,
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data() + g_off)
                    .with_dv(dv.data() + g_off),
                ext_sf.data() + static_cast<std::size_t>(b) * nb, ref_p.data() + b_off,
                ref_t.data() + g_off);
        }
        articulus::cuda::nonlinear_effects_jvp(device_model, batch,
            articulus::TangentGroup<T>(count).with_dq(d_dq.data).with_dv(d_dv.data), d_out.data);
        batch.download(batch.tau_data(), got_p);
        compare(got_p, ref_p, "CUDA group nle primal");
        compare(d_out.download(), ref_t, "CUDA group nle tangent");

        // 5. generalized_gravity_jvp
        for (int b = 0; b < B; ++b) {
            const std::size_t b_off = static_cast<std::size_t>(b) * nv;
            const std::size_t g_off = static_cast<std::size_t>(b) * count * nv;
            articulus::generalized_gravity_jvp(robot_models[b], scalar_ws[b],
                q.data() + static_cast<std::size_t>(b) * nq,
                articulus::TangentGroup<T>(count).with_dq(dq.data() + g_off), ref_p.data() + b_off,
                ref_t.data() + g_off);
        }
        articulus::cuda::generalized_gravity_jvp(
            device_model, batch, articulus::TangentGroup<T>(count).with_dq(d_dq.data), d_out.data);
        batch.download(batch.tau_data(), got_p);
        compare(got_p, ref_p, "CUDA group gravity primal");
        compare(d_out.download(), ref_t, "CUDA group gravity tangent");

        // 6. mass_matvec_jvp & inverse_mass_matvec_jvp
        batch.clear_external_forces();
        auto d_tg_mv = articulus::TangentGroup<T>(count).with_dq(d_dq.data).with_dx(d_dx.data);
        for (int b = 0; b < B; ++b) {
            const std::size_t b_off = static_cast<std::size_t>(b) * nv;
            const std::size_t g_off = static_cast<std::size_t>(b) * count * nv;
            articulus::detail::mass_matvec_jvp(robot_models[b].view(), scalar_ws[b], scalar_jvp[b],
                q.data() + static_cast<std::size_t>(b) * nq, x.data() + b_off,
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data() + g_off)
                    .with_dx(dx.data() + g_off),
                ref_p.data() + b_off, ref_t.data() + g_off);
        }
        batch.upload_a(x.data());
        articulus::cuda::detail::mass_matvec_jvp(device_model, batch, d_tg_mv, d_out.data, nullptr);
        batch.download(batch.tau_data(), got_p);
        compare(got_p, ref_p, "CUDA group mass_matvec primal");
        compare(d_out.download(), ref_t, "CUDA group mass_matvec tangent");

        for (int b = 0; b < B; ++b) {
            const std::size_t b_off = static_cast<std::size_t>(b) * nv;
            const std::size_t g_off = static_cast<std::size_t>(b) * count * nv;
            articulus::detail::inverse_mass_matvec_jvp(robot_models[b].view(), scalar_ws[b],
                scalar_jvp[b], q.data() + static_cast<std::size_t>(b) * nq, x.data() + b_off,
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data() + g_off)
                    .with_dx(dx.data() + g_off),
                ref_p.data() + b_off, ref_t.data() + g_off);
        }
        batch.upload_tau(x.data());
        articulus::cuda::detail::inverse_mass_matvec_jvp(
            device_model, batch, d_tg_mv, d_out.data, nullptr);
        batch.download(batch.a_data(), got_p);
        compare(got_p, ref_p, "CUDA group inv_mass_matvec primal");
        compare(d_out.download(), ref_t, "CUDA group inv_mass_matvec tangent");
    }
}

template <class T> void test_cuda_tangent_group_manifold_and_com()
{
    namespace md = articulus::manifold_detail;
    const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-11);
    constexpr int B = 5;
    constexpr int count = 4;
    const std::size_t total = static_cast<std::size_t>(B) * count;

    // 1. CUDA manifold_jvp_group for SE3 exp + log vs host jvp_group_elem
    {
        std::vector<T> xi_a(B * 6), xi_b(B * 6), dxi_a(total * 6), dxi_b(total * 6);
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < 6; ++d) {
                xi_a[b * 6 + d] = T(0.1) * T((d * 5 + b * 3) % 9 - 4);
                xi_b[b * 6 + d] = T(0.12) * T((d * 7 + b * 2) % 9 - 4);
            }
            for (int j = 0; j < count; ++j) {
                for (int d = 0; d < 6; ++d) {
                    const std::size_t idx = (static_cast<std::size_t>(b) * count + j) * 6 + d;
                    dxi_a[idx] = T(0.15) * T((d * 3 + b * 5 + j * 7) % 11 - 5);
                    dxi_b[idx] = T(0.2) * T((d * 11 + b * 3 + j * 2) % 9 - 4);
                }
            }
        }
        articulus_test::DeviceArray<T> d_xia(xi_a), d_xib(xi_b), d_dxia(dxi_a), d_dxib(dxi_b);
        articulus_test::DeviceArray<T> d_pa(B * 7), d_pb(B * 7), d_ta(total * 6), d_tb(total * 6);
        articulus_test::DeviceArray<T> d_logp(B * 6), d_logt(total * 6);

        articulus::cuda::manifold_jvp_group<T>(articulus::cuda::ManifoldGroup::se3,
            md::JvpGroupOp::exp, d_pa.data, d_ta.data, d_xia.data, nullptr, d_dxia.data, nullptr, B,
            count, nullptr);
        articulus::cuda::manifold_jvp_group<T>(articulus::cuda::ManifoldGroup::se3,
            md::JvpGroupOp::exp, d_pb.data, d_tb.data, d_xib.data, nullptr, d_dxib.data, nullptr, B,
            count, nullptr);
        articulus::cuda::manifold_jvp_group<T>(articulus::cuda::ManifoldGroup::se3,
            md::JvpGroupOp::log, d_logp.data, d_logt.data, d_pa.data, d_pb.data, d_ta.data,
            d_tb.data, B, count, nullptr);
        cudaDeviceSynchronize();

        std::vector<T> ref_pa(B * 7), ref_pb(B * 7), ref_ta(total * 6), ref_tb(total * 6);
        std::vector<T> ref_logp(B * 6), ref_logt(total * 6);
        for (int b = 0; b < B; ++b) {
            md::se3_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, ref_pa.data(), ref_ta.data(),
                xi_a.data(), nullptr, dxi_a.data(), nullptr);
            md::se3_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, ref_pb.data(), ref_tb.data(),
                xi_b.data(), nullptr, dxi_b.data(), nullptr);
            md::se3_jvp_group_elem<T>(md::JvpGroupOp::log, b, count, ref_logp.data(),
                ref_logt.data(), ref_pa.data(), ref_pb.data(), ref_ta.data(), ref_tb.data());
        }
        auto got_logp = d_logp.download();
        auto got_logt = d_logt.download();
        for (std::size_t i = 0; i < ref_logp.size(); ++i) {
            expect_near(got_logp[i], ref_logp[i], tol, "CUDA manifold log6 primal");
        }
        for (std::size_t i = 0; i < ref_logt.size(); ++i) {
            expect_near(got_logt[i], ref_logt[i], tol, "CUDA manifold log6 tangent");
        }
    }

    // 2. CUDA fused center_of_mass_jvp(q, v, a) grouped vs flat
    {
        const articulus::Model<T> model = articulus_test::models::branching_tree<T>();
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::cuda::DeviceModel<T> dm(model);
        articulus::cuda::Batch<T> batch(dm, B);
        articulus::cuda::Batch<T> batch_flat(dm, static_cast<int>(total));

        std::vector<T> q(B * nq), v(B * nv), a(B * nv), dq(total * nv), dv(total * nv),
            da(total * nv);
        std::vector<T> q_rep(total * nq), v_rep(total * nv), a_rep(total * nv);
        for (int b = 0; b < B; ++b) {
            articulus::neutral(model, q.data() + static_cast<std::size_t>(b) * nq);
            q[static_cast<std::size_t>(b) * nq] = T(0.1) * T(b + 1);
            for (int d = 0; d < nv; ++d) {
                v[b * nv + d] = T(0.1) * T((d * 5 + b * 3) % 9 - 4);
                a[b * nv + d] = T(0.15) * T((d * 3 + b * 7) % 11 - 5);
            }
            for (int j = 0; j < count; ++j) {
                std::copy_n(q.data() + b * nq, nq, q_rep.data() + (b * count + j) * nq);
                std::copy_n(v.data() + b * nv, nv, v_rep.data() + (b * count + j) * nv);
                std::copy_n(a.data() + b * nv, nv, a_rep.data() + (b * count + j) * nv);
                for (int d = 0; d < nv; ++d) {
                    const std::size_t idx = (static_cast<std::size_t>(b) * count + j) * nv + d;
                    dq[idx] = T(0.2) * T((d * 7 + b * 2 + j * 5) % 11 - 5);
                    dv[idx] = T(0.15) * T((d * 3 + b * 5 + j * 7) % 9 - 4);
                    da[idx] = T(0.25) * T((d * 11 + b * 3 + j * 2) % 13 - 6);
                }
            }
        }
        batch.upload_q(q.data());
        batch.upload_v(v.data());
        batch.upload_a(a.data());
        batch_flat.upload_q(q_rep.data());
        batch_flat.upload_v(v_rep.data());
        batch_flat.upload_a(a_rep.data());

        articulus_test::DeviceArray<T> d_dq(dq), d_dv(dv), d_da(da);
        articulus_test::DeviceArray<T> com_g(B * 3), vel_g(B * 3), acc_g(B * 3);
        articulus_test::DeviceArray<T> dcom_g(total * 3), dvel_g(total * 3), dacc_g(total * 3);
        articulus_test::DeviceArray<T> com_f(total * 3), vel_f(total * 3), acc_f(total * 3);
        articulus_test::DeviceArray<T> dcom_f(total * 3), dvel_f(total * 3), dacc_f(total * 3);

        articulus::cuda::center_of_mass_jvp(dm, batch,
            articulus::TangentGroup<T>(count).with_dq(d_dq.data).with_dv(d_dv.data).with_da(
                d_da.data),
            com_g.data, dcom_g.data, vel_g.data, dvel_g.data, acc_g.data, dacc_g.data, nullptr);
        articulus::cuda::center_of_mass_jvp(dm, batch_flat,
            articulus::TangentGroup<T>(1).with_dq(d_dq.data).with_dv(d_dv.data).with_da(d_da.data),
            com_f.data, dcom_f.data, vel_f.data, dvel_f.data, acc_f.data, dacc_f.data, nullptr);
        cudaDeviceSynchronize();

        auto h_dcom_g = dcom_g.download(), h_dcom_f = dcom_f.download();
        auto h_dvel_g = dvel_g.download(), h_dvel_f = dvel_f.download();
        auto h_dacc_g = dacc_g.download(), h_dacc_f = dacc_f.download();
        for (std::size_t i = 0; i < total * 3; ++i) {
            expect_near(h_dcom_g[i], h_dcom_f[i], tol, "CUDA fused CoM dcom");
            expect_near(h_dvel_g[i], h_dvel_f[i], tol, "CUDA fused CoM dvel");
            expect_near(h_dacc_g[i], h_dacc_f[i], tol, "CUDA fused CoM dacc");
        }
    }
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
        { "tangent_group<float>(fixed)", [] { test_cuda_tangent_group_dynamics<float>(false); } },
        { "tangent_group<double>(fixed)", [] { test_cuda_tangent_group_dynamics<double>(false); } },
        { "tangent_group<double>(floating)",
            [] { test_cuda_tangent_group_dynamics<double>(true); } },
        { "tangent_group_manifold_and_com<float>",
            [] { test_cuda_tangent_group_manifold_and_com<float>(); } },
        { "tangent_group_manifold_and_com<double>",
            [] { test_cuda_tangent_group_manifold_and_com<double>(); } },
    };
}
