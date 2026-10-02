#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/mass_matrix_inverse_jvp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
using articulus_test::expect_near;

namespace
{

    // Same shape as derivatives_tests.cu's own test model: a revolute, a spherical joint
    // and a floating (SE3) body below it, plus a sibling branch and a fixed body in the
    // middle of a chain.
    template <class T> articulus::Model<T> make_test_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia
            = articulus::SpatialInertia<T>::from_com(T(2.0), { T(0.1), T(-0.05), T(0.2) },
                articulus::Mat3<T> {
                    T(0.8), T(0.02), T(0.01), T(0.02), T(0.9), T(0.03), T(0.01), T(0.03), T(1.1) });
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0.1) } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.05) }), { T(0.4), T(0.1), T(0) } },
            inertia);
        model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(-0.15), T(0.1), T(0.2) }), { T(0.2), T(-0.1), T(0.3) } },
            inertia);
        const int side = model.add_body("side", hinge,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.2), T(0), T(-0.1) }), { T(-0.2), T(0.1), T(0.1) } },
            inertia);
        const int fixed = model.add_body("fixed", side, articulus::JointModel<T>::fixed(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.1), T(0.2), T(0) } }, inertia);
        model.add_body("tip", fixed, articulus::JointModel<T>::revolute({ T(1), T(0), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0.2), T(0.1) } }, inertia);
        model.set_gravity({ T(0.7), T(-1.1), T(-9.2) });
        return model;
    }

} // namespace

// The scalar backend is the oracle; this isolates the device kernels' context, indexing
// and Batch layout. aba_jvp()/rnea_jvp() legitimately share a_data()/tau_data() with the
// primal algorithms (see articulus::cuda::aba_jvp's docs): run aba_jvp() first, download
// its results, re-upload the original (q, v, a, tau), then run rnea_jvp()/crba_jvp()/
// mass_matrix_inverse_jvp(). batch_size is not a multiple of a block size, to exercise a
// partial trailing block.
template <class T> void test_cuda_jvp_match_scalar()
{
    const articulus::Model<T> model = make_test_model<T>();
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();

    articulus::BatchState<T> state(model, batch_size);
    articulus::Workspace<T> workspace(model);
    articulus::JvpWorkspace<T> jvp(model);
    std::vector<T> dq(static_cast<std::size_t>(nv) * batch_size), dv(dq), dtau(dq), x(dq);
    std::vector<T> e_tau(dq), e_dtau(dq), e_qddot(dq), e_dqddot(dq), e_Mx(dq), e_Mxinv(dq);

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
            state.v_at(dof)[environment] = v[dof];
            state.a_at(dof)[environment] = a[dof];
            state.tau_at(dof)[environment] = tau[dof];
            const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
            dq[idx] = dq_env[static_cast<std::size_t>(dof)];
            dv[idx] = dv_env[static_cast<std::size_t>(dof)];
            dtau[idx] = dtau_env[static_cast<std::size_t>(dof)];
            // crba_jvp's own x reuses da_ (not dtau_), a separate direction.
            x[idx] = T(0.45) * T((dof * 17 + environment * 9) % 12 - 6);
        }
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            state.q_at(coordinate)[environment] = q[coordinate];
        }

        std::vector<T> x_env(static_cast<std::size_t>(nv));
        for (int dof = 0; dof < nv; ++dof) {
            x_env[static_cast<std::size_t>(dof)]
                = x[static_cast<std::size_t>(dof) * batch_size + environment];
        }

        std::vector<T> tau_out(static_cast<std::size_t>(nv)), dtau_out(tau_out);
        articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq_env.data(),
            dv_env.data(), x_env.data(), tau_out.data(), dtau_out.data());
        std::vector<T> qddot(static_cast<std::size_t>(nv)), dqddot(qddot);
        articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq_env.data(),
            dv_env.data(), dtau_env.data(), qddot.data(), dqddot.data());
        std::vector<T> Mx(static_cast<std::size_t>(nv));
        articulus::crba_jvp(model, workspace, jvp, q.data(), x_env.data(), Mx.data());
        std::vector<T> Mxinv(static_cast<std::size_t>(nv));
        // CUDA's Batch reuses dtau_ (not da_/x) as mass_matrix_inverse_jvp's own "x"
        // input, the same role aba_jvp's dtau tangent plays.
        articulus::mass_matrix_inverse_jvp(
            model, workspace, jvp, q.data(), dtau_env.data(), Mxinv.data());

        for (int dof = 0; dof < nv; ++dof) {
            const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
            e_tau[idx] = tau_out[static_cast<std::size_t>(dof)];
            e_dtau[idx] = dtau_out[static_cast<std::size_t>(dof)];
            e_qddot[idx] = qddot[static_cast<std::size_t>(dof)];
            e_dqddot[idx] = dqddot[static_cast<std::size_t>(dof)];
            e_Mx[idx] = Mx[static_cast<std::size_t>(dof)];
            e_Mxinv[idx] = Mxinv[static_cast<std::size_t>(dof)];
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
    std::vector<T> qddot, dqddot;
    batch.download(batch.a_data(), qddot);
    batch.download(batch.aba_jvp_dqddot_device(), dqddot);
    compare(qddot, e_qddot, "CUDA aba_jvp qddot differs from CPU");
    compare(dqddot, e_dqddot, "CUDA aba_jvp dqddot differs from CPU");

    // rnea_jvp() legitimately overwrites tau_data() (same as plain rnea() then aba()):
    // restore the original (q, v, a, tau) this test uploaded before checking it.
    batch.upload_state(state);
    batch.upload_tau(state);
    articulus::cuda::rnea_jvp(device_model, batch);
    articulus::cuda::crba_jvp(device_model, batch);
    articulus::cuda::mass_matrix_inverse_jvp(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA JVP synchronization");

    std::vector<T> tau, dtau_out, Mx, Mxinv;
    batch.download(batch.tau_data(), tau);
    batch.download(batch.rnea_jvp_dtau_device(), dtau_out);
    batch.download(batch.crba_jvp_Mx_device(), Mx);
    batch.download(batch.minv_jvp_Mx_device(), Mxinv);
    compare(tau, e_tau, "CUDA rnea_jvp tau differs from CPU");
    compare(dtau_out, e_dtau, "CUDA rnea_jvp dtau differs from CPU");
    compare(Mx, e_Mx, "CUDA crba_jvp Mx differs from CPU");
    compare(Mxinv, e_Mxinv, "CUDA mass_matrix_inverse_jvp Mx differs from CPU");
}

void run_cuda_jvp_tests()
{
    test_cuda_jvp_match_scalar<float>();
    test_cuda_jvp_match_scalar<double>();
}
