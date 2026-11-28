#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>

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

// The scalar backend is the oracle (it is validated against finite
// differences in tests/core/property); this isolates the device kernels'
// context, indexing and Batch layout. batch_size is not a multiple of a block
// size, to exercise a partial trailing block.
template <class T> void test_cuda_derivatives_match_scalar()
{
    const articulus::Model<T> model = articulus_test::models::branching_tree<T>();
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();
    const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;

    articulus::BatchState<T> state(model, batch_size);
    articulus::Workspace<T> workspace(model);
    articulus::DerivativeWorkspace<T> derivatives(model);
    std::vector<T> e_dq(nv2 * batch_size), e_dv(nv2 * batch_size), e_minv(nv2 * batch_size),
        e_ddq(nv2 * batch_size), e_ddv(nv2 * batch_size), e_ddtau(nv2 * batch_size);
    std::vector<T> e_acc(static_cast<std::size_t>(nv) * batch_size);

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
        std::vector<T> v(static_cast<std::size_t>(nv)), a(v), tau(v);
        for (int dof = 0; dof < nv; ++dof) {
            v[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
            a[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
            tau[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
            state.v_of(environment)[dof] = v[dof];
            state.a_of(environment)[dof] = a[dof];
            state.tau_of(environment)[dof] = tau[dof];
        }
        for (int coordinate = 0; coordinate < nq; ++coordinate) {
            state.q_of(environment)[coordinate] = q[coordinate];
        }

        std::vector<T> dq(nv2), dv(nv2), minv(nv2), ddq(nv2), ddv(nv2), ddtau(nv2), acc(nv);
        articulus::rnea_derivatives(
            model, workspace, derivatives, q.data(), v.data(), a.data(), dq.data(), dv.data());
        articulus::inverse_mass_matrix(model, workspace, q.data(), minv.data());
        articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(), tau.data(),
            ddq.data(), ddv.data(), ddtau.data(), acc.data());
        for (std::size_t entry = 0; entry < nv2; ++entry) {
            const std::size_t index = environment * nv2 + entry;
            e_dq[index] = dq[entry];
            e_dv[index] = dv[entry];
            e_minv[index] = minv[entry];
            e_ddq[index] = ddq[entry];
            e_ddv[index] = ddv[entry];
            e_ddtau[index] = ddtau[entry];
        }
        for (int dof = 0; dof < nv; ++dof) {
            e_acc[static_cast<std::size_t>(environment) * nv + dof] = acc[dof];
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    batch.upload_state(state);
    batch.upload_tau(state);

    const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
    const auto compare
        = [&](const std::vector<T>& actual, const std::vector<T>& expected, const char* message) {
              for (std::size_t index = 0; index < expected.size(); ++index) {
                  expect_near(actual[index], expected[index], tolerance, message);
              }
          };

    std::vector<T> dq(e_dq.size()), dv(e_dv.size()), minv(e_minv.size()), ddq(e_ddq.size()),
        ddv(e_ddv.size()), ddtau(e_ddtau.size());
    articulus::cuda::rnea_derivatives(device_model, batch);
    articulus::cuda::inverse_mass_matrix(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA derivative synchronization");
    batch.download_rnea_derivatives(dq, dv);
    batch.download_inverse_mass_matrix(minv);
    compare(dq, e_dq, "CUDA dtau/dq differs from CPU");
    compare(dv, e_dv, "CUDA dtau/dv differs from CPU");
    compare(minv, e_minv, "CUDA Minv differs from CPU");

    std::vector<T> crba_mass(e_dq.size()), rnea_mass(e_dq.size());
    articulus::cuda::crba(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA CRBA synchronization");
    batch.download_mass_matrix(crba_mass);
    articulus::cuda::rnea_derivatives(device_model, batch, true);
    articulus::cuda::detail::check(
        cudaDeviceSynchronize(), "CUDA rnea_derivatives(with_mass) synchronization");
    batch.download_rnea_derivatives(dq, dv);
    batch.download_mass_matrix(rnea_mass);
    compare(dq, e_dq, "CUDA dtau/dq (with M) differs from CPU");
    compare(dv, e_dv, "CUDA dtau/dv (with M) differs from CPU");
    compare(rnea_mass, crba_mass, "CUDA rnea_derivatives mass matrix differs from CRBA");

    articulus::cuda::aba_derivatives(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA ABA-derivative synchronization");
    batch.download_aba_derivatives(ddq, ddv, ddtau);
    compare(ddtau, e_ddtau, "CUDA da/dtau differs from CPU");
    compare(ddq, e_ddq, "CUDA da/dq differs from CPU");
    compare(ddv, e_ddv, "CUDA da/dv differs from CPU");
    articulus::BatchState<T> accelerations(model, batch_size);
    batch.download_accelerations(accelerations);
    for (int dof = 0; dof < nv; ++dof) {
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_near(accelerations.a_of(environment)[dof],
                e_acc[static_cast<std::size_t>(environment) * nv + dof], tolerance,
                "CUDA ABA-derivative acceleration differs from CPU");
        }
    }
}

// Mimic model: rnea_derivatives and aba_derivatives (with its primal acceleration), external forces
// applied.
template <class T> void test_cuda_mimic_derivatives(bool floating = false)
{
    articulus_test::cuda_mimic::MimicBatch<T> m(floating);
    const int nv = m.model.nv();
    constexpr int batch_size = articulus_test::cuda_mimic::MimicBatch<T>::batch_size;
    const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;
    articulus::Workspace<T> workspace(m.model);
    articulus::DerivativeWorkspace<T> derivatives(m.model);
    std::vector<T> e_dq(nv2 * batch_size), e_dv(e_dq), e_mass(e_dq), e_ddq(e_dq), e_ddv(e_dq),
        e_ddtau(e_dq);
    std::vector<T> e_acc(static_cast<std::size_t>(nv) * batch_size);
    for (int environment = 0; environment < batch_size; ++environment) {
        const auto& q = m.q[environment];
        const auto& v = m.v[environment];
        const auto& external = m.external_env[environment];
        std::vector<T> dq(nv2), dv(nv2), mass(nv2), ddq(nv2), ddv(nv2), ddtau(nv2),
            acc(static_cast<std::size_t>(nv));
        articulus::rnea_derivatives(m.model, workspace, derivatives, q.data(), v.data(),
            m.a[environment].data(), external.data(), dq.data(), dv.data(), mass.data());
        articulus::aba_derivatives(m.model, workspace, derivatives, q.data(), v.data(),
            m.tau[environment].data(), external.data(), ddq.data(), ddv.data(), ddtau.data(),
            acc.data());
        m.scatter(e_dq, dq, environment);
        m.scatter(e_dv, dv, environment);
        m.scatter(e_mass, mass, environment);
        m.scatter(e_ddq, ddq, environment);
        m.scatter(e_ddv, ddv, environment);
        m.scatter(e_ddtau, ddtau, environment);
        m.scatter(e_acc, acc, environment);
    }
    std::vector<T> dq(e_dq.size()), dv(e_dv.size()), mass(e_mass.size()), ddq(e_ddq.size()),
        ddv(e_ddv.size()), ddtau(e_ddtau.size());
    articulus::cuda::rnea_derivatives(m.device_model, m.batch, true);
    m.sync();
    m.batch.download_rnea_derivatives(dq, dv);
    m.batch.download_mass_matrix(mass);
    m.compare(dq, e_dq, "CUDA mimic dtau/dq differs from CPU");
    m.compare(dv, e_dv, "CUDA mimic dtau/dv differs from CPU");
    m.compare(mass, e_mass, "CUDA mimic rnea_derivatives mass differs from CPU");

    m.batch.upload_state(m.state);
    articulus::cuda::aba_derivatives(m.device_model, m.batch);
    m.sync();
    m.batch.download_aba_derivatives(ddq, ddv, ddtau);
    m.compare(ddtau, e_ddtau, "CUDA mimic da/dtau differs from CPU");
    m.compare(ddq, e_ddq, "CUDA mimic da/dq differs from CPU");
    m.compare(ddv, e_ddv, "CUDA mimic da/dv differs from CPU");
    articulus::BatchState<T> acceleration_state(m.model, batch_size);
    m.batch.download_accelerations(acceleration_state);
    for (int dof = 0; dof < nv; ++dof) {
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_near(acceleration_state.a_of(environment)[dof],
                e_acc[static_cast<std::size_t>(environment) * nv + dof],
                articulus_test::cuda_mimic::MimicBatch<T>::tolerance,
                "CUDA mimic ABA-derivative acceleration differs from CPU");
        }
    }
}

template <class T> void test_cuda_far_from_origin_invariance()
{
    articulus::Model<T> model;
    model.add_root();
    const auto base_I
        = articulus::SpatialInertia<T>::from_com(T(6.0), { T(0.02), T(-0.01), T(0.03) },
            articulus::Mat3<T> { T(0.08), T(0.002), T(-0.001), T(0.002), T(0.12), T(0.003),
                T(-0.001), T(0.003), T(0.15) });
    const auto link_I = articulus::SpatialInertia<T>::from_com(T(1.2), { T(0), T(0), T(-0.15) },
        articulus::Mat3<T> {
            T(0.015), T(0.001), T(0), T(0.001), T(0.016), T(0.001), T(0), T(0.001), T(0.004) });
    const int base = model.add_body(
        "base", 0, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity(), base_I);
    const int hip = model.add_body("hip", base,
        articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
        articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.2), T(0.12), T(-0.05) } }, link_I);
    model.add_body("knee", hip, articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
        articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.25) } }, link_I);
    model = model.with_gravity({ T(0), T(0), T(-9.81) });

    constexpr int batch_size = 8;
    const int nv = model.nv();
    const std::size_t nn = static_cast<std::size_t>(nv) * nv;
    articulus::BatchState<T> state(model, batch_size);
    const auto quat = articulus::Quaternion<T>::exp({ T(0.3), T(-0.4), T(0.5) });
    for (int r = 0; r < batch_size; ++r) {
        T* qr = state.q_of(r);
        qr[0] = quat.w;
        qr[1] = quat.x;
        qr[2] = quat.y;
        qr[3] = quat.z;
        qr[4] = r == 0 ? T(0) : T(50) * T(r);
        qr[5] = r == 0 ? T(0) : T(-80) * T(r);
        qr[6] = r == 0 ? T(0) : T(120) * T(r);
        qr[7] = T(0.4);
        qr[8] = T(-0.7);
        for (int i = 0; i < nv; ++i) {
            state.v_of(r)[i] = T(0.3) * std::sin(T(i + 1));
            state.a_of(r)[i] = T(0.5) * std::cos(T(2 * i + 1));
            state.tau_of(r)[i] = T(1.2) * std::sin(T(3 * i + 2));
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    batch.upload_state(state);
    batch.upload_tau(state);

    std::vector<T> M(nn * batch_size), Minv(nn * batch_size), C(nn * batch_size),
        dq(nn * batch_size), dv(nn * batch_size), ddq(nn * batch_size), ddv(nn * batch_size),
        ddtau(nn * batch_size);

    articulus::cuda::crba(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA far-origin CRBA sync");
    batch.download_mass_matrix(M);

    articulus::cuda::inverse_mass_matrix(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA far-origin Minv sync");
    batch.download_inverse_mass_matrix(Minv);

    articulus::cuda::coriolis_matrix(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA far-origin Coriolis sync");
    articulus::cuda::detail::check(
        cudaMemcpy(C.data(), batch.dtau_dq_device(), C.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "CUDA far-origin Coriolis download");

    articulus::cuda::rnea_derivatives(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA far-origin RNEA-deriv sync");
    batch.download_rnea_derivatives(dq, dv);

    articulus::cuda::aba_derivatives(device_model, batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA far-origin ABA-deriv sync");
    batch.download_aba_derivatives(ddq, ddv, ddtau);

    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-13;
    const auto check_robot_major = [&](const std::vector<T>& data, const char* label) {
        double max_ref = 1.0;
        for (std::size_t entry = 0; entry < nn; ++entry) {
            max_ref = std::max(max_ref, std::abs(double(data[entry])));
        }
        for (int r = 1; r < batch_size; ++r) {
            for (std::size_t entry = 0; entry < nn; ++entry) {
                expect_near(data[static_cast<std::size_t>(r) * nn + entry], data[entry],
                    static_cast<T>(tol * max_ref), label);
            }
        }
    };
    check_robot_major(M, "CUDA far-from-origin crba");
    check_robot_major(Minv, "CUDA far-from-origin inverse_mass_matrix");
    check_robot_major(C, "CUDA far-from-origin coriolis_matrix");
    check_robot_major(dq, "CUDA far-from-origin rnea_derivatives dtau/dq");
    check_robot_major(dv, "CUDA far-from-origin rnea_derivatives dtau/dv");
    check_robot_major(ddq, "CUDA far-from-origin aba_derivatives da/dq");
    check_robot_major(ddv, "CUDA far-from-origin aba_derivatives da/dv");
    check_robot_major(ddtau, "CUDA far-from-origin aba_derivatives da/dtau");
}

articulus_test::TestCases cuda_derivatives_cases()
{
    return {
        { "derivatives_match_scalar<float>", [] { test_cuda_derivatives_match_scalar<float>(); } },
        { "derivatives_match_scalar<double>",
            [] { test_cuda_derivatives_match_scalar<double>(); } },
        { "mimic<float>", [] { test_cuda_mimic_derivatives<float>(); } },
        { "mimic<double>", [] { test_cuda_mimic_derivatives<double>(); } },
        { "mimic<float>(floating)", [] { test_cuda_mimic_derivatives<float>(true); } },
        { "mimic<double>(floating)", [] { test_cuda_mimic_derivatives<double>(true); } },
        { "far_from_origin_invariance<float>",
            [] { test_cuda_far_from_origin_invariance<float>(); } },
        { "far_from_origin_invariance<double>",
            [] { test_cuda_far_from_origin_invariance<double>(); } },
    };
}
