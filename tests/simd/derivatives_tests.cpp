#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/coriolis.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_derivatives
{

    template <class T, int Width> void test_derivatives_match_scalar()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> a(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> tau(static_cast<std::size_t>(nv) * batch_size);
        articulus::Workspace<T> scalar_workspace(model);
        articulus::DerivativeWorkspace<T> scalar_derivatives(model);

        std::vector<std::vector<T>> expected_dq(batch_size), expected_dv(batch_size),
            expected_minv(batch_size), expected_ddq(batch_size), expected_ddv(batch_size),
            expected_ddtau(batch_size), expected_acc(batch_size);

        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            std::vector<T> q_env(static_cast<std::size_t>(nq));
            articulus::neutral(model, q_env.data());
            const auto ball_rotation = articulus::Quaternion<T>::exp(
                { T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
            const auto free_rotation = articulus::Quaternion<T>::exp(
                { T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
            q_env[0] = T(0.1) * scale;
            q_env[1] = ball_rotation.w;
            q_env[2] = ball_rotation.x;
            q_env[3] = ball_rotation.y;
            q_env[4] = ball_rotation.z;
            q_env[5] = free_rotation.w;
            q_env[6] = free_rotation.x;
            q_env[7] = free_rotation.y;
            q_env[8] = free_rotation.z;
            q_env[9] = T(0.03) * scale;
            q_env[10] = T(-0.02) * scale;
            q_env[11] = T(0.01) * scale;
            q_env[12] = T(-0.2) * scale;
            q_env[13] = T(0.15) * scale;

            std::vector<T> v_env(static_cast<std::size_t>(nv)), a_env(v_env), tau_env(v_env);
            for (int dof = 0; dof < nv; ++dof) {
                v_env[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
                a_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
                tau_env[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(environment) * nq + coordinate] = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                v[static_cast<std::size_t>(environment) * nv + dof] = v_env[dof];
                a[static_cast<std::size_t>(environment) * nv + dof] = a_env[dof];
                tau[static_cast<std::size_t>(environment) * nv + dof] = tau_env[dof];
            }

            expected_dq[environment].resize(nv2);
            expected_dv[environment].resize(nv2);
            expected_minv[environment].resize(nv2);
            expected_ddq[environment].resize(nv2);
            expected_ddv[environment].resize(nv2);
            expected_ddtau[environment].resize(nv2);
            expected_acc[environment].resize(nv);
            articulus::rnea_derivatives(model, scalar_workspace, scalar_derivatives, q_env.data(),
                v_env.data(), a_env.data(), expected_dq[environment].data(),
                expected_dv[environment].data());
            articulus::inverse_mass_matrix(
                model, scalar_workspace, q_env.data(), expected_minv[environment].data());
            articulus::aba_derivatives(model, scalar_workspace, scalar_derivatives, q_env.data(),
                v_env.data(), tau_env.data(), expected_ddq[environment].data(),
                expected_ddv[environment].data(), expected_ddtau[environment].data(),
                expected_acc[environment].data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> dq(nv2 * batch_size, T(1e30)), dv(nv2 * batch_size, T(-1e30)),
            minv(nv2 * batch_size, T(1e30)), ddq(nv2 * batch_size, T(1e30)),
            ddv(nv2 * batch_size, T(1e30)), ddtau(nv2 * batch_size, T(1e30));
        std::vector<T> acc(static_cast<std::size_t>(nv) * batch_size);
        articulus::simd::rnea_derivatives(
            model, workspace, q.data(), v.data(), a.data(), dq.data(), dv.data());
        std::vector<T> dq_m(nv2 * batch_size, T(1e30)), dv_m(nv2 * batch_size, T(-1e30)),
            mass(nv2 * batch_size, T(1e30));
        articulus::simd::rnea_derivatives(model, workspace, q.data(), v.data(), a.data(),
            static_cast<const T*>(nullptr), dq_m.data(), dv_m.data(), mass.data());
        articulus::simd::inverse_mass_matrix(model, workspace, q.data(), minv.data());
        articulus::simd::aba_derivatives(model, workspace, q.data(), v.data(), tau.data(),
            ddq.data(), ddv.data(), ddtau.data(), acc.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        const auto at = [&](const std::vector<T>& values, int row, int column, int environment) {
            return values[(static_cast<std::size_t>(environment) * nv + row) * nv + column];
        };
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_env(static_cast<std::size_t>(nq)), crba_m(nv2);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_env[coordinate] = q[static_cast<std::size_t>(environment) * nq + coordinate];
            }
            articulus::crba(model, scalar_workspace, q_env.data(), crba_m.data());
            for (int row = 0; row < nv; ++row) {
                for (int column = 0; column < nv; ++column) {
                    const std::size_t index = static_cast<std::size_t>(row) * nv + column;
                    expect_near(at(dq, row, column, environment), expected_dq[environment][index],
                        tolerance, "SIMD dtau/dq does not match scalar");
                    expect_near(at(dv, row, column, environment), expected_dv[environment][index],
                        tolerance, "SIMD dtau/dv does not match scalar");
                    expect_near(at(dq_m, row, column, environment), expected_dq[environment][index],
                        tolerance, "SIMD dtau/dq (with M) does not match scalar");
                    expect_near(at(dv_m, row, column, environment), expected_dv[environment][index],
                        tolerance, "SIMD dtau/dv (with M) does not match scalar");
                    expect_near(at(mass, row, column, environment), crba_m[index], tolerance,
                        "SIMD rnea_derivatives mass matrix does not match CRBA");
                    expect_near(at(minv, row, column, environment),
                        expected_minv[environment][index], tolerance,
                        "SIMD Minv does not match scalar");
                    expect_near(at(ddq, row, column, environment), expected_ddq[environment][index],
                        tolerance, "SIMD da/dq does not match scalar");
                    expect_near(at(ddv, row, column, environment), expected_ddv[environment][index],
                        tolerance, "SIMD da/dv does not match scalar");
                    expect_near(at(ddtau, row, column, environment),
                        expected_ddtau[environment][index], tolerance,
                        "SIMD da/dtau does not match scalar");
                }
            }
            for (int dof = 0; dof < nv; ++dof) {
                expect_near(acc[static_cast<std::size_t>(environment) * nv + dof],
                    expected_acc[environment][dof], tolerance,
                    "SIMD ABA-derivative acceleration does not match scalar");
            }
        }
    }

    // Mimic model: rnea_derivatives and aba_derivatives (with its primal acceleration), external
    // forces applied.
    template <class T, int Width> void test_mimic_derivatives(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int batch_size = Width + 1;
        const int nv = model.nv();
        const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<T> dq_dense(nv2 * batch_size), dv_dense(dq_dense), mass_dense(dq_dense),
            ddq(dq_dense), ddv(dq_dense), ddtau(dq_dense);
        std::vector<T> acc(static_cast<std::size_t>(nv) * batch_size);
        articulus::simd::rnea_derivatives(model, workspace, in.q.data(), in.v.data(), in.a.data(),
            in.external.data(), dq_dense.data(), dv_dense.data(), mass_dense.data());
        articulus::simd::aba_derivatives(model, workspace, in.q.data(), in.v.data(), in.tau.data(),
            in.external.data(), ddq.data(), ddv.data(), ddtau.data(), acc.data());

        articulus::Workspace<T> scalar_workspace(model);
        articulus::DerivativeWorkspace<T> scalar_derivatives(model);
        std::vector<T> e_dq(dq_dense.size()), e_dv(e_dq), e_mass(e_dq), e_ddq(e_dq), e_ddv(e_dq),
            e_ddtau(e_dq), e_acc(acc.size());
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> dq(nv2), dv(nv2), mass(nv2), dd_q(nv2), dd_v(nv2), dd_tau(nv2),
                a(static_cast<std::size_t>(nv));
            articulus::rnea_derivatives(model, scalar_workspace, scalar_derivatives,
                in.q_env[environment].data(), in.v_env[environment].data(),
                in.a_env[environment].data(), in.external_env[environment].data(), dq.data(),
                dv.data(), mass.data());
            articulus::aba_derivatives(model, scalar_workspace, scalar_derivatives,
                in.q_env[environment].data(), in.v_env[environment].data(),
                in.tau_env[environment].data(), in.external_env[environment].data(), dd_q.data(),
                dd_v.data(), dd_tau.data(), a.data());
            simd_mimic::scatter(e_dq, dq, batch_size, environment);
            simd_mimic::scatter(e_dv, dv, batch_size, environment);
            simd_mimic::scatter(e_mass, mass, batch_size, environment);
            simd_mimic::scatter(e_ddq, dd_q, batch_size, environment);
            simd_mimic::scatter(e_ddv, dd_v, batch_size, environment);
            simd_mimic::scatter(e_ddtau, dd_tau, batch_size, environment);
            simd_mimic::scatter(e_acc, a, batch_size, environment);
        }
        simd_mimic::expect_batched_near(acc, e_acc, "SIMD mimic ABA-derivative primal");
        simd_mimic::expect_batched_near(dq_dense, e_dq, "SIMD mimic dtau/dq");
        simd_mimic::expect_batched_near(dv_dense, e_dv, "SIMD mimic dtau/dv");
        simd_mimic::expect_batched_near(mass_dense, e_mass, "SIMD mimic rnea_derivatives mass");
        simd_mimic::expect_batched_near(ddq, e_ddq, "SIMD mimic da/dq");
        simd_mimic::expect_batched_near(ddv, e_ddv, "SIMD mimic da/dv");
        simd_mimic::expect_batched_near(ddtau, e_ddtau, "SIMD mimic da/dtau");
    }

    template <class T, int Width> void test_far_from_origin_invariance()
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
        const int hip
            = model.add_body("hip", base, articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.2), T(0.12), T(-0.05) } },
                link_I);
        const int knee = model.add_body("knee", hip,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.25) } }, link_I);
        model.add_frame("foot", knee,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.25) } });
        model = model.with_gravity({ T(0), T(0), T(-9.81) });

        // Put origin and far-from-origin robots in different lanes of the same SIMD pack.
        const int batch = Width + 2;
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t nn = static_cast<std::size_t>(nv) * nv;
        std::vector<T> q(static_cast<std::size_t>(nq) * batch, T(0)),
            v(static_cast<std::size_t>(nv) * batch), a(static_cast<std::size_t>(nv) * batch),
            tau(static_cast<std::size_t>(nv) * batch);
        const auto quat = articulus::Quaternion<T>::exp({ T(0.3), T(-0.4), T(0.5) });
        for (int r = 0; r < batch; ++r) {
            T* qr = q.data() + static_cast<std::size_t>(r) * nq;
            qr[0] = quat.w;
            qr[1] = quat.x;
            qr[2] = quat.y;
            qr[3] = quat.z;
            if (r > 0) {
                qr[4] = T(50) * T(r);
                qr[5] = T(-80) * T(r);
                qr[6] = T(120) * T(r);
            }
            qr[7] = T(0.4);
            qr[8] = T(-0.7);
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(r) * nv + i] = T(0.3) * std::sin(T(i + 1));
                a[static_cast<std::size_t>(r) * nv + i] = T(0.5) * std::cos(T(2 * i + 1));
                tau[static_cast<std::size_t>(r) * nv + i] = T(1.2) * std::sin(T(3 * i + 2));
            }
        }

        articulus::simd::Workspace<T, Width> ws(model, batch, 2);
        std::vector<T> M(nn * batch), Minv(nn * batch), C(nn * batch), dq(nn * batch),
            dv(nn * batch), ddq(nn * batch), ddv(nn * batch), ddtau(nn * batch),
            acc(static_cast<std::size_t>(nv) * batch);
        articulus::simd::crba(model, ws, q.data(), M.data());
        articulus::simd::inverse_mass_matrix(model, ws, q.data(), Minv.data());
        articulus::simd::coriolis_matrix(model, ws, q.data(), v.data(), C.data());
        articulus::simd::rnea_derivatives(
            model, ws, q.data(), v.data(), a.data(), dq.data(), dv.data());
        articulus::simd::aba_derivatives(model, ws, q.data(), v.data(), tau.data(), ddq.data(),
            ddv.data(), ddtau.data(), acc.data());

        const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-13;
        const auto check_batch = [&](const std::vector<T>& data, const char* label) {
            double max_ref = 1.0;
            for (std::size_t i = 0; i < nn; ++i) {
                max_ref = std::max(max_ref, std::abs(double(data[i])));
            }
            for (int r = 1; r < batch; ++r) {
                for (std::size_t i = 0; i < nn; ++i) {
                    expect_near(data[static_cast<std::size_t>(r) * nn + i], data[i],
                        static_cast<T>(tol * max_ref), label);
                }
            }
        };
        check_batch(M, "SIMD far-from-origin crba");
        check_batch(Minv, "SIMD far-from-origin inverse_mass_matrix");
        check_batch(C, "SIMD far-from-origin coriolis_matrix");
        check_batch(dq, "SIMD far-from-origin rnea_derivatives dtau/dq");
        check_batch(dv, "SIMD far-from-origin rnea_derivatives dtau/dv");
        check_batch(ddq, "SIMD far-from-origin aba_derivatives da/dq");
        check_batch(ddv, "SIMD far-from-origin aba_derivatives da/dv");
        check_batch(ddtau, "SIMD far-from-origin aba_derivatives da/dtau");
    }

    TestCases cases()
    {
        return {
            { "derivatives_match_scalar<float, native>",
                [] {
                    test_derivatives_match_scalar<float, articulus::simd::native_width_v<float>>();
                } },
            { "derivatives_match_scalar<double, native>",
                [] {
                    test_derivatives_match_scalar<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "derivatives_match_scalar<double, 1>",
                [] { test_derivatives_match_scalar<double, 1>(); } },
            { "mimic<float, native>(1)",
                [] { test_mimic_derivatives<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] {
                    test_mimic_derivatives<double, articulus::simd::native_width_v<double>>(1);
                } },
            { "mimic<double, native>(2)",
                [] {
                    test_mimic_derivatives<double, articulus::simd::native_width_v<double>>(2);
                } },
            { "mimic<double, 1>(1)", [] { test_mimic_derivatives<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] {
                    test_mimic_derivatives<float, articulus::simd::native_width_v<float>>(1, true);
                } },
            { "mimic<double, native>(2, true)",
                [] {
                    test_mimic_derivatives<double, articulus::simd::native_width_v<double>>(
                        2, true);
                } },
            { "far_from_origin_invariance<float, native>",
                [] {
                    test_far_from_origin_invariance<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "far_from_origin_invariance<double, native>",
                [] {
                    test_far_from_origin_invariance<double,
                        articulus::simd::native_width_v<double>>();
                } },
        };
    }

} // namespace articulus_test::simd_derivatives
