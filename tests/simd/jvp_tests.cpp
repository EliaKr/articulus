#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/crba_jvp.hpp>
#include <articulus/algorithm/simd/crba_mvp.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/simd.hpp>

#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_jvp
{
    using articulus_test::set_batched_external_force;

    template <class T, int Width> void test_jvp_match_scalar()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const int bodies = model.num_bodies();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size), tau(v), dq(v), dv(v), dtau(v),
            x(v);
        std::vector<T> external(static_cast<std::size_t>(bodies) * 6 * batch_size);
        std::vector<T> external_tangent(external);
        articulus::Workspace<T> scalar_workspace(model);
        articulus::JvpWorkspace<T> scalar_jvp(model);

        struct Expected
        {
            std::vector<T> tau, dtau, a, da, Mx, Mx_inv;
        };
        std::vector<Expected> expected(static_cast<std::size_t>(batch_size));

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

            std::vector<T> v_env(static_cast<std::size_t>(nv)), tau_env(v_env), dq_env(v_env),
                dv_env(v_env), dtau_env(v_env), x_env(v_env);
            for (int dof = 0; dof < nv; ++dof) {
                v_env[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
                tau_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
                dq_env[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
                dv_env[dof] = T(0.15) * T((dof * 2 + environment * 5) % 8 - 4);
                dtau_env[dof] = T(0.25) * T((dof * 11 + environment * 7) % 13 - 6);
                x_env[dof] = T(0.35) * T((dof * 13 + environment * 4) % 10 - 5);
            }
            std::vector<articulus::SpatialForce<T>> external_env(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialForce<T>> external_tangent_env(
                static_cast<std::size_t>(bodies));
            external_env[static_cast<std::size_t>(bodies - 1)]
                = { { T(0.3), T(-0.2), T(0.1) }, { T(1.0), T(0.5), T(-0.7) } };
            external_tangent_env[static_cast<std::size_t>(bodies - 1)]
                = { { T(-0.1), T(0.2), T(0.05) }, { T(0.2), T(-0.3), T(0.1) } };

            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
                v[idx] = v_env[dof];
                tau[idx] = tau_env[dof];
                dq[idx] = dq_env[dof];
                dv[idx] = dv_env[dof];
                dtau[idx] = dtau_env[dof];
                x[idx] = x_env[dof];
            }
            for (int body = 0; body < bodies; ++body) {
                set_batched_external_force(external, body, batch_size, environment,
                    external_env[static_cast<std::size_t>(body)]);
                set_batched_external_force(external_tangent, body, batch_size, environment,
                    external_tangent_env[static_cast<std::size_t>(body)]);
            }

            Expected& e = expected[static_cast<std::size_t>(environment)];
            e.tau.resize(static_cast<std::size_t>(nv));
            e.dtau.resize(static_cast<std::size_t>(nv));
            e.a.resize(static_cast<std::size_t>(nv));
            e.da.resize(static_cast<std::size_t>(nv));
            e.Mx.resize(static_cast<std::size_t>(nv));
            e.Mx_inv.resize(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, scalar_workspace, scalar_jvp, q_env.data(), v_env.data(),
                tau_env.data(), dq_env.data(), dv_env.data(), dtau_env.data(), external_env.data(),
                external_tangent_env.data(), e.tau.data(), e.dtau.data());
            articulus::aba_jvp(model, scalar_workspace, scalar_jvp, q_env.data(), v_env.data(),
                tau_env.data(), dq_env.data(), dv_env.data(), dtau_env.data(), external_env.data(),
                external_tangent_env.data(), e.a.data(), e.da.data());
            articulus::crba_mvp(
                model, scalar_workspace, scalar_jvp, q_env.data(), x_env.data(), e.Mx.data());
            articulus::crba_jvp(
                model, scalar_workspace, scalar_jvp, q_env.data(), x_env.data(), e.Mx_inv.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> tau_out(v), dtau_out(v), a(v), da(v), Mx(v), Mx_inv(v);
        articulus::simd::rnea_jvp(model, workspace, q.data(), v.data(), tau.data(), dq.data(),
            dv.data(), dtau.data(), external.data(), external_tangent.data(), tau_out.data(),
            dtau_out.data());
        articulus::simd::aba_jvp(model, workspace, q.data(), v.data(), tau.data(), dq.data(),
            dv.data(), dtau.data(), external.data(), external_tangent.data(), a.data(),
            da.data());
        articulus::simd::crba_mvp(model, workspace, q.data(), x.data(), Mx.data());
        articulus::simd::crba_jvp(model, workspace, q.data(), x.data(), Mx_inv.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            const Expected& e = expected[static_cast<std::size_t>(environment)];
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
                expect_near(tau_out[idx], e.tau[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_jvp tau does not match scalar");
                expect_near(dtau_out[idx], e.dtau[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_jvp dtau does not match scalar");
                expect_near(a[idx], e.a[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_jvp a does not match scalar");
                expect_near(da[idx], e.da[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_jvp da does not match scalar");
                expect_near(Mx[idx], e.Mx[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_mvp Mx does not match scalar");
                expect_near(Mx_inv[idx], e.Mx_inv[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_jvp Mx does not match scalar");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "jvp_match_scalar<float, native>",
                [] { test_jvp_match_scalar<float, articulus::simd::native_width_v<float>>(); } },
            { "jvp_match_scalar<double, native>",
                [] { test_jvp_match_scalar<double, articulus::simd::native_width_v<double>>(); } },
            { "jvp_match_scalar<double, 1>", [] { test_jvp_match_scalar<double, 1>(); } },
        };
    }

} // namespace articulus_test::simd_jvp
