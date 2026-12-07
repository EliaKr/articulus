#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/center_of_mass_jvp.hpp>
#include <articulus/algorithm/simd/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/simd/energy_jvp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <random>

#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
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
            std::vector<T> tau, dtau, a, da, Mx, z;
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
                q[static_cast<std::size_t>(environment) * nq + coordinate] = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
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
            e.z.resize(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, scalar_workspace, scalar_jvp, q_env.data(), v_env.data(),
                tau_env.data(), dq_env.data(), dv_env.data(), dtau_env.data(), external_env.data(),
                external_tangent_env.data(), e.tau.data(), e.dtau.data());
            articulus::aba_jvp(model, scalar_workspace, scalar_jvp, q_env.data(), v_env.data(),
                tau_env.data(), dq_env.data(), dv_env.data(), dtau_env.data(), external_env.data(),
                external_tangent_env.data(), e.a.data(), e.da.data());
            articulus::mass_matvec(
                model, scalar_workspace, scalar_jvp, q_env.data(), x_env.data(), e.Mx.data());
            articulus::inverse_mass_matvec(
                model, scalar_workspace, scalar_jvp, q_env.data(), x_env.data(), e.z.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> tau_out(v), dtau_out(v), a(v), da(v), Mx(v), z(v);
        articulus::simd::rnea_jvp(model, workspace, q.data(), v.data(), tau.data(), dq.data(),
            dv.data(), dtau.data(), external.data(), external_tangent.data(), tau_out.data(),
            dtau_out.data());
        articulus::simd::aba_jvp(model, workspace, q.data(), v.data(), tau.data(), dq.data(),
            dv.data(), dtau.data(), external.data(), external_tangent.data(), a.data(), da.data());
        articulus::simd::mass_matvec(model, workspace, q.data(), x.data(), Mx.data());
        articulus::simd::inverse_mass_matvec(model, workspace, q.data(), x.data(), z.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            const Expected& e = expected[static_cast<std::size_t>(environment)];
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
                expect_near(tau_out[idx], e.tau[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_jvp tau does not match scalar");
                expect_near(dtau_out[idx], e.dtau[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_jvp dtau does not match scalar");
                expect_near(a[idx], e.a[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_jvp a does not match scalar");
                expect_near(da[idx], e.da[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_jvp da does not match scalar");
                expect_near(Mx[idx], e.Mx[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD mass_matvec Mx does not match scalar");
                expect_near(z[idx], e.z[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD inverse_mass_matvec z does not match scalar");
            }
        }

        // Single-pass mass_matvec_jvp and inverse_mass_matvec_jvp vs scalar.
        std::vector<T> y_jvp(v), dy_jvp(v), z_jvp(v), dz_jvp(v);
        articulus::simd::detail::mass_matvec_jvp(model, workspace, q.data(), x.data(), dq.data(),
            dtau.data(), y_jvp.data(), dy_jvp.data());
        articulus::simd::detail::inverse_mass_matvec_jvp(model, workspace, q.data(), x.data(),
            dq.data(), dtau.data(), z_jvp.data(), dz_jvp.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            const std::size_t q_off = static_cast<std::size_t>(environment) * nq;
            const std::size_t v_off = static_cast<std::size_t>(environment) * nv;
            std::vector<T> ey(nv), edy(nv), ez(nv), edz(nv);
            articulus::detail::mass_matvec_jvp(model.view(), scalar_workspace, scalar_jvp,
                q.data() + q_off, x.data() + v_off, dq.data() + v_off, dtau.data() + v_off,
                ey.data(), edy.data());
            articulus::detail::inverse_mass_matvec_jvp(model.view(), scalar_workspace, scalar_jvp,
                q.data() + q_off, x.data() + v_off, dq.data() + v_off, dtau.data() + v_off,
                ez.data(), edz.data());
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = v_off + static_cast<std::size_t>(dof);
                expect_near(y_jvp[idx], ey[dof], tolerance, "SIMD mass_matvec_jvp y");
                expect_near(dy_jvp[idx], edy[dof], tolerance, "SIMD mass_matvec_jvp dy");
                expect_near(z_jvp[idx], ez[dof], tolerance, "SIMD inverse_mass_matvec_jvp z");
                expect_near(dz_jvp[idx], edz[dof], tolerance, "SIMD inverse_mass_matvec_jvp dz");
            }
        }
    }

    // Mimic model: rnea_jvp and aba_jvp (with external-force tangents), mass_matvec and
    // inverse_mass_matvec.
    template <class T, int Width> void test_mimic_jvp(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int batch_size = Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<T> rnea_jvp_tau(static_cast<std::size_t>(nv) * batch_size),
            rnea_jvp_dtau(rnea_jvp_tau), aba_jvp_a(rnea_jvp_tau), aba_jvp_da(rnea_jvp_tau),
            mass_matvec_Mx(rnea_jvp_tau), inverse_mass_matvec_z(rnea_jvp_tau);
        articulus::simd::rnea_jvp(model, workspace, in.q.data(), in.v.data(), in.a.data(),
            in.dq.data(), in.dv.data(), in.x.data(), in.external.data(), in.external_tangent.data(),
            rnea_jvp_tau.data(), rnea_jvp_dtau.data());
        articulus::simd::aba_jvp(model, workspace, in.q.data(), in.v.data(), in.tau.data(),
            in.dq.data(), in.dv.data(), in.dtau.data(), in.external.data(),
            in.external_tangent.data(), aba_jvp_a.data(), aba_jvp_da.data());
        articulus::simd::mass_matvec(
            model, workspace, in.q.data(), in.x.data(), mass_matvec_Mx.data());
        articulus::simd::inverse_mass_matvec(
            model, workspace, in.q.data(), in.x.data(), inverse_mass_matvec_z.data());

        articulus::Workspace<T> scalar_workspace(model);
        articulus::JvpWorkspace<T> scalar_jvp(model);
        std::vector<T> e_rnea_tau(rnea_jvp_tau.size()), e_rnea_dtau(e_rnea_tau),
            e_aba_a(e_rnea_tau), e_aba_da(e_rnea_tau), e_mvp(e_rnea_tau), e_jvp(e_rnea_tau);
        for (int environment = 0; environment < batch_size; ++environment) {
            const auto& q = in.q_env[environment];
            const auto& v = in.v_env[environment];
            const auto& x = in.x_env[environment];
            const auto& dq = in.dq_env[environment];
            const auto& dv = in.dv_env[environment];
            std::vector<T> tau(static_cast<std::size_t>(nv)), dtau(tau), a(tau), da(tau), mvp(tau),
                jvp(tau);
            articulus::rnea_jvp(model, scalar_workspace, scalar_jvp, q.data(), v.data(),
                in.a_env[environment].data(), dq.data(), dv.data(), x.data(),
                in.external_env[environment].data(), in.external_tangent_env[environment].data(),
                tau.data(), dtau.data());
            articulus::aba_jvp(model, scalar_workspace, scalar_jvp, q.data(), v.data(),
                in.tau_env[environment].data(), dq.data(), dv.data(),
                in.dtau_env[environment].data(), in.external_env[environment].data(),
                in.external_tangent_env[environment].data(), a.data(), da.data());
            articulus::mass_matvec(
                model, scalar_workspace, scalar_jvp, q.data(), x.data(), mvp.data());
            articulus::inverse_mass_matvec(
                model, scalar_workspace, scalar_jvp, q.data(), x.data(), jvp.data());
            simd_mimic::scatter(e_rnea_tau, tau, batch_size, environment);
            simd_mimic::scatter(e_rnea_dtau, dtau, batch_size, environment);
            simd_mimic::scatter(e_aba_a, a, batch_size, environment);
            simd_mimic::scatter(e_aba_da, da, batch_size, environment);
            simd_mimic::scatter(e_mvp, mvp, batch_size, environment);
            simd_mimic::scatter(e_jvp, jvp, batch_size, environment);
        }
        simd_mimic::expect_batched_near(rnea_jvp_tau, e_rnea_tau, "SIMD mimic rnea_jvp tau");
        simd_mimic::expect_batched_near(rnea_jvp_dtau, e_rnea_dtau, "SIMD mimic rnea_jvp dtau");
        simd_mimic::expect_batched_near(aba_jvp_a, e_aba_a, "SIMD mimic aba_jvp a");
        simd_mimic::expect_batched_near(aba_jvp_da, e_aba_da, "SIMD mimic aba_jvp da");
        simd_mimic::expect_batched_near(mass_matvec_Mx, e_mvp, "SIMD mimic mass_matvec Mx");
        simd_mimic::expect_batched_near(
            inverse_mass_matvec_z, e_jvp, "SIMD mimic inverse_mass_matvec z");
    }

    template <class T, int Width> void test_simd_tangent_group_dynamics(bool floating)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int B = 7;
        const int nv = model.nv();
        const int nq = model.nq();
        const int nb = model.num_bodies();
        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-11);
        std::mt19937_64 rng(floating ? 0x91827364ULL : 0x19283746ULL);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);

        std::vector<T> q(static_cast<std::size_t>(B) * nq);
        for (int b = 0; b < B; ++b) {
            articulus::random_configuration(
                model, rng, q.data() + static_cast<std::size_t>(b) * nq);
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
        for (auto& val : ext)
            val = static_cast<T>(0.5 * dist(rng));

        articulus::simd::Workspace<T, Width> ws(model, B);
        // Upload all 5 per-robot parameter families (inertias, gravity, armature, damping,
        // friction) to verify parameter_robot mapping across every tangent row.
        const auto params = per_robot::make_parameters(model, B);
        ws.upload_inertias(params.inertias);
        ws.upload_gravity(params.gravity);
        std::vector<T> arm(b_nv), damp(b_nv), fric(b_nv), fvel(b_nv);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(b) * nv + i;
                arm[idx] = per_robot::varied_armature<T>(i, b);
                damp[idx] = per_robot::varied_damping<T>(i, b);
                fric[idx] = per_robot::varied_friction<T>(i, b);
                fvel[idx] = per_robot::varied_friction_velocity<T>(i, b);
            }
        }
        ws.upload_armature(arm);
        ws.upload_damping(damp);
        ws.upload_friction(fric, fvel);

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

            // 1. rnea_jvp
            std::vector<T> r_tau(b_nv), r_dtau(bk_nv);
            articulus::simd::rnea_jvp(model, ws, q.data(), v.data(), a.data(),
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data())
                    .with_dv(dv.data())
                    .with_da(da.data())
                    .with_external_forces(d_ext.data()),
                ext.data(), r_tau.data(), r_dtau.data());

            // 2. aba_jvp
            std::vector<T> a_out(b_nv), a_da(bk_nv);
            articulus::simd::aba_jvp(model, ws, q.data(), v.data(), tau.data(),
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data())
                    .with_dv(dv.data())
                    .with_dtau(dtau.data())
                    .with_external_forces(d_ext.data()),
                ext.data(), a_out.data(), a_da.data());

            // 3. step_jvp
            const T dt = T(0.01);
            std::vector<T> q_next(static_cast<std::size_t>(B) * nq), v_next(b_nv), dq_next(bk_nv),
                dv_next(bk_nv);
            articulus::simd::step_jvp(model, ws, q.data(), v.data(), tau.data(),
                articulus::TangentGroup<T>(count)
                    .with_dq(dq.data())
                    .with_dv(dv.data())
                    .with_dtau(dtau.data())
                    .with_external_forces(d_ext.data()),
                dt, ext.data(), static_cast<const articulus::ContactForces<T>*>(nullptr),
                q_next.data(), v_next.data(), dq_next.data(), dv_next.data());

            // 4. nonlinear_effects_jvp
            std::vector<T> h_out(b_nv), h_dh(bk_nv);
            articulus::simd::nonlinear_effects_jvp(model, ws, q.data(), v.data(),
                articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dv(dv.data()), ext.data(),
                h_out.data(), h_dh.data());

            // 5. generalized_gravity_jvp
            std::vector<T> g_out(b_nv), g_dg(bk_nv);
            articulus::simd::generalized_gravity_jvp(model, ws, q.data(),
                articulus::TangentGroup<T>(count).with_dq(dq.data()), g_out.data(), g_dg.data());

            // 6. mass_matvec_jvp & inverse_mass_matvec_jvp
            std::vector<T> m_y(b_nv), m_dy(bk_nv), im_z(b_nv), im_dz(bk_nv);
            auto tg_mv = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dx(dx.data());
            articulus::simd::detail::mass_matvec_jvp(
                model, ws, q.data(), x.data(), tg_mv, m_y.data(), m_dy.data());
            articulus::simd::detail::inverse_mass_matvec_jvp(
                model, ws, q.data(), x.data(), tg_mv, im_z.data(), im_dz.data());

            // Compare each tangent slice j against single-tangent SIMD calls.
            for (int j = 0; j < count; ++j) {
                std::vector<T> dq_j(b_nv), dv_j(b_nv), da_j(b_nv), dtau_j(b_nv), dx_j(b_nv);
                std::vector<T> dext_j(static_cast<std::size_t>(B) * nb * 6);
                for (int b = 0; b < B; ++b) {
                    const std::size_t src = (static_cast<std::size_t>(b) * count + j) * nv;
                    const std::size_t dst = static_cast<std::size_t>(b) * nv;
                    std::copy_n(dq.data() + src, nv, dq_j.data() + dst);
                    std::copy_n(dv.data() + src, nv, dv_j.data() + dst);
                    std::copy_n(da.data() + src, nv, da_j.data() + dst);
                    std::copy_n(dtau.data() + src, nv, dtau_j.data() + dst);
                    std::copy_n(dx.data() + src, nv, dx_j.data() + dst);
                    std::copy_n(d_ext.data() + (static_cast<std::size_t>(b) * count + j) * nb * 6,
                        static_cast<std::size_t>(nb) * 6,
                        dext_j.data() + static_cast<std::size_t>(b) * nb * 6);
                }
                std::vector<T> rp(b_nv), rt(b_nv), rq(static_cast<std::size_t>(B) * nq), rt2(b_nv);

                articulus::simd::rnea_jvp(model, ws, q.data(), v.data(), a.data(), dq_j.data(),
                    dv_j.data(), da_j.data(), ext.data(), dext_j.data(), rp.data(), rt.data());
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nv + i;
                        const std::size_t bji = (static_cast<std::size_t>(b) * count + j) * nv + i;
                        expect_near(r_tau[bi], rp[bi], tol, "SIMD group rnea primal");
                        expect_near(r_dtau[bji], rt[bi], tol, "SIMD group rnea tangent");
                    }
                }

                articulus::simd::aba_jvp(model, ws, q.data(), v.data(), tau.data(), dq_j.data(),
                    dv_j.data(), dtau_j.data(), ext.data(), dext_j.data(), rp.data(), rt.data());
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nv + i;
                        const std::size_t bji = (static_cast<std::size_t>(b) * count + j) * nv + i;
                        expect_near(a_out[bi], rp[bi], tol, "SIMD group aba primal");
                        expect_near(a_da[bji], rt[bi], tol, "SIMD group aba tangent");
                    }
                }

                articulus::simd::step_jvp(model, ws, q.data(), v.data(), tau.data(), dq_j.data(),
                    dv_j.data(), dtau_j.data(), dt, ext.data(), dext_j.data(),
                    static_cast<const articulus::ContactForces<T>*>(nullptr), rq.data(), rp.data(),
                    rt.data(), rt2.data());
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < nq; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nq + i;
                        expect_near(q_next[bi], rq[bi], tol, "SIMD group step q_next");
                    }
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nv + i;
                        const std::size_t bji = (static_cast<std::size_t>(b) * count + j) * nv + i;
                        expect_near(v_next[bi], rp[bi], tol, "SIMD group step v_next");
                        expect_near(dq_next[bji], rt[bi], tol, "SIMD group step dq_next");
                        expect_near(dv_next[bji], rt2[bi], tol, "SIMD group step dv_next");
                    }
                }

                articulus::simd::nonlinear_effects_jvp(model, ws, q.data(), v.data(), dq_j.data(),
                    dv_j.data(), ext.data(), rp.data(), rt.data());
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nv + i;
                        const std::size_t bji = (static_cast<std::size_t>(b) * count + j) * nv + i;
                        expect_near(h_out[bi], rp[bi], tol, "SIMD group nle primal");
                        expect_near(h_dh[bji], rt[bi], tol, "SIMD group nle tangent");
                    }
                }

                articulus::simd::generalized_gravity_jvp(
                    model, ws, q.data(), dq_j.data(), rp.data(), rt.data());
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nv + i;
                        const std::size_t bji = (static_cast<std::size_t>(b) * count + j) * nv + i;
                        expect_near(g_out[bi], rp[bi], tol, "SIMD group gravity primal");
                        expect_near(g_dg[bji], rt[bi], tol, "SIMD group gravity tangent");
                    }
                }

                articulus::simd::detail::mass_matvec_jvp(
                    model, ws, q.data(), x.data(), dq_j.data(), dx_j.data(), rp.data(), rt.data());
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nv + i;
                        const std::size_t bji = (static_cast<std::size_t>(b) * count + j) * nv + i;
                        expect_near(m_y[bi], rp[bi], tol, "SIMD group mass_matvec primal");
                        expect_near(m_dy[bji], rt[bi], tol, "SIMD group mass_matvec tangent");
                    }
                }

                articulus::simd::detail::inverse_mass_matvec_jvp(
                    model, ws, q.data(), x.data(), dq_j.data(), dx_j.data(), rp.data(), rt.data());
                for (int b = 0; b < B; ++b) {
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t bi = static_cast<std::size_t>(b) * nv + i;
                        const std::size_t bji = (static_cast<std::size_t>(b) * count + j) * nv + i;
                        expect_near(im_z[bi], rp[bi], tol, "SIMD group inv_mass_matvec primal");
                        expect_near(im_dz[bji], rt[bi], tol, "SIMD group inv_mass_matvec tangent");
                    }
                }
            }
        }
    }

    template <class T, int Width> void test_simd_tangent_group_com_and_products()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const int nq = model.nq();
        const int nv = model.nv();
        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-11);

        // Test B=1 (sub-width) and B=Width+1 (multi-pack with trailing partial pack).
        for (int B : { 1, Width + 1 }) {
            constexpr int count = 4;
            const std::size_t total = static_cast<std::size_t>(B) * count;
            std::vector<T> q(static_cast<std::size_t>(B) * nq);
            std::vector<T> v(static_cast<std::size_t>(B) * nv), a(v);
            std::vector<T> dq(total * nv), dv(total * nv), da(total * nv);

            for (int b = 0; b < B; ++b) {
                articulus::neutral(model, q.data() + static_cast<std::size_t>(b) * nq);
                const T s = T(b + 1);
                q[static_cast<std::size_t>(b) * nq] = T(0.12) * s;
                for (int d = 0; d < nv; ++d) {
                    v[static_cast<std::size_t>(b) * nv + d] = T(0.1) * T((d * 5 + b * 3) % 9 - 4);
                    a[static_cast<std::size_t>(b) * nv + d] = T(0.15) * T((d * 3 + b * 7) % 11 - 5);
                }
                for (int j = 0; j < count; ++j) {
                    for (int d = 0; d < nv; ++d) {
                        const std::size_t idx = (static_cast<std::size_t>(b) * count + j) * nv + d;
                        dq[idx] = T(0.2) * T((d * 7 + b * 2 + j * 5) % 11 - 5);
                        dv[idx] = T(0.15) * T((d * 3 + b * 5 + j * 7) % 9 - 4);
                        da[idx] = T(0.25) * T((d * 11 + b * 3 + j * 2) % 13 - 6);
                    }
                }
            }

            articulus::simd::Workspace<T, Width> ws_grp(model, B);
            articulus::simd::Workspace<T, Width> ws_flat(model, static_cast<int>(total));

            // Fused grouped center_of_mass(q, v, a) vs flat tangent_group=1
            std::vector<T> q_rep(total * nq), v_rep(total * nv), a_rep(total * nv);
            for (int b = 0; b < B; ++b) {
                for (int j = 0; j < count; ++j) {
                    std::copy_n(q.data() + static_cast<std::size_t>(b) * nq, nq,
                        q_rep.data() + (static_cast<std::size_t>(b) * count + j) * nq);
                    std::copy_n(v.data() + static_cast<std::size_t>(b) * nv, nv,
                        v_rep.data() + (static_cast<std::size_t>(b) * count + j) * nv);
                    std::copy_n(a.data() + static_cast<std::size_t>(b) * nv, nv,
                        a_rep.data() + (static_cast<std::size_t>(b) * count + j) * nv);
                }
            }

            std::vector<T> com_g(B * 3), vel_g(B * 3), acc_g(B * 3);
            std::vector<T> dcom_g(total * 3), dvel_g(total * 3), dacc_g(total * 3);
            articulus::simd::center_of_mass_jvp(model, ws_grp, q.data(), v.data(), a.data(),
                dq.data(), dv.data(), da.data(), com_g.data(), dcom_g.data(), vel_g.data(),
                dvel_g.data(), acc_g.data(), dacc_g.data(), count);

            std::vector<T> com_f(total * 3), vel_f(total * 3), acc_f(total * 3);
            std::vector<T> dcom_f(total * 3), dvel_f(total * 3), dacc_f(total * 3);
            articulus::simd::center_of_mass_jvp(model, ws_flat, q_rep.data(), v_rep.data(),
                a_rep.data(), dq.data(), dv.data(), da.data(), com_f.data(), dcom_f.data(),
                vel_f.data(), dvel_f.data(), acc_f.data(), dacc_f.data(), 1);

            for (int b = 0; b < B; ++b) {
                for (int c = 0; c < 3; ++c) {
                    expect_near(com_g[b * 3 + c], com_f[b * count * 3 + c], tol, "SIMD CoM primal");
                    expect_near(vel_g[b * 3 + c], vel_f[b * count * 3 + c], tol, "SIMD CoM vel");
                    expect_near(acc_g[b * 3 + c], acc_f[b * count * 3 + c], tol, "SIMD CoM acc");
                }
            }
            for (std::size_t i = 0; i < total * 3; ++i) {
                expect_near(dcom_g[i], dcom_f[i], tol, "SIMD CoM dcom");
                expect_near(dvel_g[i], dvel_f[i], tol, "SIMD CoM dvel");
                expect_near(dacc_g[i], dacc_f[i], tol, "SIMD CoM dacc");
            }

            // Coriolis matvec & centroidal momentum grouped vs flat
            std::vector<T> y_g(B * nv), dy_g(total * nv), y_f(total * nv), dy_f(total * nv);
            articulus::simd::coriolis_matvec_jvp(model, ws_grp, q.data(), v.data(), a.data(),
                articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dv(dv.data()).with_dx(
                    da.data()),
                y_g.data(), dy_g.data());
            articulus::simd::coriolis_matvec_jvp(model, ws_flat, q_rep.data(), v_rep.data(),
                a_rep.data(), dq.data(), dv.data(), da.data(), y_f.data(), dy_f.data());
            for (std::size_t i = 0; i < total * nv; ++i) {
                expect_near(dy_g[i], dy_f[i], tol, "SIMD coriolis_matvec tangent");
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
            { "mimic<float, native>(1)",
                [] { test_mimic_jvp<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] { test_mimic_jvp<double, articulus::simd::native_width_v<double>>(1); } },
            { "mimic<double, native>(2)",
                [] { test_mimic_jvp<double, articulus::simd::native_width_v<double>>(2); } },
            { "mimic<double, 1>(1)", [] { test_mimic_jvp<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] { test_mimic_jvp<float, articulus::simd::native_width_v<float>>(1, true); } },
            { "mimic<double, native>(2, true)",
                [] { test_mimic_jvp<double, articulus::simd::native_width_v<double>>(2, true); } },
            { "tangent_group<float, native>(fixed)",
                [] {
                    test_simd_tangent_group_dynamics<float, articulus::simd::native_width_v<float>>(
                        false);
                } },
            { "tangent_group<double, native>(fixed)",
                [] {
                    test_simd_tangent_group_dynamics<double,
                        articulus::simd::native_width_v<double>>(false);
                } },
            { "tangent_group<double, native>(floating)",
                [] {
                    test_simd_tangent_group_dynamics<double,
                        articulus::simd::native_width_v<double>>(true);
                } },
            { "tangent_group_com_and_products<float, native>",
                [] {
                    test_simd_tangent_group_com_and_products<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "tangent_group_com_and_products<double, native>",
                [] {
                    test_simd_tangent_group_com_and_products<double,
                        articulus::simd::native_width_v<double>>();
                } },
        };
    }

} // namespace articulus_test::simd_jvp
