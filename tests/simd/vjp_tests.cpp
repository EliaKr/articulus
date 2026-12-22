#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/detail/aba_factors.hpp>
#include <articulus/algorithm/simd/detail/centroidal_center.hpp>
#include <articulus/algorithm/simd/detail/inverse_mass_matvec_factors.hpp>
#include <articulus/algorithm/simd/detail/rnea_state.hpp>
#include <articulus/algorithm/simd/kept_factors.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_vjp
{

    template <class T, int Width> void test_vjp_match_scalar()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size), tau_in(v), tau_bar(v),
            a_bar(v);
        articulus::Workspace<T> scalar_workspace(model);
        articulus::VjpWorkspace<T> scalar_vjp(model);

        struct Expected
        {
            std::vector<T> tau, q_bar, v_bar, a_bar_out, a, tau_bar_out, q_bar2, v_bar2;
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

            std::vector<T> v_env(static_cast<std::size_t>(nv)), tau_in_env(v_env),
                tau_bar_env(v_env), a_bar_env(v_env);
            for (int dof = 0; dof < nv; ++dof) {
                v_env[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
                tau_in_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
                tau_bar_env[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
                a_bar_env[dof] = T(0.25) * T((dof * 11 + environment * 7) % 13 - 6);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(environment) * nq + coordinate] = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
                v[idx] = v_env[dof];
                tau_in[idx] = tau_in_env[dof];
                tau_bar[idx] = tau_bar_env[dof];
                a_bar[idx] = a_bar_env[dof];
            }
            Expected& e = expected[static_cast<std::size_t>(environment)];
            e.tau.resize(static_cast<std::size_t>(nv));
            e.q_bar.resize(static_cast<std::size_t>(nv));
            e.v_bar.resize(static_cast<std::size_t>(nv));
            e.a_bar_out.resize(static_cast<std::size_t>(nv));
            e.a.resize(static_cast<std::size_t>(nv));
            e.tau_bar_out.resize(static_cast<std::size_t>(nv));
            e.q_bar2.resize(static_cast<std::size_t>(nv));
            e.v_bar2.resize(static_cast<std::size_t>(nv));
            std::vector<T> a_env(static_cast<std::size_t>(nv), T(0));
            articulus::rnea_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), v_env.data(),
                a_env.data(), tau_bar_env.data(), e.tau.data(), e.q_bar.data(), e.v_bar.data(),
                e.a_bar_out.data());
            articulus::aba_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), v_env.data(),
                tau_in_env.data(), a_bar_env.data(), e.a.data(), e.tau_bar_out.data(),
                e.q_bar2.data(), e.v_bar2.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> tau_out(v), q_bar_out(v), v_bar_out(v), a_bar_out(v);
        std::vector<T> a_zero(v.size(), T(0));
        articulus::simd::rnea_vjp(model, workspace, q.data(), v.data(), a_zero.data(),
            tau_bar.data(), tau_out.data(), q_bar_out.data(), v_bar_out.data(), a_bar_out.data());

        std::vector<T> a(v), tau_bar_out(v), q_bar_out2(v), v_bar_out2(v);
        articulus::simd::aba_vjp(model, workspace, q.data(), v.data(), tau_in.data(), a_bar.data(),
            a.data(), tau_bar_out.data(), q_bar_out2.data(), v_bar_out2.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            const Expected& e = expected[static_cast<std::size_t>(environment)];
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
                expect_near(tau_out[idx], e.tau[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp tau does not match scalar");
                expect_near(q_bar_out[idx], e.q_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp q_bar does not match scalar");
                expect_near(v_bar_out[idx], e.v_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp v_bar does not match scalar");
                expect_near(a_bar_out[idx], e.a_bar_out[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp a_bar does not match scalar");
                expect_near(a[idx], e.a[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_vjp a does not match scalar");
                expect_near(tau_bar_out[idx], e.tau_bar_out[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD aba_vjp tau_bar does not match scalar");
                expect_near(q_bar_out2[idx], e.q_bar2[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_vjp q_bar does not match scalar");
                expect_near(v_bar_out2[idx], e.v_bar2[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_vjp v_bar does not match scalar");
            }
        }
    }

    template <class T, int Width> void test_inverse_mass_matvec_vjp_match_scalar()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> x(static_cast<std::size_t>(nv) * batch_size), y_bar(x);

        struct Expected
        {
            std::vector<T> y, q_bar, x_bar, z, qz_bar, xz_bar;
        };
        std::vector<Expected> expected(static_cast<std::size_t>(batch_size));

        articulus::Workspace<T> scalar_workspace(model);
        articulus::VjpWorkspace<T> scalar_vjp(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            std::vector<T> q_env(static_cast<std::size_t>(nq));
            articulus::neutral(model, q_env.data());
            q_env[0] = T(0.1) * scale;
            q_env[9] = T(0.03) * scale;
            q_env[10] = T(-0.02) * scale;
            q_env[12] = T(-0.2) * scale;
            q_env[13] = T(0.15) * scale;

            std::vector<T> x_env(static_cast<std::size_t>(nv)), y_bar_env(x_env);
            for (int dof = 0; dof < nv; ++dof) {
                x_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
                y_bar_env[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(environment) * nq + coordinate] = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
                x[idx] = x_env[dof];
                y_bar[idx] = y_bar_env[dof];
            }

            Expected& e = expected[static_cast<std::size_t>(environment)];
            e.y.resize(static_cast<std::size_t>(nv));
            e.q_bar.resize(static_cast<std::size_t>(nv));
            e.x_bar.resize(static_cast<std::size_t>(nv));
            e.z.resize(static_cast<std::size_t>(nv));
            e.qz_bar.resize(static_cast<std::size_t>(nv));
            e.xz_bar.resize(static_cast<std::size_t>(nv));
            articulus::mass_matvec_vjp(model, scalar_workspace, scalar_vjp, q_env.data(),
                x_env.data(), y_bar_env.data(), e.y.data(), e.q_bar.data(), e.x_bar.data());
            articulus::inverse_mass_matvec_vjp(model, scalar_workspace, scalar_vjp, q_env.data(),
                x_env.data(), y_bar_env.data(), e.z.data(), e.qz_bar.data(), e.xz_bar.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> y(x), q_bar(x), x_bar(x);
        articulus::simd::mass_matvec_vjp(model, workspace, q.data(), x.data(), y_bar.data(),
            y.data(), q_bar.data(), x_bar.data());

        std::vector<T> z(x), qz_bar(x), xz_bar(x);
        articulus::simd::inverse_mass_matvec_vjp(model, workspace, q.data(), x.data(), y_bar.data(),
            z.data(), qz_bar.data(), xz_bar.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            const Expected& e = expected[static_cast<std::size_t>(environment)];
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
                expect_near(y[idx], e.y[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD mass_matvec_vjp y does not match scalar");
                expect_near(q_bar[idx], e.q_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD mass_matvec_vjp q_bar does not match scalar");
                expect_near(x_bar[idx], e.x_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD mass_matvec_vjp x_bar does not match scalar");
                expect_near(z[idx], e.z[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD inverse_mass_matvec_vjp z does not match scalar");
                expect_near(qz_bar[idx], e.qz_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD inverse_mass_matvec_vjp q_bar does not match scalar");
                expect_near(xz_bar[idx], e.xz_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD inverse_mass_matvec_vjp x_bar does not match scalar");
            }
        }
    }

    // Mimic model: rnea_vjp and aba_vjp.
    template <class T, int Width> void test_mimic_vjp(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int batch_size = Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<T> rnea_vjp_tau(static_cast<std::size_t>(nv) * batch_size),
            rnea_vjp_q_bar(rnea_vjp_tau), rnea_vjp_v_bar(rnea_vjp_tau),
            rnea_vjp_a_bar(rnea_vjp_tau), aba_vjp_a(rnea_vjp_tau), aba_vjp_tau_bar(rnea_vjp_tau),
            aba_vjp_q_bar(rnea_vjp_tau), aba_vjp_v_bar(rnea_vjp_tau);
        articulus::simd::rnea_vjp(model, workspace, in.q.data(), in.v.data(), in.a.data(),
            in.tau_bar.data(), rnea_vjp_tau.data(), rnea_vjp_q_bar.data(), rnea_vjp_v_bar.data(),
            rnea_vjp_a_bar.data());
        articulus::simd::aba_vjp(model, workspace, in.q.data(), in.v.data(), in.tau.data(),
            in.a_bar.data(), aba_vjp_a.data(), aba_vjp_tau_bar.data(), aba_vjp_q_bar.data(),
            aba_vjp_v_bar.data());

        articulus::Workspace<T> scalar_workspace(model);
        articulus::VjpWorkspace<T> scalar_vjp(model);
        std::vector<std::vector<T>> expected(8, std::vector<T>(rnea_vjp_tau.size()));
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<std::vector<T>> lane(8, std::vector<T>(static_cast<std::size_t>(nv)));
            articulus::rnea_vjp(model, scalar_workspace, scalar_vjp, in.q_env[environment].data(),
                in.v_env[environment].data(), in.a_env[environment].data(),
                in.tau_bar_env[environment].data(), lane[0].data(), lane[1].data(), lane[2].data(),
                lane[3].data());
            articulus::aba_vjp(model, scalar_workspace, scalar_vjp, in.q_env[environment].data(),
                in.v_env[environment].data(), in.tau_env[environment].data(),
                in.a_bar_env[environment].data(), lane[4].data(), lane[5].data(), lane[6].data(),
                lane[7].data());
            for (std::size_t output = 0; output < lane.size(); ++output) {
                simd_mimic::scatter(expected[output], lane[output], batch_size, environment);
            }
        }
        simd_mimic::expect_batched_near(rnea_vjp_tau, expected[0], "SIMD mimic rnea_vjp tau");
        simd_mimic::expect_batched_near(rnea_vjp_q_bar, expected[1], "SIMD mimic rnea_vjp q_bar");
        simd_mimic::expect_batched_near(rnea_vjp_v_bar, expected[2], "SIMD mimic rnea_vjp v_bar");
        simd_mimic::expect_batched_near(rnea_vjp_a_bar, expected[3], "SIMD mimic rnea_vjp a_bar");
        simd_mimic::expect_batched_near(aba_vjp_a, expected[4], "SIMD mimic aba_vjp a");
        simd_mimic::expect_batched_near(aba_vjp_tau_bar, expected[5], "SIMD mimic aba_vjp tau_bar");
        simd_mimic::expect_batched_near(aba_vjp_q_bar, expected[6], "SIMD mimic aba_vjp q_bar");
        simd_mimic::expect_batched_near(aba_vjp_v_bar, expected[7], "SIMD mimic aba_vjp v_bar");
    }

    // The kept-factorization pair (simd/detail/aba_factors.hpp) must give simd::aba_vjp()'s a and
    // cotangents on several groups per worker (so a worker's scratch is reused between groups),
    // with the workspace overwritten by another ABA call between the two halves, with and
    // without external forces, on the plain and mimic paths.
    template <class T, int Width>
    void test_aba_vjp_from_factors(const articulus::Model<T>& model, int threads)
    {
        const int batch_size = 3 * Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        const simd_mimic::Inputs<T> other = simd_mimic::make_inputs(model, batch_size + 1);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        const std::size_t size = static_cast<std::size_t>(nv) * batch_size;
        for (const T* external : { static_cast<const T*>(nullptr), in.external.data() }) {
            std::vector<T> a_reference(size), tau_bar_reference(size), q_bar_reference(size),
                v_bar_reference(size);
            articulus::simd::aba_vjp(model, workspace, in.q.data(), in.v.data(), in.tau.data(),
                in.a_bar.data(), external, a_reference.data(), tau_bar_reference.data(),
                q_bar_reference.data(), v_bar_reference.data());

            using Factors = articulus::simd::detail::AbaFactors<T, Width>;
            std::vector<articulus::simd::Pack<T, Width>> storage(Factors::packs(model, workspace));
            Factors factors(model, workspace, storage.data());
            std::vector<T> a(size), tau_bar(size), q_bar(size), v_bar(size), a_other(size);
            articulus::simd::detail::aba_keep_factors(model, workspace, factors, in.q.data(),
                in.v.data(), in.tau.data(), external, a.data());
            articulus::simd::aba(model, workspace, other.q.data(), other.v.data(), other.tau.data(),
                static_cast<const T*>(nullptr), a_other.data());
            articulus::simd::detail::aba_vjp_from_factors(model, workspace, factors, in.q.data(),
                in.v.data(), in.tau.data(), a.data(), in.a_bar.data(), external, tau_bar.data(),
                q_bar.data(), v_bar.data());
            const T tolerance = std::is_same_v<T, float> ? T(1e-3) : T(1e-10);
            for (std::size_t i = 0; i < size; ++i) {
                expect_near(a[i], a_reference[i], tolerance, "SIMD kept-factor aba a");
                expect_near(
                    tau_bar[i], tau_bar_reference[i], tolerance, "SIMD kept-factor tau_bar");
                expect_near(q_bar[i], q_bar_reference[i], tolerance, "SIMD kept-factor q_bar");
                expect_near(v_bar[i], v_bar_reference[i], tolerance, "SIMD kept-factor v_bar");
            }
        }
    }

    template <class T, int Width> void test_aba_vjp_from_factors_models(int threads)
    {
        test_aba_vjp_from_factors<T, Width>(models::branching_tree<T>(), threads);
        test_aba_vjp_from_factors<T, Width>(simd_mimic::make_model<T>(false), threads);
        test_aba_vjp_from_factors<T, Width>(simd_mimic::make_model<T>(true), threads);
    }

    // The kept-state pair (simd/detail/rnea_state.hpp) must give simd::rnea_vjp()'s tau and
    // cotangents, as test_aba_vjp_from_factors does for ABA.
    template <class T, int Width>
    void test_rnea_vjp_from_state(const articulus::Model<T>& model, int threads)
    {
        const int batch_size = 3 * Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        const simd_mimic::Inputs<T> other = simd_mimic::make_inputs(model, batch_size + 1);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        const std::size_t size = static_cast<std::size_t>(nv) * batch_size;
        for (const T* external : { static_cast<const T*>(nullptr), in.external.data() }) {
            std::vector<T> tau_reference(size), q_bar_reference(size), v_bar_reference(size),
                a_bar_reference(size);
            articulus::simd::rnea_vjp(model, workspace, in.q.data(), in.v.data(), in.a.data(),
                in.tau_bar.data(), external, tau_reference.data(), q_bar_reference.data(),
                v_bar_reference.data(), a_bar_reference.data());

            using State = articulus::simd::detail::RneaState<T, Width>;
            std::vector<articulus::simd::Pack<T, Width>> storage(State::packs(model, workspace));
            State state(model, workspace, storage.data());
            std::vector<T> tau(size), q_bar(size), v_bar(size), a_bar(size), tau_other(size);
            articulus::simd::detail::rnea_keep_state(model, workspace, state, in.q.data(),
                in.v.data(), in.a.data(), external, tau.data());
            articulus::simd::rnea(model, workspace, other.q.data(), other.v.data(), other.a.data(),
                static_cast<const T*>(nullptr), tau_other.data());
            articulus::simd::detail::rnea_vjp_from_state(model, workspace, state, in.v.data(),
                in.a.data(), in.tau_bar.data(), external, q_bar.data(), v_bar.data(), a_bar.data());
            const T tolerance = std::is_same_v<T, float> ? T(1e-4) : T(1e-12);
            for (std::size_t i = 0; i < size; ++i) {
                expect_near(tau[i], tau_reference[i], tolerance, "SIMD kept-state rnea tau");
                expect_near(q_bar[i], q_bar_reference[i], tolerance, "SIMD kept-state q_bar");
                expect_near(v_bar[i], v_bar_reference[i], tolerance, "SIMD kept-state v_bar");
                expect_near(a_bar[i], a_bar_reference[i], tolerance, "SIMD kept-state a_bar");
            }
        }
    }

    template <class T, int Width> void test_rnea_vjp_from_state_models(int threads)
    {
        test_rnea_vjp_from_state<T, Width>(models::branching_tree<T>(), threads);
        test_rnea_vjp_from_state<T, Width>(simd_mimic::make_model<T>(false), threads);
        test_rnea_vjp_from_state<T, Width>(simd_mimic::make_model<T>(true), threads);
    }

    // The kept-factorization pair (simd/detail/inverse_mass_matvec_factors.hpp) must give
    // simd::inverse_mass_matvec_vjp()'s z and cotangents, as test_aba_vjp_from_factors does.
    template <class T, int Width>
    void test_inverse_mass_matvec_vjp_from_factors(const articulus::Model<T>& model, int threads)
    {
        const int batch_size = 3 * Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        const simd_mimic::Inputs<T> other = simd_mimic::make_inputs(model, batch_size + 1);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        const std::size_t size = static_cast<std::size_t>(nv) * batch_size;
        std::vector<T> z_reference(size), q_bar_reference(size), x_bar_reference(size);
        articulus::simd::inverse_mass_matvec_vjp(model, workspace, in.q.data(), in.x.data(),
            in.a_bar.data(), z_reference.data(), q_bar_reference.data(), x_bar_reference.data());

        using Factors = articulus::simd::detail::AbaFactors<T, Width>;
        std::vector<articulus::simd::Pack<T, Width>> storage(Factors::packs(model, workspace));
        Factors factors(model, workspace, storage.data());
        std::vector<T> z(size), q_bar(size), x_bar(size), z_other(size);
        articulus::simd::detail::inverse_mass_matvec_keep_factors(
            model, workspace, factors, in.q.data(), in.x.data(), z.data());
        articulus::simd::inverse_mass_matvec(
            model, workspace, other.q.data(), other.x.data(), z_other.data());
        articulus::simd::detail::inverse_mass_matvec_vjp_from_factors(model, workspace, factors,
            in.q.data(), z.data(), in.a_bar.data(), q_bar.data(), x_bar.data());
        const T tolerance = std::is_same_v<T, float> ? T(1e-3) : T(1e-10);
        for (std::size_t i = 0; i < size; ++i) {
            expect_near(z[i], z_reference[i], tolerance, "SIMD kept-factor Minv x z");
            expect_near(q_bar[i], q_bar_reference[i], tolerance, "SIMD kept-factor Minv x q_bar");
            expect_near(x_bar[i], x_bar_reference[i], tolerance, "SIMD kept-factor Minv x x_bar");
        }
    }

    template <class T, int Width> void test_inverse_mass_matvec_vjp_from_factors_models(int threads)
    {
        test_inverse_mass_matvec_vjp_from_factors<T, Width>(models::branching_tree<T>(), threads);
        test_inverse_mass_matvec_vjp_from_factors<T, Width>(
            simd_mimic::make_model<T>(false), threads);
        test_inverse_mass_matvec_vjp_from_factors<T, Width>(
            simd_mimic::make_model<T>(true), threads);
    }

    // The kept-center pair (simd/detail/centroidal_center.hpp) must give
    // simd::centroidal_momentum_vjp()'s h and cotangents, the workspace reused in between.
    template <class T, int Width>
    void test_centroidal_momentum_vjp_from_center(const articulus::Model<T>& model, int threads)
    {
        const int batch_size = 3 * Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        const simd_mimic::Inputs<T> other = simd_mimic::make_inputs(model, batch_size + 1);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        const std::size_t size = static_cast<std::size_t>(nv) * batch_size;
        const std::size_t wrenches = static_cast<std::size_t>(6) * batch_size;
        std::vector<T> h_bar(wrenches);
        for (std::size_t i = 0; i < wrenches; ++i) {
            h_bar[i] = in.a_bar[i % size] + T(0.1) * static_cast<T>(i % 7);
        }
        std::vector<T> h_reference(wrenches), q_bar_reference(size), v_bar_reference(size);
        articulus::simd::centroidal_momentum_vjp(model, workspace, in.q.data(), in.v.data(),
            h_bar.data(), q_bar_reference.data(), v_bar_reference.data(), h_reference.data());

        std::vector<T> h(wrenches), center(wrenches), h_other(wrenches), q_bar(size), v_bar(size);
        articulus::simd::detail::centroidal_momentum_keep_center(
            model, workspace, in.q.data(), in.v.data(), h.data(), center.data());
        articulus::simd::centroidal_momentum(
            model, workspace, other.q.data(), other.v.data(), h_other.data());
        articulus::simd::detail::centroidal_momentum_vjp_from_center(model, workspace, in.q.data(),
            in.v.data(), center.data(), h_bar.data(), q_bar.data(), v_bar.data());
        const T tolerance = std::is_same_v<T, float> ? T(1e-3) : T(1e-10);
        for (std::size_t i = 0; i < wrenches; ++i) {
            expect_near(h[i], h_reference[i], tolerance, "SIMD kept-center CMM h");
        }
        for (std::size_t i = 0; i < size; ++i) {
            expect_near(q_bar[i], q_bar_reference[i], tolerance, "SIMD kept-center CMM q_bar");
            expect_near(v_bar[i], v_bar_reference[i], tolerance, "SIMD kept-center CMM v_bar");
        }

        std::vector<T> y_ref(size), q_bar_t_ref(size), f_bar_ref(wrenches);
        articulus::simd::centroidal_map_transpose_matvec_vjp(model, workspace, in.q.data(),
            in.v.data(), h_bar.data(), y_ref.data(), q_bar_t_ref.data(), f_bar_ref.data());
        std::vector<T> y(size), y_other(size), q_bar_t(size), f_bar(wrenches);
        articulus::simd::detail::centroidal_map_transpose_matvec_keep_center(
            model, workspace, in.q.data(), h_bar.data(), y.data(), center.data());
        articulus::simd::centroidal_map_transpose_matvec(
            model, workspace, other.q.data(), h_bar.data(), y_other.data());
        articulus::simd::detail::centroidal_map_transpose_matvec_vjp_from_center(model, workspace,
            in.q.data(), center.data(), h_bar.data(), in.v.data(), q_bar_t.data(), f_bar.data());
        for (std::size_t i = 0; i < size; ++i) {
            expect_near(y[i], y_ref[i], tolerance, "SIMD kept-center A_G^T f y");
            expect_near(q_bar_t[i], q_bar_t_ref[i], tolerance, "SIMD kept-center A_G^T f q_bar");
        }
        for (std::size_t i = 0; i < wrenches; ++i) {
            expect_near(f_bar[i], f_bar_ref[i], tolerance, "SIMD kept-center A_G^T f f_bar");
        }

        std::vector<T> dh_ref(wrenches), q_bar_dh_ref(size), v_bar_dh_ref(size), a_bar_dh_ref(size);
        articulus::simd::centroidal_momentum_time_variation_vjp(model, workspace, in.q.data(),
            in.v.data(), in.a.data(), h_bar.data(), q_bar_dh_ref.data(), v_bar_dh_ref.data(),
            a_bar_dh_ref.data(), dh_ref.data());
        std::vector<T> dh(wrenches), dh_other(wrenches), q_bar_dh(size), v_bar_dh(size),
            a_bar_dh(size);
        articulus::simd::detail::centroidal_momentum_time_variation_keep_center(
            model, workspace, in.q.data(), in.v.data(), in.a.data(), dh.data(), center.data());
        articulus::simd::centroidal_momentum_time_variation(model, workspace, other.q.data(),
            other.v.data(), other.a.data(), h_other.data(), dh_other.data());
        articulus::simd::detail::centroidal_momentum_time_variation_vjp_from_center(model,
            workspace, in.q.data(), in.v.data(), in.a.data(), center.data(), h_bar.data(),
            q_bar_dh.data(), v_bar_dh.data(), a_bar_dh.data());
        for (std::size_t i = 0; i < wrenches; ++i) {
            expect_near(dh[i], dh_ref[i], tolerance, "SIMD kept-center dh/dt");
        }
        for (std::size_t i = 0; i < size; ++i) {
            expect_near(q_bar_dh[i], q_bar_dh_ref[i], tolerance, "SIMD kept-center dh/dt q_bar");
            expect_near(v_bar_dh[i], v_bar_dh_ref[i], tolerance, "SIMD kept-center dh/dt v_bar");
            expect_near(a_bar_dh[i], a_bar_dh_ref[i], tolerance, "SIMD kept-center dh/dt a_bar");
        }
    }

    template <class T, int Width> void test_centroidal_momentum_vjp_from_center_models(int threads)
    {
        test_centroidal_momentum_vjp_from_center<T, Width>(models::branching_tree<T>(), threads);
        test_centroidal_momentum_vjp_from_center<T, Width>(
            simd_mimic::make_model<T>(false), threads);
        test_centroidal_momentum_vjp_from_center<T, Width>(
            simd_mimic::make_model<T>(true), threads);
    }

    template <class T, int Width> void test_kept_factors_public_api()
    {
        namespace simd = articulus::simd;
        articulus::Model<T> model = models::branching_tree<T>();
        model.add_frame("kept_factors_tip", model.num_bodies() - 1, articulus::SE3<T>::identity());
        const articulus::ContactSet<T> contacts(model,
            { { model.frame_index("kept_factors_tip"), articulus::ContactKind::Point,
                articulus::ReferenceFrame::LocalWorldAligned } });
        const int batch = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const int mc = contacts.force_dimension();
        simd::Workspace<T, Width> ws(model, batch);

        std::vector<T> q(static_cast<std::size_t>(batch) * nq, T(0));
        std::vector<T> v(static_cast<std::size_t>(batch) * nv, T(0)), tau(v), bar_v(v);
        std::vector<T> bar_q(static_cast<std::size_t>(batch) * nv, T(0));
        std::vector<T> bar_l(static_cast<std::size_t>(batch) * mc, T(0));
        for (int r = 0; r < batch; ++r) {
            articulus::neutral(model, q.data() + static_cast<std::size_t>(r) * nq);
            q[static_cast<std::size_t>(r) * nq] = T(0.1) * T(r + 1);
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(r) * nv + i;
                v[idx] = T(0.1) * T((i * 3 + r) % 7 - 3);
                tau[idx] = T(0.2) * T((i * 5 + r) % 9 - 4);
                bar_v[idx] = T(0.15) * T((i * 7 + r) % 11 - 5);
                bar_q[idx] = T(0.12) * T((i * 2 + r) % 5 - 2);
            }
            for (int i = 0; i < mc; ++i) {
                bar_l[static_cast<std::size_t>(r) * mc + i] = T(0.1) * T(i + r + 1);
            }
        }

        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-11);

        // 1. AbaFactors: aba, inverse_mass_matvec, step.
        simd::AbaFactors<T, Width> aba_f(model, ws);
        expect(aba_f.robots() == static_cast<std::size_t>(batch)
                && aba_f.nv() == static_cast<std::size_t>(nv),
            "simd::AbaFactors metadata");

        std::vector<T> a_k(v.size()), tb_k(v.size()), qb_k(v.size()), vb_k(v.size());
        std::vector<T> a_r(v.size()), tb_r(v.size()), qb_r(v.size()), vb_r(v.size());
        simd::aba_vjp(model, ws, q.data(), v.data(), tau.data(), bar_v.data(), a_r.data(),
            tb_r.data(), qb_r.data(), vb_r.data());
        simd::aba_keep_factors(model, ws, aba_f, q.data(), v.data(), tau.data(), a_k.data());
        simd::aba_vjp_from_factors(model, ws, aba_f, q.data(), v.data(), tau.data(), bar_v.data(),
            tb_k.data(), qb_k.data(), vb_k.data());
        for (std::size_t i = 0; i < v.size(); ++i) {
            expect_near(a_k[i], a_r[i], tol, "simd public aba_keep_factors a");
            expect_near(tb_k[i], tb_r[i], tol, "simd public aba_vjp_from_factors tau_bar");
            expect_near(qb_k[i], qb_r[i], tol, "simd public aba_vjp_from_factors q_bar");
            expect_near(vb_k[i], vb_r[i], tol, "simd public aba_vjp_from_factors v_bar");
        }

        std::vector<T> z_k(v.size()), qzb_k(v.size()), xzb_k(v.size());
        std::vector<T> z_r(v.size()), qzb_r(v.size()), xzb_r(v.size());
        simd::inverse_mass_matvec_vjp(
            model, ws, q.data(), tau.data(), bar_v.data(), z_r.data(), qzb_r.data(), xzb_r.data());
        simd::inverse_mass_matvec_keep_factors(model, ws, aba_f, q.data(), tau.data(), z_k.data());
        simd::inverse_mass_matvec_vjp_from_factors(
            model, ws, aba_f, q.data(), bar_v.data(), qzb_k.data(), xzb_k.data());
        for (std::size_t i = 0; i < v.size(); ++i) {
            expect_near(z_k[i], z_r[i], tol, "simd public inverse_mass_matvec_keep_factors z");
            expect_near(qzb_k[i], qzb_r[i], tol, "simd public inverse_mass_matvec_vjp q_bar");
            expect_near(xzb_k[i], xzb_r[i], tol, "simd public inverse_mass_matvec_vjp x_bar");
        }

        const T dt = T(0.01);
        std::vector<T> qn_k(q.size()), vn_k(v.size());
        std::vector<T> sqb_k(v.size()), svb_k(v.size()), stb_k(v.size());
        simd::step_keep_factors(
            model, ws, aba_f, q.data(), v.data(), tau.data(), dt, qn_k.data(), vn_k.data());
        simd::step_vjp_from_factors(model, ws, aba_f, q.data(), v.data(), tau.data(), dt,
            vn_k.data(), bar_q.data(), bar_v.data(), sqb_k.data(), svb_k.data(), stb_k.data());
        for (std::size_t i = 0; i < v.size(); ++i) {
            expect(std::isfinite(sqb_k[i]) && std::isfinite(svb_k[i]) && std::isfinite(stb_k[i]),
                "simd public step_vjp_from_factors finite");
        }

        // 2. ConstrainedAbaFactors: Recursive and Direct, plus solver mismatch rejection.
        for (auto solver : { articulus::ConstraintSolver::Recursive,
                 articulus::ConstraintSolver::Direct }) {
            articulus::ConstraintSettings<T> settings;
            settings.solver = solver;
            simd::ConstrainedAbaFactors<T, Width> cf(model, contacts, ws, solver);
            expect(cf.is_direct() == (solver == articulus::ConstraintSolver::Direct),
                "simd::ConstrainedAbaFactors::is_direct");

            std::vector<T> ca(v.size()), cl(bar_l.size()), cqb(v.size()), cvb(v.size()),
                ctb(v.size());
            simd::constrained_aba_keep_factors(model, ws, contacts, cf, q.data(), v.data(),
                tau.data(), settings, ca.data(), cl.data());
            simd::constrained_aba_vjp_from_factors(model, ws, contacts, cf, q.data(), v.data(),
                bar_v.data(), bar_l.data(), settings, cqb.data(), cvb.data(), ctb.data());
            expect(std::isfinite(cqb[0]) && std::isfinite(ctb[0]),
                "simd public constrained_aba_vjp_from_factors finite");

            std::vector<T> cqn(q.size()), cvn(v.size());
            simd::constrained_step_keep_factors(model, ws, contacts, cf, q.data(), v.data(),
                tau.data(), dt, settings, cqn.data(), cvn.data(), cl.data());
            simd::constrained_step_vjp_from_factors(model, ws, contacts, cf, q.data(), v.data(), dt,
                cvn.data(), bar_q.data(), bar_v.data(), bar_l.data(), settings, cqb.data(),
                cvb.data(), ctb.data());
            expect(std::isfinite(cqb[0]) && std::isfinite(cvb[0]),
                "simd public constrained_step_vjp_from_factors finite");

            std::vector<T> vp(v.size()), imp(bar_l.size());
            simd::impulse_dynamics_keep_factors(model, ws, contacts, cf, q.data(), v.data(), T(0.2),
                settings, vp.data(), imp.data());
            simd::impulse_dynamics_vjp_from_factors(model, ws, contacts, cf, q.data(), v.data(),
                T(0.2), bar_v.data(), bar_l.data(), settings, cqb.data(), cvb.data());
            expect(std::isfinite(cqb[0]) && std::isfinite(cvb[0]),
                "simd public impulse_dynamics_vjp_from_factors finite");

            articulus::ConstraintSettings<T> wrong = settings;
            wrong.solver = (solver == articulus::ConstraintSolver::Direct)
                ? articulus::ConstraintSolver::Recursive
                : articulus::ConstraintSolver::Direct;
            expect_throws_as<std::invalid_argument>(
                [&] {
                    simd::constrained_aba_keep_factors(model, ws, contacts, cf, q.data(), v.data(),
                        tau.data(), wrong, ca.data(), cl.data());
                },
                "simd::ConstrainedAbaFactors solver mismatch must throw");
        }
    }

    TestCases cases()
    {
        return {
            { "vjp_match_scalar<float, native>",
                [] { test_vjp_match_scalar<float, articulus::simd::native_width_v<float>>(); } },
            { "vjp_match_scalar<double, native>",
                [] { test_vjp_match_scalar<double, articulus::simd::native_width_v<double>>(); } },
            { "vjp_match_scalar<double, 1>", [] { test_vjp_match_scalar<double, 1>(); } },
            { "inverse_mass_matvec_vjp_match_scalar<float, native>",
                [] {
                    test_inverse_mass_matvec_vjp_match_scalar<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "inverse_mass_matvec_vjp_match_scalar<double, native>",
                [] {
                    test_inverse_mass_matvec_vjp_match_scalar<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "inverse_mass_matvec_vjp_match_scalar<double, 1>",
                [] { test_inverse_mass_matvec_vjp_match_scalar<double, 1>(); } },
            { "mimic<float, native>(1)",
                [] { test_mimic_vjp<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] { test_mimic_vjp<double, articulus::simd::native_width_v<double>>(1); } },
            { "mimic<double, native>(2)",
                [] { test_mimic_vjp<double, articulus::simd::native_width_v<double>>(2); } },
            { "mimic<double, 1>(1)", [] { test_mimic_vjp<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] { test_mimic_vjp<float, articulus::simd::native_width_v<float>>(1, true); } },
            { "mimic<double, native>(2, true)",
                [] { test_mimic_vjp<double, articulus::simd::native_width_v<double>>(2, true); } },
            { "aba_vjp_from_factors<float, native>(2)",
                [] {
                    test_aba_vjp_from_factors_models<float, articulus::simd::native_width_v<float>>(
                        2);
                } },
            { "aba_vjp_from_factors<double, native>(1)",
                [] {
                    test_aba_vjp_from_factors_models<double,
                        articulus::simd::native_width_v<double>>(1);
                } },
            { "aba_vjp_from_factors<double, native>(2)",
                [] {
                    test_aba_vjp_from_factors_models<double,
                        articulus::simd::native_width_v<double>>(2);
                } },
            { "aba_vjp_from_factors<double, 1>(2)",
                [] { test_aba_vjp_from_factors_models<double, 1>(2); } },
            { "rnea_vjp_from_state<float, native>(2)",
                [] {
                    test_rnea_vjp_from_state_models<float, articulus::simd::native_width_v<float>>(
                        2);
                } },
            { "rnea_vjp_from_state<double, native>(1)",
                [] {
                    test_rnea_vjp_from_state_models<double,
                        articulus::simd::native_width_v<double>>(1);
                } },
            { "rnea_vjp_from_state<double, native>(2)",
                [] {
                    test_rnea_vjp_from_state_models<double,
                        articulus::simd::native_width_v<double>>(2);
                } },
            { "rnea_vjp_from_state<double, 1>(2)",
                [] { test_rnea_vjp_from_state_models<double, 1>(2); } },
            { "inverse_mass_matvec_vjp_from_factors<float, native>(2)",
                [] {
                    test_inverse_mass_matvec_vjp_from_factors_models<float,
                        articulus::simd::native_width_v<float>>(2);
                } },
            { "inverse_mass_matvec_vjp_from_factors<double, native>(2)",
                [] {
                    test_inverse_mass_matvec_vjp_from_factors_models<double,
                        articulus::simd::native_width_v<double>>(2);
                } },
            { "inverse_mass_matvec_vjp_from_factors<double, 1>(1)",
                [] { test_inverse_mass_matvec_vjp_from_factors_models<double, 1>(1); } },
            { "centroidal_momentum_vjp_from_center<float, native>(2)",
                [] {
                    test_centroidal_momentum_vjp_from_center_models<float,
                        articulus::simd::native_width_v<float>>(2);
                } },
            { "centroidal_momentum_vjp_from_center<double, native>(1)",
                [] {
                    test_centroidal_momentum_vjp_from_center_models<double,
                        articulus::simd::native_width_v<double>>(1);
                } },
            { "centroidal_momentum_vjp_from_center<double, 1>(2)",
                [] { test_centroidal_momentum_vjp_from_center_models<double, 1>(2); } },
            { "kept_factors_public_api<double, native>",
                [] {
                    test_kept_factors_public_api<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "kept_factors_public_api<float, native>",
                [] {
                    test_kept_factors_public_api<float,
                        articulus::simd::native_width_v<float>>();
                } },
        };
    }

} // namespace articulus_test::simd_vjp
