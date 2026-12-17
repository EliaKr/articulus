#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_all_joints
{
    namespace
    {
        template <class T> void test_all_joints_simd_parity()
        {
            const auto model = make_all_joints_model<T>();
            // Non-multiple of AVX2 width (4 for double, 8 for float) to exercise tail lanes.
            constexpr int B = 9;
            const int nq = model.nq();
            const int nv = model.nv();
            const T tol = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);

            articulus::BatchState<T> state(model, B);
            std::vector<T> dq(static_cast<std::size_t>(B) * nv);
            std::vector<T> dv(static_cast<std::size_t>(B) * nv);
            std::vector<T> da(static_cast<std::size_t>(B) * nv);
            std::vector<T> dtau(static_cast<std::size_t>(B) * nv);
            std::vector<T> bar(static_cast<std::size_t>(B) * nv);

            std::vector<T> q0(static_cast<std::size_t>(nq));
            std::vector<T> v_step(static_cast<std::size_t>(nv));
            articulus::neutral(model, q0.data());
            for (int env = 0; env < B; ++env) {
                const T s = T(env + 1) / T(B + 1);
                for (int k = 0; k < nv; ++k) {
                    v_step[k] = T(0.16) * std::sin(T(k + 1) * T(0.39) + s);
                }
                articulus::integrate(model, q0.data(), v_step.data(), T(1), state.q_of(env));
                for (int k = 0; k < nv; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(env) * nv + k;
                    state.v_of(env)[k] = T(0.09) * std::cos(T(k + 1) * T(0.27) + s);
                    state.a_of(env)[k] = T(0.07) * std::sin(T(k + 1) * T(0.43) - s);
                    state.tau_of(env)[k] = T(0.11) * std::cos(T(k + 1) * T(0.21) + s);
                    dq[idx] = T(0.05) * std::sin(T(k + 1) * T(0.17) + s);
                    dv[idx] = T(0.04) * std::cos(T(k + 1) * T(0.31) - s);
                    da[idx] = T(0.03) * std::sin(T(k + 1) * T(0.53) + s);
                    dtau[idx] = T(0.06) * std::cos(T(k + 1) * T(0.19) + s);
                    bar[idx] = T(0.08) * std::sin(T(k + 1) * T(0.47) - s);
                }
            }

            articulus::simd::Batch<T> batch(model, B, 2);
            batch.state() = state;

            // 1. RNEA
            articulus::simd::rnea(model, batch);
            const std::vector<T> got_rnea = batch.state().tau;

            // 2. ABA
            batch.state() = state;
            articulus::simd::aba(model, batch);
            const std::vector<T> got_aba = batch.state().a;

            // 3. CRBA & Minv
            batch.state() = state;
            std::vector<T> got_M(static_cast<std::size_t>(B) * nv * nv);
            std::vector<T> got_Minv(static_cast<std::size_t>(B) * nv * nv);
            articulus::simd::crba(model, batch, got_M.data());
            articulus::simd::inverse_mass_matrix(model, batch, got_Minv.data());

            // 4. RNEA-JVP & ABA-VJP
            std::vector<T> got_rnea_primal(static_cast<std::size_t>(B) * nv);
            std::vector<T> got_rnea_dtau(static_cast<std::size_t>(B) * nv);
            articulus::simd::rnea_jvp(model, batch.workspace(), state.q.data(), state.v.data(),
                state.a.data(), dq.data(), dv.data(), da.data(), got_rnea_primal.data(),
                got_rnea_dtau.data());

            std::vector<T> got_aba_primal(static_cast<std::size_t>(B) * nv);
            std::vector<T> got_tau_bar(static_cast<std::size_t>(B) * nv);
            std::vector<T> got_q_bar(static_cast<std::size_t>(B) * nv);
            std::vector<T> got_v_bar(static_cast<std::size_t>(B) * nv);
            articulus::simd::aba_vjp(model, batch.workspace(), state.q.data(), state.v.data(),
                state.tau.data(), bar.data(), got_aba_primal.data(), got_tau_bar.data(),
                got_q_bar.data(), got_v_bar.data());

            // Compare every environment against scalar CPU
            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jws(model);
            articulus::VjpWorkspace<T> vws(model);
            std::vector<T> ref_tau(static_cast<std::size_t>(nv));
            std::vector<T> ref_a(static_cast<std::size_t>(nv));
            std::vector<T> ref_M(static_cast<std::size_t>(nv) * nv);
            std::vector<T> ref_Minv(static_cast<std::size_t>(nv) * nv);
            std::vector<T> ref_dtau(static_cast<std::size_t>(nv));
            std::vector<T> ref_tau_bar(static_cast<std::size_t>(nv));
            std::vector<T> ref_q_bar(static_cast<std::size_t>(nv));
            std::vector<T> ref_v_bar(static_cast<std::size_t>(nv));

            for (int env = 0; env < B; ++env) {
                const std::size_t off = static_cast<std::size_t>(env) * nv;
                const std::size_t moff = static_cast<std::size_t>(env) * nv * nv;

                articulus::rnea(
                    model, ws, state.q_of(env), state.v_of(env), state.a_of(env), ref_tau.data());
                articulus::aba(
                    model, ws, state.q_of(env), state.v_of(env), state.tau_of(env), ref_a.data());
                articulus::crba(model, ws, state.q_of(env), ref_M.data());
                articulus::inverse_mass_matrix(model, ws, state.q_of(env), ref_Minv.data());
                articulus::rnea_jvp(model, ws, jws, state.q_of(env), state.v_of(env),
                    state.a_of(env), dq.data() + off, dv.data() + off, da.data() + off,
                    ref_tau.data(), ref_dtau.data());
                articulus::aba_vjp(model, ws, vws, state.q_of(env), state.v_of(env),
                    state.tau_of(env), bar.data() + off, ref_a.data(), ref_tau_bar.data(),
                    ref_q_bar.data(), ref_v_bar.data());

                for (int k = 0; k < nv; ++k) {
                    expect_near(got_rnea[off + k], ref_tau[k], tol, "simd all_joints rnea");
                    expect_near(got_aba[off + k], ref_a[k], tol, "simd all_joints aba");
                    expect_near(
                        got_rnea_dtau[off + k], ref_dtau[k], tol, "simd all_joints rnea_jvp");
                    expect_near(
                        got_tau_bar[off + k], ref_tau_bar[k], tol, "simd all_joints aba_vjp tau");
                    expect_near(got_q_bar[off + k], ref_q_bar[k], tol, "simd all_joints aba_vjp q");
                    expect_near(got_v_bar[off + k], ref_v_bar[k], tol, "simd all_joints aba_vjp v");
                }
                for (int k = 0; k < nv * nv; ++k) {
                    expect_near(got_M[moff + k], ref_M[k], tol, "simd all_joints crba");
                    expect_near(got_Minv[moff + k], ref_Minv[k], tol, "simd all_joints minv");
                }
            }
        }
    } // namespace

    TestCases cases()
    {
        return {
            { "parity<float>", [] { test_all_joints_simd_parity<float>(); } },
            { "parity<double>", [] { test_all_joints_simd_parity<double>(); } },
        };
    }

} // namespace articulus_test::simd_all_joints
