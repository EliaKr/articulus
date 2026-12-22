#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_all_joints
{
    namespace
    {
        template <class T> void test_all_joints_identities()
        {
            const auto model = make_all_joints_model<T>();
            const int nq = model.nq();
            const int nv = model.nv();
            const T tol = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);

            std::vector<T> q0(static_cast<std::size_t>(nq));
            std::vector<T> q(static_cast<std::size_t>(nq));
            std::vector<T> v_step(static_cast<std::size_t>(nv));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            std::vector<T> bar(static_cast<std::size_t>(nv));

            articulus::neutral(model, q0.data());
            for (int i = 0; i < nv; ++i) {
                const T k = T(i + 1);
                v_step[i] = T(0.18) * std::sin(k * T(0.41));
                v[i] = T(0.11) * std::cos(k * T(0.31));
                a[i] = T(0.09) * std::sin(k * T(0.53));
                dq[i] = T(0.07) * std::cos(k * T(0.23));
                dv[i] = T(0.06) * std::sin(k * T(0.37));
                da[i] = T(0.05) * std::cos(k * T(0.29));
                dtau[i] = T(0.08) * std::sin(k * T(0.19));
                bar[i] = T(0.12) * std::cos(k * T(0.47));
            }
            articulus::integrate(model, q0.data(), v_step.data(), T(1), q.data());

            articulus::Workspace<T> ws(model);
            articulus::DerivativeWorkspace<T> dws(model);
            articulus::JvpWorkspace<T> jws(model);
            articulus::VjpWorkspace<T> vws(model);

            // 1. ABA(RNEA(a)) == a
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> a_rec(static_cast<std::size_t>(nv));
            articulus::rnea(model, ws, q.data(), v.data(), a.data(), tau.data());
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a_rec.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(a_rec[i], a[i], tol, "all_joints aba(rnea(a)) == a");
            }

            // 2. CRBA: M == M^T, M * a == rnea(q, 0, a) - rnea(q, 0, 0), Minv * M == I
            std::vector<T> M(static_cast<std::size_t>(nv) * nv);
            std::vector<T> Minv(static_cast<std::size_t>(nv) * nv);
            articulus::crba(model, ws, q.data(), M.data());
            articulus::inverse_mass_matrix(model, ws, q.data(), Minv.data());
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < nv; ++j) {
                    expect_near(M[i * nv + j], M[j * nv + i], tol, "all_joints M symmetry");
                    T prod = T(0);
                    for (int k = 0; k < nv; ++k) {
                        prod += Minv[i * nv + k] * M[k * nv + j];
                    }
                    expect_near(prod, i == j ? T(1) : T(0), tol, "all_joints Minv * M == I");
                }
            }

            std::vector<T> zero_v(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau_a(static_cast<std::size_t>(nv));
            std::vector<T> tau_0(static_cast<std::size_t>(nv));
            articulus::rnea(model, ws, q.data(), zero_v.data(), a.data(), tau_a.data());
            articulus::rnea(model, ws, q.data(), zero_v.data(), zero_v.data(), tau_0.data());
            for (int i = 0; i < nv; ++i) {
                T ma = T(0);
                for (int j = 0; j < nv; ++j) {
                    ma += M[i * nv + j] * a[j];
                }
                expect_near(ma, tau_a[i] - tau_0[i], tol, "all_joints M*a == tau(a) - tau(0)");
            }

            // 3. Dense derivatives vs JVP & VJP duality
            std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * nv);
            std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * nv);
            std::vector<T> dtau_da(static_cast<std::size_t>(nv) * nv);
            articulus::rnea_derivatives(
                model, ws, dws, q.data(), v.data(), a.data(), dtau_dq.data(), dtau_dv.data(),
                dtau_da.data());

            std::vector<T> da_dq(static_cast<std::size_t>(nv) * nv);
            std::vector<T> da_dv(static_cast<std::size_t>(nv) * nv);
            std::vector<T> da_dtau(static_cast<std::size_t>(nv) * nv);
            articulus::aba_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), da_dq.data(),
                da_dv.data(), da_dtau.data(), a_rec.data());
            for (int i = 0; i < nv * nv; ++i) {
                expect_near(da_dtau[i], Minv[i], tol, "all_joints da/dtau == Minv");
            }

            std::vector<T> rnea_dtau(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, ws, jws, q.data(), v.data(), a.data(), dq.data(), dv.data(),
                da.data(), tau_a.data(), rnea_dtau.data());
            for (int i = 0; i < nv; ++i) {
                T ref = T(0);
                for (int j = 0; j < nv; ++j) {
                    ref += dtau_dq[i * nv + j] * dq[j] + dtau_dv[i * nv + j] * dv[j]
                        + dtau_da[i * nv + j] * da[j];
                }
                expect_near(rnea_dtau[i], ref, tol, "all_joints rnea_jvp == dense * tangent");
            }

            std::vector<T> aba_da(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, ws, jws, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                dtau.data(), a_rec.data(), aba_da.data());
            for (int i = 0; i < nv; ++i) {
                T ref = T(0);
                for (int j = 0; j < nv; ++j) {
                    ref += da_dq[i * nv + j] * dq[j] + da_dv[i * nv + j] * dv[j]
                        + da_dtau[i * nv + j] * dtau[j];
                }
                expect_near(aba_da[i], ref, tol, "all_joints aba_jvp == dense * tangent");
            }

            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> v_bar(static_cast<std::size_t>(nv));
            std::vector<T> a_bar(static_cast<std::size_t>(nv));
            articulus::rnea_vjp(model, ws, vws, q.data(), v.data(), a.data(), bar.data(),
                tau_a.data(), q_bar.data(), v_bar.data(), a_bar.data());
            T lhs = T(0), rhs = T(0);
            for (int i = 0; i < nv; ++i) {
                lhs += bar[i] * rnea_dtau[i];
                rhs += q_bar[i] * dq[i] + v_bar[i] * dv[i] + a_bar[i] * da[i];
            }
            expect_near(lhs, rhs, tol, "all_joints rnea_vjp duality");

            std::vector<T> tau_bar(static_cast<std::size_t>(nv));
            articulus::aba_vjp(model, ws, vws, q.data(), v.data(), tau.data(), bar.data(),
                a_rec.data(), tau_bar.data(), q_bar.data(), v_bar.data());
            lhs = T(0);
            rhs = T(0);
            for (int i = 0; i < nv; ++i) {
                lhs += bar[i] * aba_da[i];
                rhs += q_bar[i] * dq[i] + v_bar[i] * dv[i] + tau_bar[i] * dtau[i];
            }
            expect_near(lhs, rhs, tol, "all_joints aba_vjp duality");

            // 4. Center of mass: v_com == J_com * v
            articulus::Vec3<T> com { }, v_com { };
            articulus::center_of_mass(model, ws, q.data(), v.data(), &com, &v_com);
            std::vector<T> jcom(static_cast<std::size_t>(3) * nv);
            articulus::center_of_mass_jacobian(model, ws, q.data(), jcom.data());
            for (int r = 0; r < 3; ++r) {
                T prod = T(0);
                for (int c = 0; c < nv; ++c) {
                    prod += jcom[c * 3 + r] * v[c];
                }
                expect_near(prod, v_com[r], tol, "all_joints v_com == J_com * v");
            }
        }
    } // namespace

    TestCases cases()
    {
        return {
            { "identities<float>", [] { test_all_joints_identities<float>(); } },
            { "identities<double>", [] { test_all_joints_identities<double>(); } },
        };
    }

} // namespace articulus_test::scalar_all_joints
