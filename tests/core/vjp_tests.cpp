#include <articulus/articulus.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/detail/aba_factors.hpp>
#include <articulus/algorithm/detail/centroidal_center.hpp>
#include <articulus/algorithm/detail/inverse_mass_matvec_factors.hpp>
#include <articulus/algorithm/detail/rnea_state.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/kept_factors.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_vjp
{

    template <class T> T vjp_scaled_tol(T expected, T base)
    {
        return std::is_same_v<T, float> ? base * std::max(T(1), std::abs(expected)) : base;
    }

    // rnea_vjp() must agree with two independent oracles: the dense
    // rnea_derivatives()+crba() Jacobians contracted with tau_bar (an exact,
    // not approximate, equality -- q_bar = dtau_dq^T . tau_bar, v_bar =
    // dtau_dv^T . tau_bar, a_bar = M . tau_bar), and the adjoint
    // dot-product identity against the independent forward-mode rnea_jvp():
    // tau_bar . dtau = q_bar . dq + v_bar . dv + a_bar . da for every
    // tangent direction, which holds to floating-point precision (stronger
    // than a finite-difference check).
    template <class T> void test_rnea_vjp()
    {
        Random random(0x2d6f91c8ULL);
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);
        const T exact_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-8);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> tau_bar(static_cast<std::size_t>(nv));
            for (auto* values : { &v, &a, &tau_bar }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> v_bar(static_cast<std::size_t>(nv));
            std::vector<T> a_bar(static_cast<std::size_t>(nv));
            articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar.data(),
                tau.data(), q_bar.data(), v_bar.data(), a_bar.data());

            std::vector<T> tau_reference(static_cast<std::size_t>(nv));
            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau_reference.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(tau[r], tau_reference[r], vjp_scaled_tol(tau_reference[r], primal_tol),
                    "rnea_vjp primal tau");
            }

            articulus::DerivativeWorkspace<T> derivatives(model);
            std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
                dtau_dq.data(), dtau_dv.data());
            std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::crba(model, workspace, q.data(), M.data());
            for (int col = 0; col < nv; ++col) {
                T expected_q { }, expected_v { }, expected_a { };
                for (int row = 0; row < nv; ++row) {
                    const std::size_t index
                        = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(col);
                    expected_q += dtau_dq[index] * tau_bar[static_cast<std::size_t>(row)];
                    expected_v += dtau_dv[index] * tau_bar[static_cast<std::size_t>(row)];
                    expected_a += M[index] * tau_bar[static_cast<std::size_t>(row)];
                }
                const std::size_t c = static_cast<std::size_t>(col);
                expect_near(q_bar[c], expected_q, vjp_scaled_tol(expected_q, exact_tol),
                    "rnea_vjp q_bar vs dense Jacobian^T");
                expect_near(v_bar[c], expected_v, vjp_scaled_tol(expected_v, exact_tol),
                    "rnea_vjp v_bar vs dense Jacobian^T");
                expect_near(a_bar[c], expected_a, vjp_scaled_tol(expected_a, exact_tol),
                    "rnea_vjp a_bar vs mass matrix");
            }

            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            for (auto* values : { &dq, &dv, &da }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }
            std::vector<T> tau2(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                dv.data(), da.data(), tau2.data(), dtau.data());
            T lhs { }, rhs { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                lhs += tau_bar[idx] * dtau[idx];
                rhs += q_bar[idx] * dq[idx] + v_bar[idx] * dv[idx] + a_bar[idx] * da[idx];
            }
            expect_near(lhs, rhs, vjp_scaled_tol(rhs, exact_tol),
                "rnea_vjp/rnea_jvp adjoint dot-product identity");
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
    }

    // aba_vjp() must agree with two independent oracles, mirroring
    // test_aba_jvp(): the dense aba_derivatives() Jacobians contracted with
    // a_bar, and the adjoint dot-product identity against the independent
    // forward-mode aba_jvp(): a_bar . da = tau_bar . dtau + q_bar . dq +
    // v_bar . dv for every tangent direction. Both the mimic and non-mimic
    // cluster paths are checked (unlike aba_jvp's own test, aba_vjp needs no
    // separate "no_mimic" case solely for a model aba_jvp would reject --
    // mimic support here reuses aba_jvp's existing cluster recursion).
    template <class T> void test_aba_vjp()
    {
        Random random(0x3a7c4e19ULL);
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);
        const T exact_tol = std::is_same_v<T, float> ? T(3e-3) : T(1e-7);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> a_bar(static_cast<std::size_t>(nv));
            for (auto* values : { &v, &tau, &a_bar }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> tau_bar(static_cast<std::size_t>(nv));
            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> v_bar(static_cast<std::size_t>(nv));
            articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
                a.data(), tau_bar.data(), q_bar.data(), v_bar.data());

            std::vector<T> a_reference(static_cast<std::size_t>(nv));
            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a_reference.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(a[r], a_reference[r], vjp_scaled_tol(a_reference[r], primal_tol),
                    "aba_vjp primal a");
            }

            articulus::DerivativeWorkspace<T> derivatives(model);
            std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                tau.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());
            for (int col = 0; col < nv; ++col) {
                T expected_q { }, expected_v { }, expected_tau { };
                for (int row = 0; row < nv; ++row) {
                    const std::size_t index
                        = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(col);
                    expected_q += ddq_dq[index] * a_bar[static_cast<std::size_t>(row)];
                    expected_v += ddq_dv[index] * a_bar[static_cast<std::size_t>(row)];
                    expected_tau += ddq_dtau[index] * a_bar[static_cast<std::size_t>(row)];
                }
                const std::size_t c = static_cast<std::size_t>(col);
                expect_near(q_bar[c], expected_q, vjp_scaled_tol(expected_q, exact_tol),
                    "aba_vjp q_bar vs dense Jacobian^T");
                expect_near(v_bar[c], expected_v, vjp_scaled_tol(expected_v, exact_tol),
                    "aba_vjp v_bar vs dense Jacobian^T");
                expect_near(tau_bar[c], expected_tau, vjp_scaled_tol(expected_tau, exact_tol),
                    "aba_vjp tau_bar vs dense Minv^T");
            }

            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            for (auto* values : { &dq, &dv, &dtau }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }
            std::vector<T> a2(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), a2.data(), da.data());
            T lhs { }, rhs { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                lhs += a_bar[idx] * da[idx];
                rhs += tau_bar[idx] * dtau[idx] + q_bar[idx] * dq[idx] + v_bar[idx] * dv[idx];
            }
            expect_near(lhs, rhs, vjp_scaled_tol(rhs, exact_tol),
                "aba_vjp/aba_jvp adjoint dot-product identity");
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model_no_mimic().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
    }

    // mass_matvec_vjp/inverse_mass_matvec_vjp must agree with the adjoint dot-product identity
    // against a central finite difference of mass_matvec()/inverse_mass_matvec() themselves (the
    // only oracle available: no other function in this library differentiates M(q) with respect to
    // q, so there is no independent dense reference to contract against), plus their
    // own primal output matching mass_matvec()/inverse_mass_matvec() exactly.
    template <class T> void test_inverse_mass_matvec_vjp()
    {
        Random random(0x6c1f0a9dULL);
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-9);
        const T fd_mass_tol = std::is_same_v<T, float> ? T(5e-2) : T(1e-7);
        const T fd_inv_tol = std::is_same_v<T, float> ? T(5e-2) : T(5e-6);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            std::vector<T> y_bar(static_cast<std::size_t>(nv));
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dx(static_cast<std::size_t>(nv));
            for (auto* values : { &x, &y_bar, &dq, &dx }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            articulus::JvpWorkspace<T> jvpws(model);
            const T epsilon = std::is_same_v<T, float>
                ? T(2e-3)
                : articulus::math::constants<T>::finite_difference_step;
            std::vector<T> q_plus(static_cast<std::size_t>(nq));
            std::vector<T> q_minus(static_cast<std::size_t>(nq));
            articulus::integrate(model, q.data(), dq.data(), epsilon, q_plus.data());
            articulus::integrate(model, q.data(), dq.data(), -epsilon, q_minus.data());
            std::vector<T> x_plus(static_cast<std::size_t>(nv));
            std::vector<T> x_minus(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                x_plus[idx] = x[idx] + epsilon * dx[idx];
                x_minus[idx] = x[idx] - epsilon * dx[idx];
            }

            // mass_matvec_vjp vs finite difference of mass_matvec.
            std::vector<T> y(static_cast<std::size_t>(nv));
            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> x_bar(static_cast<std::size_t>(nv));
            articulus::mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(), y_bar.data(),
                y.data(), q_bar.data(), x_bar.data());

            std::vector<T> y_direct(static_cast<std::size_t>(nv));
            articulus::mass_matvec(model, workspace, jvpws, q.data(), x.data(), y_direct.data());
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                expect_near(y[idx], y_direct[idx], vjp_scaled_tol(y_direct[idx], primal_tol),
                    "mass_matvec_vjp primal y vs mass_matvec");
            }

            std::vector<T> y_plus(static_cast<std::size_t>(nv));
            std::vector<T> y_minus(static_cast<std::size_t>(nv));
            articulus::mass_matvec(
                model, workspace, jvpws, q_plus.data(), x_plus.data(), y_plus.data());
            articulus::mass_matvec(
                model, workspace, jvpws, q_minus.data(), x_minus.data(), y_minus.data());
            T lhs { }, rhs { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const T dy = (y_plus[idx] - y_minus[idx]) / (T(2) * epsilon);
                lhs += y_bar[idx] * dy;
                rhs += q_bar[idx] * dq[idx] + x_bar[idx] * dx[idx];
            }
            expect_near(lhs, rhs, fd_mass_tol * std::max(T(1), std::abs(lhs)),
                "mass_matvec_vjp adjoint dot-product identity");

            // inverse_mass_matvec_vjp vs finite difference of inverse_mass_matvec.
            std::vector<T> z(static_cast<std::size_t>(nv));
            std::vector<T> qz_bar(static_cast<std::size_t>(nv));
            std::vector<T> xz_bar(static_cast<std::size_t>(nv));
            articulus::inverse_mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(),
                y_bar.data(), z.data(), qz_bar.data(), xz_bar.data());

            std::vector<T> z_direct(static_cast<std::size_t>(nv));
            articulus::inverse_mass_matvec(
                model, workspace, jvpws, q.data(), x.data(), z_direct.data());
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                expect_near(z[idx], z_direct[idx], vjp_scaled_tol(z_direct[idx], primal_tol),
                    "inverse_mass_matvec_vjp primal z vs inverse_mass_matvec");
            }

            std::vector<T> z_plus(static_cast<std::size_t>(nv));
            std::vector<T> z_minus(static_cast<std::size_t>(nv));
            articulus::inverse_mass_matvec(
                model, workspace, jvpws, q_plus.data(), x_plus.data(), z_plus.data());
            articulus::inverse_mass_matvec(
                model, workspace, jvpws, q_minus.data(), x_minus.data(), z_minus.data());
            T lhs2 { }, rhs2 { };
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const T dz = (z_plus[idx] - z_minus[idx]) / (T(2) * epsilon);
                lhs2 += y_bar[idx] * dz;
                rhs2 += qz_bar[idx] * dq[idx] + xz_bar[idx] * dx[idx];
            }
            expect_near(lhs2, rhs2, fd_inv_tol * std::max(T(1), std::abs(lhs2)),
                "inverse_mass_matvec_vjp adjoint dot-product identity");
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
        // M x is one RNEA without gravity at v = 0: the armature enters M, and the damping and
        // friction must not.
        const articulus::Model<T> chain = make_scalar_chain().template cast<T>();
        const auto n = static_cast<std::size_t>(chain.nv());
        std::vector<T> armature(n), damping(n), friction(n);
        for (std::size_t i = 0; i < n; ++i) {
            armature[i] = T(0.1) + T(0.05) * static_cast<T>(i);
            damping[i] = T(0.3);
            friction[i] = T(0.2);
        }
        check(chain.with_armature(armature).with_damping(damping).with_friction(friction, T(0.01)));
    }

    // The kept-factorization pair (detail/aba_factors.hpp) must give aba()'s a and aba_vjp()'s
    // cotangents, with the workspace overwritten by another ABA call between the two halves (so
    // the backward reads only what the forward kept), with and without external forces, on the
    // plain and mimic paths.
    template <class T> void test_aba_vjp_from_factors()
    {
        Random random(0x51f0c2a7ULL);
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);
        const T cot_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);

        const auto check = [&](const articulus::Model<T>& model, bool with_forces) {
            const int nv = model.nv();
            const int nq = model.nq();
            const auto n = static_cast<std::size_t>(nv);
            std::vector<T> q(static_cast<std::size_t>(nq)), q_other(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            articulus::random_configuration(model, random.generator, q_other.data());
            std::vector<T> v(n), tau(n), a_bar(n), v_other(n);
            for (auto* values : { &v, &tau, &a_bar, &v_other }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }
            std::vector<articulus::SpatialForce<T>> forces(
                static_cast<std::size_t>(model.num_bodies()));
            for (auto& force : forces) {
                force.torque = { static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)) };
                force.force = { static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)) };
            }
            const articulus::SpatialForce<T>* external = with_forces ? forces.data() : nullptr;

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> a_reference(n), tau_bar_reference(n), q_bar_reference(n),
                v_bar_reference(n);
            articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
                external, a_reference.data(), tau_bar_reference.data(), q_bar_reference.data(),
                v_bar_reference.data());

            articulus::detail::AbaFactors<T> factors(workspace);
            std::vector<T> a(n), tau_bar(n), q_bar(n), v_bar(n), a_other(n);
            articulus::detail::aba_keep_factors_unchecked(model.view(), workspace, factors,
                q.data(), v.data(), tau.data(), external, a.data());
            articulus::aba(
                model, workspace, q_other.data(), v_other.data(), tau.data(), a_other.data());
            articulus::detail::aba_vjp_from_factors_unchecked(model.view(), workspace, vjp, factors,
                q.data(), v.data(), tau.data(), a.data(), a_bar.data(), external, tau_bar.data(),
                q_bar.data(), v_bar.data());
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(a[i], a_reference[i], vjp_scaled_tol(a_reference[i], primal_tol),
                    "kept-factor aba a");
                expect_near(tau_bar[i], tau_bar_reference[i],
                    vjp_scaled_tol(tau_bar_reference[i], cot_tol), "kept-factor tau_bar");
                expect_near(q_bar[i], q_bar_reference[i],
                    vjp_scaled_tol(q_bar_reference[i], cot_tol), "kept-factor q_bar");
                expect_near(v_bar[i], v_bar_reference[i],
                    vjp_scaled_tol(v_bar_reference[i], cot_tol), "kept-factor v_bar");
            }
        };

        for (const bool with_forces : { false, true }) {
            check(make_scalar_chain().template cast<T>(), with_forces);
            check(make_jvp_test_model_no_mimic().template cast<T>(), with_forces);
            check(make_jvp_test_model().template cast<T>(), with_forces);
        }
    }

    // The kept-state pair (detail/rnea_state.hpp) must give rnea()'s tau and rnea_vjp()'s
    // cotangents, with the workspace overwritten by another RNEA call between the two halves (so
    // the backward reads only what the forward kept), with and without external forces, on the
    // plain and mimic paths.
    template <class T> void test_rnea_vjp_from_state()
    {
        Random random(0x6b1e93d5ULL);
        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);

        const auto check = [&](const articulus::Model<T>& model, bool with_forces) {
            const int nv = model.nv();
            const int nq = model.nq();
            const auto n = static_cast<std::size_t>(nv);
            std::vector<T> q(static_cast<std::size_t>(nq)), q_other(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            articulus::random_configuration(model, random.generator, q_other.data());
            std::vector<T> v(n), a(n), tau_bar(n), v_other(n);
            for (auto* values : { &v, &a, &tau_bar, &v_other }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }
            std::vector<articulus::SpatialForce<T>> forces(
                static_cast<std::size_t>(model.num_bodies()));
            for (auto& force : forces) {
                force.torque = { static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)) };
                force.force = { static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)) };
            }
            const articulus::SpatialForce<T>* external = with_forces ? forces.data() : nullptr;

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> tau_reference(n), q_bar_reference(n), v_bar_reference(n),
                a_bar_reference(n);
            articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar.data(),
                external, tau_reference.data(), q_bar_reference.data(), v_bar_reference.data(),
                a_bar_reference.data());

            articulus::detail::RneaState<T> state(workspace);
            std::vector<T> tau(n), q_bar(n), v_bar(n), a_bar(n), tau_other(n);
            articulus::detail::rnea_keep_state_unchecked(
                model.view(), workspace, state, q.data(), v.data(), a.data(), external, tau.data());
            articulus::rnea(
                model, workspace, q_other.data(), v_other.data(), a.data(), tau_other.data());
            articulus::detail::rnea_vjp_from_state_unchecked(model.view(), workspace, vjp, state,
                v.data(), a.data(), tau_bar.data(), external, q_bar.data(), v_bar.data(),
                a_bar.data());
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(tau[i], tau_reference[i], vjp_scaled_tol(tau_reference[i], tol),
                    "kept-state rnea tau");
                expect_near(q_bar[i], q_bar_reference[i], vjp_scaled_tol(q_bar_reference[i], tol),
                    "kept-state q_bar");
                expect_near(v_bar[i], v_bar_reference[i], vjp_scaled_tol(v_bar_reference[i], tol),
                    "kept-state v_bar");
                expect_near(a_bar[i], a_bar_reference[i], vjp_scaled_tol(a_bar_reference[i], tol),
                    "kept-state a_bar");
            }
        };

        for (const bool with_forces : { false, true }) {
            check(make_scalar_chain().template cast<T>(), with_forces);
            check(make_jvp_test_model_no_mimic().template cast<T>(), with_forces);
            check(make_jvp_test_model().template cast<T>(), with_forces);
        }
    }

    // The kept-factorization pair (detail/inverse_mass_matvec_factors.hpp) must give
    // inverse_mass_matvec()'s z and inverse_mass_matvec_vjp()'s cotangents, with the workspace
    // overwritten by another solve between the two halves, on the plain and mimic paths.
    template <class T> void test_inverse_mass_matvec_vjp_from_factors()
    {
        Random random(0x2f7a64c1ULL);
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);
        const T cot_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);

        const auto check = [&](const articulus::Model<T>& model) {
            const auto n = static_cast<std::size_t>(model.nv());
            const auto nq = static_cast<std::size_t>(model.nq());
            std::vector<T> q(nq), q_other(nq);
            articulus::random_configuration(model, random.generator, q.data());
            articulus::random_configuration(model, random.generator, q_other.data());
            std::vector<T> x(n), z_bar(n);
            for (auto* values : { &x, &z_bar }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }
            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> z_reference(n), q_bar_reference(n), x_bar_reference(n);
            articulus::inverse_mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(),
                z_bar.data(), z_reference.data(), q_bar_reference.data(), x_bar_reference.data());

            articulus::detail::AbaFactors<T> factors(workspace);
            std::vector<T> z(n), q_bar(n), x_bar(n), z_other(n);
            articulus::detail::inverse_mass_matvec_keep_factors_unchecked(
                model.view(), workspace, factors, vjp, q.data(), x.data(), z.data());
            articulus::JvpWorkspace<T> jvp(model);
            articulus::inverse_mass_matvec(
                model.view(), workspace, jvp, q_other.data(), x.data(), z_other.data());
            articulus::detail::inverse_mass_matvec_vjp_from_factors_unchecked(model, workspace, vjp,
                factors, q.data(), z.data(), z_bar.data(), q_bar.data(), x_bar.data());
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(z[i], z_reference[i], vjp_scaled_tol(z_reference[i], primal_tol),
                    "kept-factor Minv x z");
                expect_near(q_bar[i], q_bar_reference[i],
                    vjp_scaled_tol(q_bar_reference[i], cot_tol), "kept-factor Minv x q_bar");
                expect_near(x_bar[i], x_bar_reference[i],
                    vjp_scaled_tol(x_bar_reference[i], cot_tol), "kept-factor Minv x x_bar");
            }
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model_no_mimic().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
    }

    // The kept-center pair (detail/centroidal_center.hpp) must give centroidal_momentum_vjp()'s h
    // and cotangents, with the workspace overwritten by another momentum between the two halves.
    template <class T> void test_centroidal_momentum_vjp_from_center()
    {
        Random random(0x6c3e18d5ULL);
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);
        const T cot_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);

        const auto check = [&](const articulus::Model<T>& model) {
            const auto n = static_cast<std::size_t>(model.nv());
            const auto nq = static_cast<std::size_t>(model.nq());
            std::vector<T> q(nq), q_other(nq);
            articulus::random_configuration(model, random.generator, q.data());
            articulus::random_configuration(model, random.generator, q_other.data());
            std::vector<T> v(n), h_bar(6);
            for (auto* values : { &v, &h_bar }) {
                for (auto& value : *values) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }
            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> h_reference(6), q_bar_reference(n), v_bar_reference(n);
            articulus::centroidal_momentum_vjp(model, workspace, vjp, q.data(), v.data(),
                h_bar.data(), q_bar_reference.data(), v_bar_reference.data(), h_reference.data());

            std::vector<T> h(6), center(6), h_other(6), q_bar(n), v_bar(n);
            articulus::detail::centroidal_momentum_keep_center(
                model.view(), workspace, q.data(), v.data(), h.data(), center.data());
            articulus::centroidal_momentum(
                model, workspace, q_other.data(), v.data(), h_other.data());
            articulus::detail::centroidal_momentum_vjp_from_center(model.view(), workspace,
                q.data(), v.data(), center.data(), h_bar.data(), q_bar.data(), v_bar.data());
            for (std::size_t i = 0; i < 6; ++i) {
                expect_near(h[i], h_reference[i], vjp_scaled_tol(h_reference[i], primal_tol),
                    "kept-center CMM h");
            }
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(q_bar[i], q_bar_reference[i],
                    vjp_scaled_tol(q_bar_reference[i], cot_tol), "kept-center CMM q_bar");
                expect_near(v_bar[i], v_bar_reference[i],
                    vjp_scaled_tol(v_bar_reference[i], cot_tol), "kept-center CMM v_bar");
            }

            std::vector<T> y_ref(n), q_bar_t_ref(n), f_bar_ref(6);
            articulus::centroidal_map_transpose_matvec_vjp(model, workspace, vjp, q.data(),
                v.data(), h_bar.data(), y_ref.data(), q_bar_t_ref.data(), f_bar_ref.data());
            std::vector<T> y(n), y_other(n), q_bar_t(n), f_bar(6);
            articulus::detail::centroidal_map_transpose_matvec_keep_center(
                model.view(), workspace, q.data(), h_bar.data(), y.data(), center.data());
            articulus::centroidal_map_transpose_matvec(
                model, workspace, q_other.data(), h_bar.data(), y_other.data());
            articulus::detail::centroidal_map_transpose_matvec_vjp_from_center(model.view(),
                workspace, q.data(), center.data(), h_bar.data(), v.data(), q_bar_t.data(),
                f_bar.data());
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(
                    y[i], y_ref[i], vjp_scaled_tol(y_ref[i], primal_tol), "kept-center A_G^T f y");
                expect_near(q_bar_t[i], q_bar_t_ref[i], vjp_scaled_tol(q_bar_t_ref[i], cot_tol),
                    "kept-center A_G^T f q_bar");
            }
            for (std::size_t i = 0; i < 6; ++i) {
                expect_near(f_bar[i], f_bar_ref[i], vjp_scaled_tol(f_bar_ref[i], cot_tol),
                    "kept-center A_G^T f f_bar");
            }

            std::vector<T> dh_ref(6), q_bar_dh_ref(n), v_bar_dh_ref(n), a_bar_dh_ref(n);
            articulus::centroidal_momentum_time_variation_vjp(model, workspace, vjp, q.data(),
                v.data(), v.data(), h_bar.data(), q_bar_dh_ref.data(), v_bar_dh_ref.data(),
                a_bar_dh_ref.data(), dh_ref.data());
            std::vector<T> dh(6), dh_other(6), q_bar_dh(n), v_bar_dh(n), a_bar_dh(n);
            articulus::detail::centroidal_momentum_time_variation_keep_center(
                model.view(), workspace, q.data(), v.data(), v.data(), dh.data(), center.data());
            articulus::centroidal_momentum_time_variation(model, workspace, q_other.data(),
                v.data(), v.data(), h_other.data(), dh_other.data());
            articulus::detail::centroidal_momentum_time_variation_vjp_from_center(model.view(),
                workspace, vjp, q.data(), v.data(), v.data(), center.data(), h_bar.data(),
                q_bar_dh.data(), v_bar_dh.data(), a_bar_dh.data());
            for (std::size_t i = 0; i < 6; ++i) {
                expect_near(
                    dh[i], dh_ref[i], vjp_scaled_tol(dh_ref[i], primal_tol), "kept-center dh/dt");
            }
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(q_bar_dh[i], q_bar_dh_ref[i], vjp_scaled_tol(q_bar_dh_ref[i], cot_tol),
                    "kept-center dh/dt q_bar");
                expect_near(v_bar_dh[i], v_bar_dh_ref[i], vjp_scaled_tol(v_bar_dh_ref[i], cot_tol),
                    "kept-center dh/dt v_bar");
                expect_near(a_bar_dh[i], a_bar_dh_ref[i], vjp_scaled_tol(a_bar_dh_ref[i], cot_tol),
                    "kept-center dh/dt a_bar");
            }
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model_no_mimic().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
    }

    // T01: Single revolute root-child under gravity. At q = pi/2 (arm pointing along +y, gravity
    // along -y, m = l = g = 1), torque is tau = m*g*l*cos(q) = 0, and its derivative is
    // dtau/dq = -m*g*l*sin(pi/2) = -1 (not zero). Checks root-edge gravity pullback in both
    // RNEA-VJP and ABA-VJP against the closed-form scalar oracle.
    template <class T> void test_root_gravity_pullback()
    {
        const T tol = std::is_same_v<T, float> ? T(1e-5) : T(1e-12);
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(T(1.0),
            articulus::Vec3<T> { T(1.0), T(0.0), T(0.0) },
            articulus::Mat3<T>::identity() * T(0.01));
        model.add_body("link", 0, articulus::JointModel<T>::revolute({ T(0.0), T(0.0), T(1.0) }),
            articulus::SE3<T>::identity(), inertia);
        model = model.with_gravity({ T(0.0), T(-1.0), T(0.0) });

        articulus::Workspace<T> ws(model);
        articulus::VjpWorkspace<T> vjp(model);
        const T q[1] = { static_cast<T>(1.5707963267948966) }; // pi/2
        const T v[1] = { T(0.0) };
        const T a[1] = { T(0.0) };
        const T tau_bar[1] = { T(1.0) };
        T tau[1] = { }, q_bar[1] = { }, v_bar[1] = { }, a_bar[1] = { };
        articulus::rnea_vjp(model, ws, vjp, q, v, a, tau_bar, tau, q_bar, v_bar, a_bar);
        expect_near(tau[0], T(0.0), tol, "T01 RNEA tau at q=pi/2");
        expect_near(q_bar[0], T(-1.0), tol, "T01 RNEA-VJP root gravity pullback q_bar=-1");
        expect_near(v_bar[0], T(0.0), tol, "T01 RNEA-VJP v_bar=0");
        expect_near(a_bar[0], T(1.01), tol, "T01 RNEA-VJP a_bar=M=1.01");

        const T tau_in[1] = { T(0.0) };
        const T a_seed[1] = { T(1.0) };
        T a_out[1] = { }, aq_bar[1] = { }, av_bar[1] = { }, atau_bar[1] = { };
        articulus::aba_vjp(model, ws, vjp, q, v, tau_in, a_seed, a_out, atau_bar, aq_bar, av_bar);
        expect_near(a_out[0], T(0.0), tol, "T01 ABA a=0 at q=pi/2");
        expect_near(aq_bar[0], T(1.0) / T(1.01), tol, "T01 ABA-VJP root gravity pullback");
        expect_near(av_bar[0], T(0.0), tol, "T01 ABA-VJP v_bar=0");
        expect_near(atau_bar[0], T(1.0) / T(1.01), tol, "T01 ABA-VJP tau_bar=1/M");
    }

    template <class T> articulus::Model<T> with_test_joint_dynamics(const articulus::Model<T>& m)
    {
        const std::size_t n = static_cast<std::size_t>(m.nv());
        std::vector<T> armature(n), damping(n), friction(n);
        for (std::size_t i = 0; i < n; ++i) {
            armature[i] = T(0.08) + T(0.02) * static_cast<T>(i % 5);
            damping[i] = T(0.15) + T(0.05) * static_cast<T>(i % 4);
            friction[i] = T(0.12) + T(0.03) * static_cast<T>(i % 3);
        }
        return m.with_armature(armature).with_damping(damping).with_friction(friction, T(0.05));
    }

    template <class T>
    std::vector<articulus::SpatialForce<T>> random_external_forces(
        const articulus::Model<T>& model, Random& random)
    {
        std::vector<articulus::SpatialForce<T>> forces(
            static_cast<std::size_t>(model.num_bodies()));
        for (auto& force : forces) {
            force.torque = { static_cast<T>(random.uniform(-0.8, 0.8)),
                static_cast<T>(random.uniform(-0.8, 0.8)),
                static_cast<T>(random.uniform(-0.8, 0.8)) };
            force.force = { static_cast<T>(random.uniform(-0.8, 0.8)),
                static_cast<T>(random.uniform(-0.8, 0.8)),
                static_cast<T>(random.uniform(-0.8, 0.8)) };
        }
        return forces;
    }

    // Dedicated state-VJP checks for articulus::step_vjp: verifies both the adjoint dot-product
    // identity against step_jvp and exact transpose parity against dense step_derivatives across
    // null-cotangent subsets, external forces, contact forces, joint dynamics, mimic, and all
    // built-in joint types.
    template <class T> void test_step_vjp()
    {
        Random random(0x4f91d2b3ULL);
        const double tol = std::is_same_v<T, float> ? 3e-3 : 1e-9;
        const T dt = T(0.015);

        const auto check = [&](const articulus::Model<T>& model, bool with_external,
                               bool with_contacts, const std::string& label) {
            const int nq = model.nq();
            const int nv = model.nv();
            const std::size_t N = static_cast<std::size_t>(nv);
            const std::size_t Q = static_cast<std::size_t>(nq);

            std::vector<T> q(Q), v(N), tau(N), dq(N), dv(N), dtau(N), q_next_bar(N), v_next_bar(N);
            articulus::random_configuration(model, random.generator, q.data());
            for (auto* vec : { &v, &tau, &dq, &dv, &dtau, &q_next_bar, &v_next_bar }) {
                for (T& x : *vec) {
                    x = static_cast<T>(random.uniform(-0.8, 0.8));
                }
            }

            const auto ext_vec = random_external_forces(model, random);
            const articulus::SpatialForce<T>* ext = with_external ? ext_vec.data() : nullptr;

            std::vector<articulus::Contact> contacts;
            if (with_contacts && model.num_frames() > 0) {
                contacts.push_back(
                    { 0, articulus::ContactKind::Point, articulus::ReferenceFrame::Local });
                if (model.num_frames() > 1) {
                    contacts.push_back({ 1, articulus::ContactKind::Wrench,
                        articulus::ReferenceFrame::LocalWorldAligned });
                }
            }
            const articulus::ContactSet<T> contact_set(model, contacts);
            const std::size_t mc = static_cast<std::size_t>(contact_set.force_dimension());
            std::vector<T> f_c(mc), df_c(mc), f_c_bar(mc);
            for (std::size_t i = 0; i < mc; ++i) {
                f_c[i] = static_cast<T>(random.uniform(-0.6, 0.6));
                df_c[i] = static_cast<T>(random.uniform(-0.6, 0.6));
            }
            articulus::ContactForces<T> cf_jvp { &contact_set, f_c.data(), df_c.data(), nullptr };
            articulus::ContactForces<T> cf_vjp { &contact_set, f_c.data(), nullptr,
                f_c_bar.data() };
            const articulus::ContactForces<T>* cf_jvp_ptr = mc > 0 ? &cf_jvp : nullptr;
            const articulus::ContactForces<T>* cf_vjp_ptr = mc > 0 ? &cf_vjp : nullptr;
            const articulus::SpatialForce<T>* no_ext_tangent = nullptr;

            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jws(model);
            articulus::VjpWorkspace<T> vws(model);
            articulus::DerivativeWorkspace<T> dws(model);

            std::vector<T> q_next(Q), v_next(N), dq_next(N), dv_next(N);
            articulus::step_jvp(model, ws, jws, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), dt, ext, no_ext_tangent, cf_jvp_ptr, q_next.data(),
                v_next.data(), dq_next.data(), dv_next.data());

            std::vector<T> q_next_d(Q), v_next_d(N);
            std::vector<T> dqq(N * N), dqv(N * N), dqt(N * N), dvq(N * N), dvv(N * N), dvt(N * N);
            articulus::step_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), dt, ext,
                cf_vjp_ptr, q_next_d.data(), v_next_d.data(), dqq.data(), dqv.data(), dqt.data(),
                dvq.data(), dvv.data(), dvt.data());

            // Check full (q_next_bar, v_next_bar) and each single-seed (null-partner) case.
            for (const int mode : { 0, 1, 2 }) {
                const T* qb_in = (mode == 2) ? nullptr : q_next_bar.data();
                const T* vb_in = (mode == 1) ? nullptr : v_next_bar.data();
                std::fill(f_c_bar.begin(), f_c_bar.end(), T(0));
                std::vector<T> q_bar(N), v_bar(N), tau_bar(N);
                articulus::step_vjp(model, ws, vws, q.data(), v.data(), tau.data(), dt,
                    v_next.data(), qb_in, vb_in, ext, cf_vjp_ptr, q_bar.data(), v_bar.data(),
                    tau_bar.data());

                // 1. Dense Jacobian transpose parity
                std::vector<T> exp_q(N, T(0)), exp_v(N, T(0)), exp_tau(N, T(0));
                for (std::size_t col = 0; col < N; ++col) {
                    for (std::size_t row = 0; row < N; ++row) {
                        const std::size_t idx = row * N + col;
                        if (qb_in != nullptr) {
                            exp_q[col] += dqq[idx] * qb_in[row];
                            exp_v[col] += dqv[idx] * qb_in[row];
                            exp_tau[col] += dqt[idx] * qb_in[row];
                        }
                        if (vb_in != nullptr) {
                            exp_q[col] += dvq[idx] * vb_in[row];
                            exp_v[col] += dvv[idx] * vb_in[row];
                            exp_tau[col] += dvt[idx] * vb_in[row];
                        }
                    }
                }
                const std::string tag = label + " mode=" + std::to_string(mode);
                expect_all_near_relative(q_bar, exp_q, tol, tag + " q_bar vs dense^T");
                expect_all_near_relative(v_bar, exp_v, tol, tag + " v_bar vs dense^T");
                expect_all_near_relative(tau_bar, exp_tau, tol, tag + " tau_bar vs dense^T");

                // 2. Adjoint dot-product identity against step_jvp
                double lhs = 0.0, rhs = 0.0;
                for (std::size_t i = 0; i < N; ++i) {
                    if (qb_in != nullptr) {
                        lhs += static_cast<double>(qb_in[i]) * static_cast<double>(dq_next[i]);
                    }
                    if (vb_in != nullptr) {
                        lhs += static_cast<double>(vb_in[i]) * static_cast<double>(dv_next[i]);
                    }
                    rhs += static_cast<double>(q_bar[i]) * static_cast<double>(dq[i])
                        + static_cast<double>(v_bar[i]) * static_cast<double>(dv[i])
                        + static_cast<double>(tau_bar[i]) * static_cast<double>(dtau[i]);
                }
                for (std::size_t i = 0; i < mc; ++i) {
                    rhs += static_cast<double>(f_c_bar[i]) * static_cast<double>(df_c[i]);
                }
                expect_near(lhs, rhs, tol * std::max(1.0, std::abs(lhs)),
                    tag + " step_vjp/step_jvp adjoint identity");
            }
        };

        const auto chain = make_scalar_chain().cast<T>();
        check(chain, false, false, "step_vjp chain");
        check(with_test_joint_dynamics(chain), true, true, "step_vjp chain+dyn+ext+contacts");
        check(make_jvp_test_model().cast<T>(), true, false, "step_vjp mimic+ext");
        check(with_test_joint_dynamics(make_all_joints_model<T>()), true, true,
            "step_vjp all_joints+dyn+ext+contacts");
    }

    // Dedicated state-VJP checks for articulus::constrained_step_vjp: verifies primal lambda,
    // dense constrained_step_derivatives Jacobian transpose parity, and adjoint dot-product
    // identity against constrained_step_jvp across Recursive & Direct solvers, Baumgarte
    // stabilization, external forces, joint dynamics, mimic, and all built-in joint types.
    template <class T> void test_constrained_step_vjp()
    {
        Random random(0x7c3e5a11ULL);
        const double tol = std::is_same_v<T, float> ? 8e-3 : 1e-8;
        const T dt = T(0.01);

        const auto check = [&](const articulus::Model<T>& model,
                               const std::vector<articulus::Contact>& contacts,
                               articulus::ConstraintSolver solver, bool baumgarte,
                               bool with_external, const std::string& label) {
            const int nq = model.nq();
            const int nv = model.nv();
            const std::size_t N = static_cast<std::size_t>(nv);
            const std::size_t Q = static_cast<std::size_t>(nq);
            const articulus::ContactSet<T> set(model, contacts);
            const std::size_t M = static_cast<std::size_t>(set.force_dimension());

            std::vector<T> q(Q), v(N), tau(N), dq(N), dv(N), dtau(N);
            std::vector<T> q_next_bar(N), v_next_bar(N), lambda_bar(M);
            articulus::random_configuration(model, random.generator, q.data());
            for (auto* vec : { &v, &tau, &dq, &dv, &dtau, &q_next_bar, &v_next_bar, &lambda_bar }) {
                for (T& x : *vec) {
                    x = static_cast<T>(random.uniform(-0.6, 0.6));
                }
            }

            std::vector<T> refs;
            const T* refs_ptr = nullptr;
            if (baumgarte) {
                refs.resize(contacts.size() * 7);
                for (std::size_t c = 0; c < contacts.size(); ++c) {
                    const auto qrot
                        = articulus::Quaternion<T>::exp({ static_cast<T>(random.uniform(-0.5, 0.5)),
                            static_cast<T>(random.uniform(-0.5, 0.5)),
                            static_cast<T>(random.uniform(-0.5, 0.5)) });
                    refs[c * 7 + 0] = qrot.w;
                    refs[c * 7 + 1] = qrot.x;
                    refs[c * 7 + 2] = qrot.y;
                    refs[c * 7 + 3] = qrot.z;
                    refs[c * 7 + 4] = static_cast<T>(random.uniform(-0.3, 0.3));
                    refs[c * 7 + 5] = static_cast<T>(random.uniform(-0.3, 0.3));
                    refs[c * 7 + 6] = static_cast<T>(random.uniform(-0.3, 0.3));
                }
                refs_ptr = refs.data();
            }

            const auto ext_vec = random_external_forces(model, random);
            const articulus::SpatialForce<T>* ext = with_external ? ext_vec.data() : nullptr;

            articulus::ConstraintSettings<T> settings { };
            settings.solver = solver;
            if (solver == articulus::ConstraintSolver::Recursive) {
                settings.mu = T(1e-3);
                settings.mu_min = settings.mu;
                settings.tolerance = T(0);
                settings.max_iterations = std::is_same_v<T, float> ? 120 : 30;
            }
            if (baumgarte) {
                settings.Kp = T(3);
                settings.Kd = T(1.5);
            }

            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jws(model);
            articulus::VjpWorkspace<T> vws(model);
            articulus::DerivativeWorkspace<T> dws(model);

            const articulus::ContactForces<T>* no_applied = nullptr;
            const articulus::SpatialForce<T>* no_ext_tangent = nullptr;
            std::vector<T> q_next(Q), v_next(N), lam_jvp(M), dq_next(N), dv_next(N), dlam(M);
            articulus::constrained_step_jvp(model, ws, jws, set, q.data(), v.data(), tau.data(),
                dq.data(), dv.data(), dtau.data(), dt, settings, q_next.data(), v_next.data(),
                lam_jvp.data(), dq_next.data(), dv_next.data(), dlam.data(), refs_ptr, no_applied,
                ext, no_ext_tangent);

            std::vector<T> q_next_d(Q), v_next_d(N), lam_d(M);
            std::vector<T> dqq(N * N), dqv(N * N), dqt(N * N);
            std::vector<T> dvq(N * N), dvv(N * N), dvt(N * N);
            std::vector<T> dlq(M * N), dlv(M * N), dlt(M * N);
            articulus::constrained_step_derivatives(model, ws, dws, jws, set, q.data(), v.data(),
                tau.data(), dt, settings, q_next_d.data(), v_next_d.data(), lam_d.data(),
                dqq.data(), dqv.data(), dqt.data(), dvq.data(), dvv.data(), dvt.data(), dlq.data(),
                dlv.data(), dlt.data(), refs_ptr, ext);

            // Check full cotangents plus single-output cotangent subsets.
            for (const int mode : { 0, 1, 2, 3 }) {
                const T* qb_in = (mode == 0 || mode == 1) ? q_next_bar.data() : nullptr;
                const T* vb_in = (mode == 0 || mode == 2) ? v_next_bar.data() : nullptr;
                const T* lb_in = (mode == 0 || mode == 3) ? lambda_bar.data() : nullptr;

                std::vector<T> lam_vjp(M), q_bar(N), v_bar(N), tau_bar(N);
                articulus::constrained_step_vjp(model, ws, vws, set, q.data(), v.data(), tau.data(),
                    dt, v_next.data(), qb_in, vb_in, lb_in, settings, lam_vjp.data(), q_bar.data(),
                    v_bar.data(), tau_bar.data(), refs_ptr, no_applied, ext);

                const std::string tag = label + " mode=" + std::to_string(mode);
                expect_all_near_relative(lam_vjp, lam_jvp, tol, tag + " primal lambda");

                // 1. Dense Jacobian transpose parity
                std::vector<T> exp_q(N, T(0)), exp_v(N, T(0)), exp_tau(N, T(0));
                for (std::size_t col = 0; col < N; ++col) {
                    for (std::size_t row = 0; row < N; ++row) {
                        const std::size_t idx = row * N + col;
                        if (qb_in != nullptr) {
                            exp_q[col] += dqq[idx] * qb_in[row];
                            exp_v[col] += dqv[idx] * qb_in[row];
                            exp_tau[col] += dqt[idx] * qb_in[row];
                        }
                        if (vb_in != nullptr) {
                            exp_q[col] += dvq[idx] * vb_in[row];
                            exp_v[col] += dvv[idx] * vb_in[row];
                            exp_tau[col] += dvt[idx] * vb_in[row];
                        }
                    }
                    if (lb_in != nullptr) {
                        for (std::size_t row = 0; row < M; ++row) {
                            const std::size_t idx = row * N + col;
                            exp_q[col] += dlq[idx] * lb_in[row];
                            exp_v[col] += dlv[idx] * lb_in[row];
                            exp_tau[col] += dlt[idx] * lb_in[row];
                        }
                    }
                }
                expect_all_near_relative(q_bar, exp_q, tol, tag + " q_bar vs dense^T");
                expect_all_near_relative(v_bar, exp_v, tol, tag + " v_bar vs dense^T");
                expect_all_near_relative(tau_bar, exp_tau, tol, tag + " tau_bar vs dense^T");

                // 2. Adjoint dot-product identity against constrained_step_jvp
                double lhs = 0.0, rhs = 0.0;
                for (std::size_t i = 0; i < N; ++i) {
                    if (qb_in != nullptr) {
                        lhs += static_cast<double>(qb_in[i]) * static_cast<double>(dq_next[i]);
                    }
                    if (vb_in != nullptr) {
                        lhs += static_cast<double>(vb_in[i]) * static_cast<double>(dv_next[i]);
                    }
                    rhs += static_cast<double>(q_bar[i]) * static_cast<double>(dq[i])
                        + static_cast<double>(v_bar[i]) * static_cast<double>(dv[i])
                        + static_cast<double>(tau_bar[i]) * static_cast<double>(dtau[i]);
                }
                if (lb_in != nullptr) {
                    for (std::size_t i = 0; i < M; ++i) {
                        lhs += static_cast<double>(lb_in[i]) * static_cast<double>(dlam[i]);
                    }
                }
                expect_near(lhs, rhs, tol * std::max(1.0, std::abs(lhs)),
                    tag + " constrained_step_vjp/jvp adjoint identity");
            }
        };

        const auto all_joints = with_test_joint_dynamics(make_all_joints_model<T>());
        const std::vector<articulus::Contact> all_contacts = {
            { all_joints.frame_index("tip_a"), articulus::ContactKind::Point,
                articulus::ReferenceFrame::LocalWorldAligned },
            { all_joints.frame_index("tip_b"), articulus::ContactKind::Point,
                articulus::ReferenceFrame::Local },
        };
        check(all_joints, all_contacts, articulus::ConstraintSolver::Recursive, false, false,
            "constrained_step_vjp all_joints recursive");
        check(all_joints, all_contacts, articulus::ConstraintSolver::Direct, true, true,
            "constrained_step_vjp all_joints direct+baumgarte+ext");

        auto mimic = make_jvp_test_model().cast<T>();
        const int tip_frame = mimic.add_frame("mimic_tip", mimic.num_bodies() - 1,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.05), T(-0.04), T(0.03) } });
        const std::vector<articulus::Contact> mimic_contacts
            = { { tip_frame, articulus::ContactKind::Wrench, articulus::ReferenceFrame::World } };
        check(with_test_joint_dynamics(mimic), mimic_contacts, articulus::ConstraintSolver::Direct,
            true, true, "constrained_step_vjp mimic direct+baumgarte+ext");
    }

    template <class T> void test_kept_factors_public_api()
    {
        Random random(0x9a4b71e3ULL);
        const double tol = std::is_same_v<T, float> ? 3e-3 : 1e-11;

        const auto check = [&](const articulus::Model<T>& model, bool with_forces,
                               const std::string& label) {
            const int nq = model.nq();
            const int nv = model.nv();
            const std::size_t Q = static_cast<std::size_t>(nq);
            const std::size_t N = static_cast<std::size_t>(nv);
            articulus::Workspace<T> ws(model);
            articulus::VjpWorkspace<T> vjp(model);

            // Non-neutral configurations well away from identity, plus a distinct state to
            // overwrite workspace buffers between aba_keep_factors and aba_vjp_from_factors.
            std::vector<T> q(Q), q_other(Q), q_neutral(Q);
            articulus::neutral(model, q_neutral.data());
            articulus::random_configuration(model, random.generator, q.data());
            articulus::random_configuration(model, random.generator, q_other.data());
            expect(max_abs_error(q, q_neutral) > 1e-2, label + ": expected non-neutral q");

            std::vector<T> v(N), tau(N), a_bar(N), v_other(N), tau_other(N);
            for (auto* vec : { &v, &tau, &a_bar, &v_other, &tau_other }) {
                for (T& val : *vec) {
                    val = static_cast<T>(random.uniform(-0.9, 0.9));
                }
            }
            const auto forces = random_external_forces(model, random);
            const articulus::SpatialForce<T>* external = with_forces ? forces.data() : nullptr;

            std::vector<T> a_ref(N), tau_bar_ref(N), q_bar_ref(N), v_bar_ref(N);
            articulus::aba_vjp(model, ws, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
                external, a_ref.data(), tau_bar_ref.data(), q_bar_ref.data(), v_bar_ref.data());

            articulus::AbaFactors<T> factors(ws);
            expect(factors.nv() == N, label + ": AbaFactors::nv() mismatch");
            std::vector<T> a_kept(N), a_other(N), tau_bar_kept(N), q_bar_kept(N), v_bar_kept(N);
            articulus::aba_keep_factors(
                model, ws, factors, q.data(), v.data(), tau.data(), a_kept.data(), external);

            // Overwrite workspace with an unrelated ABA evaluation to verify backward uses only
            // saved factors.
            articulus::aba(
                model, ws, q_other.data(), v_other.data(), tau_other.data(), a_other.data());

            const std::vector<T> saved_a(factors.acceleration(), factors.acceleration() + N);
            expect_all_near_relative(saved_a, a_ref, tol, label + " saved acceleration");
            expect_all_near_relative(a_kept, a_ref, tol, label + " aba_keep_factors a");

            articulus::aba_vjp_from_factors(model, ws, vjp, factors, q.data(), v.data(), tau.data(),
                a_bar.data(), tau_bar_kept.data(), q_bar_kept.data(), v_bar_kept.data(), external);
            expect_all_near_relative(
                tau_bar_kept, tau_bar_ref, tol, label + " aba_vjp_from_factors tau_bar");
            expect_all_near_relative(
                q_bar_kept, q_bar_ref, tol, label + " aba_vjp_from_factors q_bar");
            expect_all_near_relative(
                v_bar_kept, v_bar_ref, tol, label + " aba_vjp_from_factors v_bar");
        };

        const auto plain = make_jvp_test_model_no_mimic().cast<T>();
        const auto mimic = make_jvp_test_model().cast<T>();
        for (const bool with_forces : { false, true }) {
            const std::string ext_tag = with_forces ? "+ext" : "";
            check(plain, with_forces, "kept_factors plain" + ext_tag);
            check(with_test_joint_dynamics(plain), with_forces, "kept_factors plain+dyn" + ext_tag);
            check(mimic, with_forces, "kept_factors mimic" + ext_tag);
            check(with_test_joint_dynamics(mimic), with_forces, "kept_factors mimic+dyn" + ext_tag);
        }
    }

    TestCases cases()
    {
        return {
            { "rnea_vjp<double>", [] { test_rnea_vjp<double>(); } },
            { "rnea_vjp<float>", [] { test_rnea_vjp<float>(); } },
            { "aba_vjp<double>", [] { test_aba_vjp<double>(); } },
            { "aba_vjp<float>", [] { test_aba_vjp<float>(); } },
            { "aba_vjp_from_factors<double>", [] { test_aba_vjp_from_factors<double>(); } },
            { "aba_vjp_from_factors<float>", [] { test_aba_vjp_from_factors<float>(); } },
            { "rnea_vjp_from_state<double>", [] { test_rnea_vjp_from_state<double>(); } },
            { "rnea_vjp_from_state<float>", [] { test_rnea_vjp_from_state<float>(); } },
            { "inverse_mass_matvec_vjp<double>", [] { test_inverse_mass_matvec_vjp<double>(); } },
            { "inverse_mass_matvec_vjp<float>", [] { test_inverse_mass_matvec_vjp<float>(); } },
            { "inverse_mass_matvec_vjp_from_factors<double>",
                [] { test_inverse_mass_matvec_vjp_from_factors<double>(); } },
            { "inverse_mass_matvec_vjp_from_factors<float>",
                [] { test_inverse_mass_matvec_vjp_from_factors<float>(); } },
            { "centroidal_momentum_vjp_from_center<double>",
                [] { test_centroidal_momentum_vjp_from_center<double>(); } },
            { "centroidal_momentum_vjp_from_center<float>",
                [] { test_centroidal_momentum_vjp_from_center<float>(); } },
            { "root_gravity_pullback<double>", [] { test_root_gravity_pullback<double>(); } },
            { "root_gravity_pullback<float>", [] { test_root_gravity_pullback<float>(); } },
            { "step_vjp<float>", [] { test_step_vjp<float>(); } },
            { "step_vjp<double>", [] { test_step_vjp<double>(); } },
            { "constrained_step_vjp<float>", [] { test_constrained_step_vjp<float>(); } },
            { "constrained_step_vjp<double>", [] { test_constrained_step_vjp<double>(); } },
            { "kept_factors_public_api<float>", [] { test_kept_factors_public_api<float>(); } },
            { "kept_factors_public_api<double>", [] { test_kept_factors_public_api<double>(); } },
        };
    }

} // namespace articulus_test::scalar_vjp
