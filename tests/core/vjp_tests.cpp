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

#include <cstddef>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_vjp
{

    // rnea_vjp() must agree with two independent oracles: the dense
    // rnea_derivatives()+crba() Jacobians contracted with tau_bar (an exact,
    // not approximate, equality -- q_bar = dtau_dq^T . tau_bar, v_bar =
    // dtau_dv^T . tau_bar, a_bar = M . tau_bar), and the adjoint
    // dot-product identity against the independent forward-mode rnea_jvp():
    // tau_bar . dtau = q_bar . dq + v_bar . dv + a_bar . da for every
    // tangent direction, which holds to floating-point precision (stronger
    // than a finite-difference check).
    void test_rnea_vjp()
    {
        using T = double;
        Random random(0x2d6f91c8ULL);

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
                    value = random.uniform(-1.0, 1.0);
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
                expect_near(tau[static_cast<std::size_t>(row)],
                    tau_reference[static_cast<std::size_t>(row)], T(1e-12), "rnea_vjp primal tau");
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
                expect_near(q_bar[c], expected_q, T(1e-8), "rnea_vjp q_bar vs dense Jacobian^T");
                expect_near(v_bar[c], expected_v, T(1e-8), "rnea_vjp v_bar vs dense Jacobian^T");
                expect_near(a_bar[c], expected_a, T(1e-8), "rnea_vjp a_bar vs mass matrix");
            }

            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            for (auto* values : { &dq, &dv, &da }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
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
            expect_near(lhs, rhs, T(1e-8), "rnea_vjp/rnea_jvp adjoint dot-product identity");
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
    }

    // aba_vjp() must agree with two independent oracles, mirroring
    // test_aba_jvp(): the dense aba_derivatives() Jacobians contracted with
    // a_bar, and the adjoint dot-product identity against the independent
    // forward-mode aba_jvp(): a_bar . da = tau_bar . dtau + q_bar . dq +
    // v_bar . dv for every tangent direction. Both the mimic and non-mimic
    // cluster paths are checked (unlike aba_jvp's own test, aba_vjp needs no
    // separate "no_mimic" case solely for a model aba_jvp would reject --
    // mimic support here reuses aba_jvp's existing cluster recursion).
    void test_aba_vjp()
    {
        using T = double;
        Random random(0x3a7c4e19ULL);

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
                    value = random.uniform(-1.0, 1.0);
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
                expect_near(a[static_cast<std::size_t>(row)],
                    a_reference[static_cast<std::size_t>(row)], T(1e-12), "aba_vjp primal a");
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
                expect_near(q_bar[c], expected_q, T(1e-7), "aba_vjp q_bar vs dense Jacobian^T");
                expect_near(v_bar[c], expected_v, T(1e-7), "aba_vjp v_bar vs dense Jacobian^T");
                expect_near(tau_bar[c], expected_tau, T(1e-7), "aba_vjp tau_bar vs dense Minv^T");
            }

            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            for (auto* values : { &dq, &dv, &dtau }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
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
            expect_near(lhs, rhs, T(1e-7), "aba_vjp/aba_jvp adjoint dot-product identity");
        };

        check(make_scalar_chain());
        check(make_jvp_test_model_no_mimic());
        check(make_jvp_test_model());
    }

    // mass_matvec_vjp/inverse_mass_matvec_vjp must agree with the adjoint dot-product identity
    // against a central finite difference of mass_matvec()/inverse_mass_matvec() themselves (the
    // only oracle available: no other function in this library differentiates M(q) with respect to
    // q, so there is no independent dense reference to contract against), plus their
    // own primal output matching mass_matvec()/inverse_mass_matvec() exactly.
    void test_inverse_mass_matvec_vjp()
    {
        using T = double;
        Random random(0x6c1f0a9dULL);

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
                    value = random.uniform(-1.0, 1.0);
                }
            }

            articulus::Workspace<T> workspace(model);
            articulus::VjpWorkspace<T> vjp(model);
            articulus::JvpWorkspace<T> jvpws(model);
            const T epsilon = articulus::math::constants<T>::finite_difference_step;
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
                expect_near(y[static_cast<std::size_t>(i)], y_direct[static_cast<std::size_t>(i)],
                    T(1e-9), "mass_matvec_vjp primal y vs mass_matvec");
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
            expect_near(lhs, rhs, T(1e-7) * std::max(T(1), std::abs(lhs)),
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
                expect_near(z[static_cast<std::size_t>(i)], z_direct[static_cast<std::size_t>(i)],
                    T(1e-9), "inverse_mass_matvec_vjp primal z vs inverse_mass_matvec");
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
            expect_near(lhs2, rhs2, T(5e-6) * std::max(T(1), std::abs(lhs2)),
                "inverse_mass_matvec_vjp adjoint dot-product identity");
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
        // M x is one RNEA without gravity at v = 0: the armature enters M, and the damping and
        // friction must not.
        const articulus::Model<T> chain = make_scalar_chain();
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
    void test_aba_vjp_from_factors()
    {
        using T = double;
        Random random(0x51f0c2a7ULL);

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
                    value = random.uniform(-1.0, 1.0);
                }
            }
            std::vector<articulus::SpatialForce<T>> forces(
                static_cast<std::size_t>(model.num_bodies()));
            for (auto& force : forces) {
                force.torque = { random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0),
                    random.uniform(-1.0, 1.0) };
                force.force = { random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0),
                    random.uniform(-1.0, 1.0) };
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
                expect_near(a[i], a_reference[i], T(1e-12), "kept-factor aba a");
                expect_near(tau_bar[i], tau_bar_reference[i], T(1e-10), "kept-factor tau_bar");
                expect_near(q_bar[i], q_bar_reference[i], T(1e-10), "kept-factor q_bar");
                expect_near(v_bar[i], v_bar_reference[i], T(1e-10), "kept-factor v_bar");
            }
        };

        for (const bool with_forces : { false, true }) {
            check(make_scalar_chain(), with_forces);
            check(make_jvp_test_model_no_mimic(), with_forces);
            check(make_jvp_test_model(), with_forces);
        }
    }

    // The kept-state pair (detail/rnea_state.hpp) must give rnea()'s tau and rnea_vjp()'s
    // cotangents, with the workspace overwritten by another RNEA call between the two halves (so
    // the backward reads only what the forward kept), with and without external forces, on the
    // plain and mimic paths.
    void test_rnea_vjp_from_state()
    {
        using T = double;
        Random random(0x6b1e93d5ULL);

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
                    value = random.uniform(-1.0, 1.0);
                }
            }
            std::vector<articulus::SpatialForce<T>> forces(
                static_cast<std::size_t>(model.num_bodies()));
            for (auto& force : forces) {
                force.torque = { random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0),
                    random.uniform(-1.0, 1.0) };
                force.force = { random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0),
                    random.uniform(-1.0, 1.0) };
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
                expect_near(tau[i], tau_reference[i], T(1e-12), "kept-state rnea tau");
                expect_near(q_bar[i], q_bar_reference[i], T(1e-12), "kept-state q_bar");
                expect_near(v_bar[i], v_bar_reference[i], T(1e-12), "kept-state v_bar");
                expect_near(a_bar[i], a_bar_reference[i], T(1e-12), "kept-state a_bar");
            }
        };

        for (const bool with_forces : { false, true }) {
            check(make_scalar_chain(), with_forces);
            check(make_jvp_test_model_no_mimic(), with_forces);
            check(make_jvp_test_model(), with_forces);
        }
    }

    // The kept-factorization pair (detail/inverse_mass_matvec_factors.hpp) must give
    // inverse_mass_matvec()'s z and inverse_mass_matvec_vjp()'s cotangents, with the workspace
    // overwritten by another solve between the two halves, on the plain and mimic paths.
    void test_inverse_mass_matvec_vjp_from_factors()
    {
        using T = double;
        Random random(0x2f7a64c1ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const auto n = static_cast<std::size_t>(model.nv());
            const auto nq = static_cast<std::size_t>(model.nq());
            std::vector<T> q(nq), q_other(nq);
            articulus::random_configuration(model, random.generator, q.data());
            articulus::random_configuration(model, random.generator, q_other.data());
            std::vector<T> x(n), z_bar(n);
            for (auto* values : { &x, &z_bar }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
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
                expect_near(z[i], z_reference[i], T(1e-12), "kept-factor Minv x z");
                expect_near(q_bar[i], q_bar_reference[i], T(1e-10), "kept-factor Minv x q_bar");
                expect_near(x_bar[i], x_bar_reference[i], T(1e-10), "kept-factor Minv x x_bar");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model_no_mimic());
        check(make_jvp_test_model());
    }

    // The kept-center pair (detail/centroidal_center.hpp) must give centroidal_momentum_vjp()'s h
    // and cotangents, with the workspace overwritten by another momentum between the two halves.
    void test_centroidal_momentum_vjp_from_center()
    {
        using T = double;
        Random random(0x6c3e18d5ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const auto n = static_cast<std::size_t>(model.nv());
            const auto nq = static_cast<std::size_t>(model.nq());
            std::vector<T> q(nq), q_other(nq);
            articulus::random_configuration(model, random.generator, q.data());
            articulus::random_configuration(model, random.generator, q_other.data());
            std::vector<T> v(n), h_bar(6);
            for (auto* values : { &v, &h_bar }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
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
                expect_near(h[i], h_reference[i], T(1e-12), "kept-center CMM h");
            }
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(q_bar[i], q_bar_reference[i], T(1e-10), "kept-center CMM q_bar");
                expect_near(v_bar[i], v_bar_reference[i], T(1e-10), "kept-center CMM v_bar");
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
                expect_near(y[i], y_ref[i], T(1e-12), "kept-center A_G^T f y");
                expect_near(q_bar_t[i], q_bar_t_ref[i], T(1e-10), "kept-center A_G^T f q_bar");
            }
            for (std::size_t i = 0; i < 6; ++i) {
                expect_near(f_bar[i], f_bar_ref[i], T(1e-10), "kept-center A_G^T f f_bar");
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
                expect_near(dh[i], dh_ref[i], T(1e-12), "kept-center dh/dt");
            }
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(q_bar_dh[i], q_bar_dh_ref[i], T(1e-10), "kept-center dh/dt q_bar");
                expect_near(v_bar_dh[i], v_bar_dh_ref[i], T(1e-10), "kept-center dh/dt v_bar");
                expect_near(a_bar_dh[i], a_bar_dh_ref[i], T(1e-10), "kept-center dh/dt a_bar");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model_no_mimic());
        check(make_jvp_test_model());
    }

    // T01: Single revolute root-child under gravity. At q = pi/2 (arm pointing along +y, gravity
    // along -y, m = l = g = 1), torque is tau = m*g*l*cos(q) = 0, and its derivative is
    // dtau/dq = -m*g*l*sin(pi/2) = -1 (not zero). Checks root-edge gravity pullback in both
    // RNEA-VJP and ABA-VJP against the closed-form scalar oracle.
    void test_root_gravity_pullback()
    {
        using T = double;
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
        const T q[1] = { T(1.5707963267948966) }; // pi/2
        const T v[1] = { T(0.0) };
        const T a[1] = { T(0.0) };
        const T tau_bar[1] = { T(1.0) };
        T tau[1] = { }, q_bar[1] = { }, v_bar[1] = { }, a_bar[1] = { };
        articulus::rnea_vjp(model, ws, vjp, q, v, a, tau_bar, tau, q_bar, v_bar, a_bar);
        expect_near(tau[0], T(0.0), T(1e-12), "T01 RNEA tau at q=pi/2");
        expect_near(q_bar[0], T(-1.0), T(1e-12), "T01 RNEA-VJP root gravity pullback q_bar=-1");
        expect_near(v_bar[0], T(0.0), T(1e-12), "T01 RNEA-VJP v_bar=0");
        expect_near(a_bar[0], T(1.01), T(1e-12), "T01 RNEA-VJP a_bar=M=1.01");

        const T tau_in[1] = { T(0.0) };
        const T a_seed[1] = { T(1.0) };
        T a_out[1] = { }, aq_bar[1] = { }, av_bar[1] = { }, atau_bar[1] = { };
        articulus::aba_vjp(model, ws, vjp, q, v, tau_in, a_seed, a_out, atau_bar, aq_bar, av_bar);
        expect_near(a_out[0], T(0.0), T(1e-12), "T01 ABA a=0 at q=pi/2");
        expect_near(aq_bar[0], T(1.0 / 1.01), T(1e-12), "T01 ABA-VJP root gravity pullback");
        expect_near(av_bar[0], T(0.0), T(1e-12), "T01 ABA-VJP v_bar=0");
        expect_near(atau_bar[0], T(1.0 / 1.01), T(1e-12), "T01 ABA-VJP tau_bar=1/M");
    }

    void test_kept_factors_public_api()
    {
        using T = double;
        const articulus::Model<T> model = make_jvp_test_model();
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::Workspace<T> ws(model);
        articulus::VjpWorkspace<T> vjp(model);

        std::vector<T> q(static_cast<std::size_t>(nq));
        articulus::neutral(model, q.data());
        std::vector<T> v(static_cast<std::size_t>(nv)), tau(static_cast<std::size_t>(nv)),
            a_bar(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            v[static_cast<std::size_t>(i)] = T(0.15) * T((i * 5) % 7 - 3);
            tau[static_cast<std::size_t>(i)] = T(0.25) * T((i * 3 + 1) % 9 - 4);
            a_bar[static_cast<std::size_t>(i)] = T(0.2) * T((i * 7 + 2) % 11 - 5);
        }

        std::vector<T> a_ref(nv), tau_bar_ref(nv), q_bar_ref(nv), v_bar_ref(nv);
        articulus::aba_vjp(model, ws, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
            a_ref.data(), tau_bar_ref.data(), q_bar_ref.data(), v_bar_ref.data());

        articulus::AbaFactors<T> factors(ws);
        expect(factors.nv() == static_cast<std::size_t>(nv), "AbaFactors::nv() mismatch");
        std::vector<T> a_kept(nv), tau_bar_kept(nv), q_bar_kept(nv), v_bar_kept(nv);
        articulus::aba_keep_factors(
            model, ws, factors, q.data(), v.data(), tau.data(), a_kept.data());
        for (int i = 0; i < nv; ++i) {
            expect_near(factors.acceleration()[i], a_ref[static_cast<std::size_t>(i)], T(1e-12),
                "public AbaFactors saved acceleration");
            expect_near(a_kept[static_cast<std::size_t>(i)], a_ref[static_cast<std::size_t>(i)],
                T(1e-12), "public aba_keep_factors a");
        }
        articulus::aba_vjp_from_factors(model, ws, vjp, factors, q.data(), v.data(), tau.data(),
            a_bar.data(), tau_bar_kept.data(), q_bar_kept.data(), v_bar_kept.data());
        for (int i = 0; i < nv; ++i) {
            expect_near(tau_bar_kept[static_cast<std::size_t>(i)],
                tau_bar_ref[static_cast<std::size_t>(i)], T(1e-12),
                "public aba_vjp_from_factors tau_bar");
            expect_near(q_bar_kept[static_cast<std::size_t>(i)],
                q_bar_ref[static_cast<std::size_t>(i)], T(1e-12),
                "public aba_vjp_from_factors q_bar");
            expect_near(v_bar_kept[static_cast<std::size_t>(i)],
                v_bar_ref[static_cast<std::size_t>(i)], T(1e-12),
                "public aba_vjp_from_factors v_bar");
        }
    }

    TestCases cases()
    {
        return {
            { "rnea_vjp", [] { test_rnea_vjp(); } },
            { "aba_vjp", [] { test_aba_vjp(); } },
            { "aba_vjp_from_factors", [] { test_aba_vjp_from_factors(); } },
            { "rnea_vjp_from_state", [] { test_rnea_vjp_from_state(); } },
            { "inverse_mass_matvec_vjp", [] { test_inverse_mass_matvec_vjp(); } },
            { "inverse_mass_matvec_vjp_from_factors",
                [] { test_inverse_mass_matvec_vjp_from_factors(); } },
            { "centroidal_momentum_vjp_from_center",
                [] { test_centroidal_momentum_vjp_from_center(); } },
            { "root_gravity_pullback", [] { test_root_gravity_pullback(); } },
            { "kept_factors_public_api", [] { test_kept_factors_public_api(); } },
        };
    }

} // namespace articulus_test::scalar_vjp
