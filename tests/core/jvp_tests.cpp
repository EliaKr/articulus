#include <articulus/articulus.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>

#include <cstddef>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_jvp
{

    // rnea_jvp() must agree with two independent oracles: a central finite
    // difference of rnea() along (dq, dv, da) (manifold-aware via
    // integrate(), so this also covers SO(3)/SE(3) joints correctly), and
    // the already finite-difference-checked full analytical Jacobian
    // (dtau_dq . dq + dtau_dv . dv + M(q) . da). Agreement with the first
    // catches a wrong recursion outright; agreement with the second (an
    // exact, not approximate, equality) additionally catches a merely
    // mismatched sign or frame convention that happens to pass the coarser
    // finite-difference tolerance.
    template <class T>
    void check_rnea_jvp_direction(const articulus::Model<T>& model,
        articulus::Workspace<T>& workspace, articulus::JvpWorkspace<T>& jvp,
        articulus::DerivativeWorkspace<T>& derivatives, const std::vector<T>& q,
        const std::vector<T>& v, const std::vector<T>& a, const std::vector<T>& dq,
        const std::vector<T>& dv, const std::vector<T>& da, const std::string& label)
    {
        const int nv = model.nv();
        const int nq = model.nq();
        std::vector<T> tau(static_cast<std::size_t>(nv));
        std::vector<T> dtau(static_cast<std::size_t>(nv));
        articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
            dv.data(), da.data(), tau.data(), dtau.data());

        std::vector<T> tau_reference(static_cast<std::size_t>(nv));
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau_reference.data());
        for (int row = 0; row < nv; ++row) {
            expect_near(tau[static_cast<std::size_t>(row)],
                tau_reference[static_cast<std::size_t>(row)], T(1e-12),
                label + " rnea_jvp primal tau");
        }

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        std::vector<T> q_plus(static_cast<std::size_t>(nq));
        std::vector<T> q_minus(static_cast<std::size_t>(nq));
        articulus::integrate(model, q.data(), dq.data(), epsilon, q_plus.data());
        articulus::integrate(model, q.data(), dq.data(), -epsilon, q_minus.data());
        std::vector<T> v_plus(static_cast<std::size_t>(nv));
        std::vector<T> v_minus(static_cast<std::size_t>(nv));
        std::vector<T> a_plus(static_cast<std::size_t>(nv));
        std::vector<T> a_minus(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            v_plus[idx] = v[idx] + epsilon * dv[idx];
            v_minus[idx] = v[idx] - epsilon * dv[idx];
            a_plus[idx] = a[idx] + epsilon * da[idx];
            a_minus[idx] = a[idx] - epsilon * da[idx];
        }
        std::vector<T> tau_plus(static_cast<std::size_t>(nv));
        std::vector<T> tau_minus(static_cast<std::size_t>(nv));
        articulus::rnea(
            model, workspace, q_plus.data(), v_plus.data(), a_plus.data(), tau_plus.data());
        articulus::rnea(
            model, workspace, q_minus.data(), v_minus.data(), a_minus.data(), tau_minus.data());
        for (int row = 0; row < nv; ++row) {
            const std::size_t r = static_cast<std::size_t>(row);
            const T fd = (tau_plus[r] - tau_minus[r]) / (T(2) * epsilon);
            expect_near(dtau[r], fd, T(2e-5), label + " rnea_jvp vs finite difference");
        }

        std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
            dtau_dq.data(), dtau_dv.data());
        std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::crba(model, workspace, q.data(), M.data());
        for (int row = 0; row < nv; ++row) {
            T expected { };
            for (int column = 0; column < nv; ++column) {
                const std::size_t index
                    = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                    + static_cast<std::size_t>(column);
                expected += dtau_dq[index] * dq[static_cast<std::size_t>(column)]
                    + dtau_dv[index] * dv[static_cast<std::size_t>(column)]
                    + M[index] * da[static_cast<std::size_t>(column)];
            }
            expect_near(dtau[static_cast<std::size_t>(row)], expected, T(1e-9),
                label + " rnea_jvp vs full Jacobian contraction");
        }
    }

    void test_rnea_jvp()
    {
        using T = double;
        Random random(0x7f5e9a31ULL);

        {
            articulus::Model<T> chain = make_scalar_chain();
            chain = chain.with_gravity({ 0.7, -3.2, -9.1 });
            const int nv = chain.nv();
            std::vector<T> q(static_cast<std::size_t>(chain.nq()));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            for (auto& value : q) {
                value = random.uniform(-2.0, 2.0);
            }
            for (auto& value : v) {
                value = random.uniform(-1.0, 1.0);
            }
            for (auto& value : a) {
                value = random.uniform(-1.0, 1.0);
            }
            articulus::Workspace<T> workspace(chain);
            articulus::JvpWorkspace<T> jvp(chain);
            articulus::DerivativeWorkspace<T> derivatives(chain);
            for (int trial = 0; trial < 3; ++trial) {
                std::vector<T> dq(static_cast<std::size_t>(nv));
                std::vector<T> dv(static_cast<std::size_t>(nv));
                std::vector<T> da(static_cast<std::size_t>(nv));
                for (auto& value : dq) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : dv) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : da) {
                    value = random.uniform(-1.0, 1.0);
                }
                check_rnea_jvp_direction(chain, workspace, jvp, derivatives, q, v, a, dq, dv, da,
                    "rnea_jvp (scalar chain)");
            }
        }

        {
            articulus::Model<T> model = make_jvp_test_model();
            const int nv = model.nv();
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            for (auto& value : v) {
                value = random.uniform(-1.0, 1.0);
            }
            for (auto& value : a) {
                value = random.uniform(-1.0, 1.0);
            }
            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            for (int trial = 0; trial < 3; ++trial) {
                std::vector<T> dq(static_cast<std::size_t>(nv));
                std::vector<T> dv(static_cast<std::size_t>(nv));
                std::vector<T> da(static_cast<std::size_t>(nv));
                for (auto& value : dq) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : dv) {
                    value = random.uniform(-1.0, 1.0);
                }
                for (auto& value : da) {
                    value = random.uniform(-1.0, 1.0);
                }
                check_rnea_jvp_direction(model, workspace, jvp, derivatives, q, v, a, dq, dv, da,
                    "rnea_jvp (manifold joints + mimic)");
            }

            // dtau/d(external force) has no existing analytical-derivative
            // oracle (rnea_derivatives holds external forces fixed), so this
            // direction is checked against finite differences only.
            std::vector<articulus::SpatialForce<T>> external(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SpatialForce<T>> external_tangent(external.size());
            for (std::size_t i = 0; i < external.size(); ++i) {
                external[i].torque = random.vector(-1.0, 1.0);
                external[i].force = random.vector(-1.0, 1.0);
                external_tangent[i].torque = random.vector(-1.0, 1.0);
                external_tangent[i].force = random.vector(-1.0, 1.0);
            }
            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), zero.data(),
                zero.data(), zero.data(), external.data(), external_tangent.data(), tau.data(),
                dtau.data());

            const T epsilon = articulus::math::constants<T>::finite_difference_step;
            std::vector<articulus::SpatialForce<T>> external_plus(external.size());
            std::vector<articulus::SpatialForce<T>> external_minus(external.size());
            for (std::size_t i = 0; i < external.size(); ++i) {
                external_plus[i].torque = external[i].torque + external_tangent[i].torque * epsilon;
                external_plus[i].force = external[i].force + external_tangent[i].force * epsilon;
                external_minus[i].torque
                    = external[i].torque - external_tangent[i].torque * epsilon;
                external_minus[i].force = external[i].force - external_tangent[i].force * epsilon;
            }
            std::vector<T> tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(nv));
            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), external_plus.data(),
                tau_plus.data());
            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), external_minus.data(),
                tau_minus.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                const T fd = (tau_plus[r] - tau_minus[r]) / (T(2) * epsilon);
                expect_near(dtau[r], fd, T(2e-5), "rnea_jvp external force tangent");
            }
        }
    }

    // mass_matvec() computes M(q).x directly; cross-check against two
    // independent EXACT (not finite-difference) oracles, since M is linear
    // in x so there is no approximation to tolerate: crba()'s own assembled
    // matrix times x, and RNEA's affinity in its acceleration argument
    // (M(q)e = rnea(q, 0, e) - rnea(q, 0, 0)).
    void test_mass_matvec()
    {
        using T = double;
        Random random(0x3d2f9b17ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            for (auto& value : x) {
                value = random.uniform(-1.0, 1.0);
            }

            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> Mx(static_cast<std::size_t>(nv));
            articulus::mass_matvec(model, workspace, jvp, q.data(), x.data(), Mx.data());

            std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::crba(model, workspace, q.data(), M.data());
            for (int row = 0; row < nv; ++row) {
                T expected { };
                for (int column = 0; column < nv; ++column) {
                    expected += M[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                    + static_cast<std::size_t>(column)]
                        * x[static_cast<std::size_t>(column)];
                }
                expect_near(Mx[static_cast<std::size_t>(row)], expected, T(1e-9),
                    "mass_matvec vs crba() matrix-vector product");
            }

            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau_x(static_cast<std::size_t>(nv));
            std::vector<T> tau_zero(static_cast<std::size_t>(nv));
            articulus::rnea(model, workspace, q.data(), zero.data(), x.data(), tau_x.data());
            articulus::rnea(model, workspace, q.data(), zero.data(), zero.data(), tau_zero.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(Mx[r], tau_x[r] - tau_zero[r], T(1e-9),
                    "mass_matvec vs RNEA affinity in acceleration");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
    }

    // aba_jvp() must agree with three independent oracles, exactly as
    // recommended for this exact composition (RNEA-JVP + a matrix-free mass
    // solve reusing aba()'s own cached U/D-factor): the already
    // finite-difference-checked full analytical Jacobian
    // (ddq_dq.dq + ddq_dv.dv + Minv.dtau), a direct central finite
    // difference of aba() (manifold-aware via integrate()), and an exact
    // (not approximate) round trip through rnea_jvp: feeding the computed
    // (dq, dv, da) back in must reproduce dtau exactly, since
    // RNEA(q, v, ABA(q, v, tau)) = tau identically. aba_derivatives() has no
    // external-force-tangent concept (external forces are held fixed), so
    // the Jacobian cross-check uses a zero external-force tangent while the
    // finite-difference and round-trip checks also exercise a nonzero one.
    void test_aba_jvp()
    {
        using T = double;
        Random random(0x9e2a71f3ULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            const int bodies = model.num_bodies();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            for (auto* values : { &v, &tau, &dq, &dv, &dtau }) {
                for (auto& value : *values) {
                    value = random.uniform(-1.0, 1.0);
                }
            }
            std::vector<articulus::SpatialForce<T>> external(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialForce<T>> external_tangent(
                static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                external[static_cast<std::size_t>(body)]
                    = { random.vector(-1.0, 1.0), random.vector(-1.0, 1.0) };
                external_tangent[static_cast<std::size_t>(body)]
                    = { random.vector(-1.0, 1.0), random.vector(-1.0, 1.0) };
            }

            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), external.data(), external_tangent.data(), a.data(),
                da.data());

            std::vector<T> a_reference(static_cast<std::size_t>(nv));
            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), external.data(),
                a_reference.data());
            for (int row = 0; row < nv; ++row) {
                expect_near(a[static_cast<std::size_t>(row)],
                    a_reference[static_cast<std::size_t>(row)], T(1e-12), "aba_jvp primal a");
            }

            // Oracle 1: the full analytical Jacobian (zero external-force
            // tangent -- aba_derivatives() has no such input).
            articulus::DerivativeWorkspace<T> derivatives(model);
            std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            std::vector<T> acc(static_cast<std::size_t>(nv));
            articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                tau.data(), external.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(),
                acc.data());
            std::vector<T> da_zero_ext(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> no_external_tangent(
                static_cast<std::size_t>(bodies));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), external.data(), no_external_tangent.data(), a.data(),
                da_zero_ext.data());
            for (int row = 0; row < nv; ++row) {
                T expected { };
                for (int column = 0; column < nv; ++column) {
                    const std::size_t index
                        = static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(column);
                    expected += ddq_dq[index] * dq[static_cast<std::size_t>(column)]
                        + ddq_dv[index] * dv[static_cast<std::size_t>(column)]
                        + ddq_dtau[index] * dtau[static_cast<std::size_t>(column)];
                }
                expect_near(da_zero_ext[static_cast<std::size_t>(row)], expected, T(1e-8),
                    "aba_jvp vs full analytical Jacobian contraction");
            }

            // Oracle 2: central finite difference, with the external-force
            // tangent included this time.
            const T epsilon = articulus::math::constants<T>::finite_difference_step;
            std::vector<T> q_plus(static_cast<std::size_t>(nq));
            std::vector<T> q_minus(static_cast<std::size_t>(nq));
            articulus::integrate(model, q.data(), dq.data(), epsilon, q_plus.data());
            articulus::integrate(model, q.data(), dq.data(), -epsilon, q_minus.data());
            std::vector<T> v_plus(static_cast<std::size_t>(nv));
            std::vector<T> v_minus(static_cast<std::size_t>(nv));
            std::vector<T> tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                v_plus[idx] = v[idx] + epsilon * dv[idx];
                v_minus[idx] = v[idx] - epsilon * dv[idx];
                tau_plus[idx] = tau[idx] + epsilon * dtau[idx];
                tau_minus[idx] = tau[idx] - epsilon * dtau[idx];
            }
            std::vector<articulus::SpatialForce<T>> external_plus(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialForce<T>> external_minus(
                static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                const std::size_t idx = static_cast<std::size_t>(body);
                external_plus[idx].torque
                    = external[idx].torque + external_tangent[idx].torque * epsilon;
                external_plus[idx].force
                    = external[idx].force + external_tangent[idx].force * epsilon;
                external_minus[idx].torque
                    = external[idx].torque - external_tangent[idx].torque * epsilon;
                external_minus[idx].force
                    = external[idx].force - external_tangent[idx].force * epsilon;
            }
            std::vector<T> a_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_minus(static_cast<std::size_t>(nv));
            articulus::aba(model, workspace, q_plus.data(), v_plus.data(), tau_plus.data(),
                external_plus.data(), a_plus.data());
            articulus::aba(model, workspace, q_minus.data(), v_minus.data(), tau_minus.data(),
                external_minus.data(), a_minus.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                const T fd = (a_plus[r] - a_minus[r]) / (T(2) * epsilon);
                expect_near(da[r], fd, T(2e-5), "aba_jvp vs finite difference");
            }

            // Oracle 3: the exact RNEA round trip, with the external-force
            // tangent included.
            std::vector<T> tau_reconstructed(static_cast<std::size_t>(nv));
            std::vector<T> dtau_reconstructed(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                dv.data(), da.data(), external.data(), external_tangent.data(),
                tau_reconstructed.data(), dtau_reconstructed.data());
            for (int row = 0; row < nv; ++row) {
                expect_near(dtau_reconstructed[static_cast<std::size_t>(row)],
                    dtau[static_cast<std::size_t>(row)], T(1e-9), "aba_jvp RNEA round trip");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model_no_mimic());
        check(make_jvp_test_model());
    }

    // inverse_mass_matvec() computes M(q)^-1 . x directly; cross-check
    // against two independent EXACT (not finite-difference) oracles, since
    // M^-1 is linear in x so there is no approximation to tolerate:
    // inverse_mass_matrix()'s own dense matrix times x, and aba_jvp with
    // dq = dv = 0 (which the implicit-function-theorem identity reduces to
    // exactly the same matrix-free solve). Covers both plain and mimic
    // models, the latter through the constraint-embedding cluster path.
    void test_inverse_mass_matvec()
    {
        using T = double;
        Random random(0x51c8af2eULL);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            for (auto& value : x) {
                value = random.uniform(-1.0, 1.0);
            }

            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            std::vector<T> z(static_cast<std::size_t>(nv));
            articulus::inverse_mass_matvec(model, workspace, jvp, q.data(), x.data(), z.data());

            std::vector<T> Minv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
            articulus::inverse_mass_matrix(model, workspace, q.data(), Minv.data());
            for (int row = 0; row < nv; ++row) {
                T expected { };
                for (int column = 0; column < nv; ++column) {
                    expected += Minv[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                    + static_cast<std::size_t>(column)]
                        * x[static_cast<std::size_t>(column)];
                }
                expect_near(z[static_cast<std::size_t>(row)], expected, T(1e-9),
                    "inverse_mass_matvec vs inverse_mass_matrix() matrix-vector product");
            }

            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> v(static_cast<std::size_t>(nv));
            for (auto& value : v) {
                value = random.uniform(-1.0, 1.0);
            }
            std::vector<T> tau(static_cast<std::size_t>(nv));
            for (auto& value : tau) {
                value = random.uniform(-1.0, 1.0);
            }
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), zero.data(),
                zero.data(), x.data(), a.data(), da.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(z[r], da[r], T(1e-9), "inverse_mass_matvec vs aba_jvp(dq=dv=0)");
            }

            // Single-pass gravity-free mass_matvec_jvp and inverse_mass_matvec_jvp against the
            // two-call RNEA/ABA difference oracles.
            std::vector<T> dq(static_cast<std::size_t>(nv)), dx(static_cast<std::size_t>(nv));
            for (int row = 0; row < nv; ++row) {
                dq[static_cast<std::size_t>(row)] = random.uniform(-1.0, 1.0);
                dx[static_cast<std::size_t>(row)] = random.uniform(-1.0, 1.0);
            }
            std::vector<T> y(nv), dy(nv), t1(nv), dt1(nv), t0(nv), dt0(nv);
            articulus::detail::mass_matvec_jvp(model.view(), workspace, jvp, q.data(), x.data(),
                dq.data(), dx.data(), y.data(), dy.data());
            articulus::rnea_jvp(model, workspace, jvp, q.data(), zero.data(), x.data(), dq.data(),
                zero.data(), dx.data(), t1.data(), dt1.data());
            articulus::rnea_jvp(model, workspace, jvp, q.data(), zero.data(), zero.data(),
                dq.data(), zero.data(), zero.data(), t0.data(), dt0.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(y[r], t1[r] - t0[r], T(1e-9), "mass_matvec_jvp y");
                expect_near(dy[r], dt1[r] - dt0[r], T(1e-9), "mass_matvec_jvp dy");
            }
            std::vector<T> zj(nv), dzj(nv);
            articulus::detail::inverse_mass_matvec_jvp(model.view(), workspace, jvp, q.data(),
                x.data(), dq.data(), dx.data(), zj.data(), dzj.data());
            articulus::aba_jvp(model, workspace, jvp, q.data(), zero.data(), x.data(), dq.data(),
                zero.data(), dx.data(), t1.data(), dt1.data());
            articulus::aba_jvp(model, workspace, jvp, q.data(), zero.data(), zero.data(), dq.data(),
                zero.data(), zero.data(), t0.data(), dt0.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(zj[r], t1[r] - t0[r], T(1e-9), "inverse_mass_matvec_jvp z");
                expect_near(dzj[r], dt1[r] - dt0[r], T(1e-9), "inverse_mass_matvec_jvp dz");
            }
        };

        check(make_scalar_chain());
        check(make_jvp_test_model());
    }

    void test_tangent_group_dynamics()
    {
        using T = double;
        Random random(0x41b9d203ULL);

        const auto check = [&](const articulus::Model<T>& model, int count) {
            const int nv = model.nv();
            const int nq = model.nq();
            const int nb = model.num_bodies();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(nv), a(nv), tau(nv), x(nv);
            for (int i = 0; i < nv; ++i) {
                v[i] = random.uniform(-1.0, 1.0);
                a[i] = random.uniform(-1.0, 1.0);
                tau[i] = random.uniform(-1.0, 1.0);
                x[i] = random.uniform(-1.0, 1.0);
            }
            std::vector<articulus::SpatialForce<T>> ext(nb);
            for (int b = 0; b < nb; ++b) {
                ext[b] = { { random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5),
                               random.uniform(-0.5, 0.5) },
                    { random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5),
                        random.uniform(-0.5, 0.5) } };
            }
            const std::size_t total = static_cast<std::size_t>(count) * nv;
            std::vector<T> dq(total), dv(total), da(total), dtau(total), dx(total);
            std::vector<T> d_ext(static_cast<std::size_t>(count) * nb * 6);
            for (auto& val : dq)
                val = random.uniform(-1.0, 1.0);
            for (auto& val : dv)
                val = random.uniform(-1.0, 1.0);
            for (auto& val : da)
                val = random.uniform(-1.0, 1.0);
            for (auto& val : dtau)
                val = random.uniform(-1.0, 1.0);
            for (auto& val : dx)
                val = random.uniform(-1.0, 1.0);
            for (auto& val : d_ext)
                val = random.uniform(-0.5, 0.5);

            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jvp(model);

            // rnea_jvp (with external forces + tangents)
            std::vector<T> r_tau(nv), r_dtau(total);
            auto tg_rnea = articulus::TangentGroup<T>(count)
                               .with_dq(dq.data())
                               .with_dv(dv.data())
                               .with_da(da.data())
                               .with_external_forces(d_ext.data());
            articulus::rnea_jvp(model, ws, jvp, q.data(), v.data(), a.data(), tg_rnea, ext.data(),
                r_tau.data(), r_dtau.data());

            // aba_jvp (with external forces + tangents)
            std::vector<T> a_out(nv), a_da(total);
            auto tg_aba = articulus::TangentGroup<T>(count)
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_dtau(dtau.data())
                              .with_external_forces(d_ext.data());
            articulus::aba_jvp(model, ws, jvp, q.data(), v.data(), tau.data(), tg_aba, ext.data(),
                a_out.data(), a_da.data());

            // nonlinear_effects_jvp
            std::vector<T> h_out(nv), h_dh(total);
            auto tg_nle = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dv(dv.data());
            articulus::nonlinear_effects_jvp(
                model, ws, jvp, q.data(), v.data(), tg_nle, ext.data(), h_out.data(), h_dh.data());

            // generalized_gravity_jvp
            std::vector<T> g_out(nv), g_dg(total);
            auto tg_g = articulus::TangentGroup<T>(count).with_dq(dq.data());
            articulus::generalized_gravity_jvp(
                model, ws, q.data(), tg_g, g_out.data(), g_dg.data());

            // mass_matvec_jvp & inverse_mass_matvec_jvp
            std::vector<T> m_y(nv), m_dy(total), im_z(nv), im_dz(total);
            auto tg_mv = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dx(dx.data());
            articulus::detail::mass_matvec_jvp(
                model.view(), ws, jvp, q.data(), x.data(), tg_mv, m_y.data(), m_dy.data());
            articulus::detail::inverse_mass_matvec_jvp(
                model.view(), ws, jvp, q.data(), x.data(), tg_mv, im_z.data(), im_dz.data());

            const auto* ext_tan = reinterpret_cast<const articulus::SpatialForce<T>*>(d_ext.data());
            for (int j = 0; j < count; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * nv;
                std::vector<T> ref_p(nv), ref_t(nv);
                articulus::rnea_jvp(model, ws, jvp, q.data(), v.data(), a.data(), dq.data() + off,
                    dv.data() + off, da.data() + off, ext.data(),
                    ext_tan + static_cast<std::size_t>(j) * nb, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(r_tau[i], ref_p[i], T(1e-12), "group rnea primal");
                    expect_near(r_dtau[off + i], ref_t[i], T(1e-12), "group rnea tangent");
                }
                articulus::aba_jvp(model, ws, jvp, q.data(), v.data(), tau.data(), dq.data() + off,
                    dv.data() + off, dtau.data() + off, ext.data(),
                    ext_tan + static_cast<std::size_t>(j) * nb, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(a_out[i], ref_p[i], T(1e-12), "group aba primal");
                    expect_near(a_da[off + i], ref_t[i], T(1e-12), "group aba tangent");
                }
                articulus::nonlinear_effects_jvp(model, ws, jvp, q.data(), v.data(),
                    dq.data() + off, dv.data() + off, ext.data(), ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(h_out[i], ref_p[i], T(1e-12), "group nle primal");
                    expect_near(h_dh[off + i], ref_t[i], T(1e-12), "group nle tangent");
                }
                articulus::generalized_gravity_jvp(
                    model, ws, q.data(), dq.data() + off, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(g_out[i], ref_p[i], T(1e-12), "group gravity primal");
                    expect_near(g_dg[off + i], ref_t[i], T(1e-12), "group gravity tangent");
                }
                articulus::detail::mass_matvec_jvp(model.view(), ws, jvp, q.data(), x.data(),
                    dq.data() + off, dx.data() + off, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(m_y[i], ref_p[i], T(1e-12), "group mass_matvec primal");
                    expect_near(m_dy[off + i], ref_t[i], T(1e-12), "group mass_matvec tangent");
                }
                articulus::detail::inverse_mass_matvec_jvp(model.view(), ws, jvp, q.data(),
                    x.data(), dq.data() + off, dx.data() + off, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(im_z[i], ref_p[i], T(1e-12), "group inv_mass_matvec primal");
                    expect_near(
                        im_dz[off + i], ref_t[i], T(1e-12), "group inv_mass_matvec tangent");
                }
            }

            // Null-tangent check (dq=nullptr, dv=nullptr, only dtau non-null -> M^-1 dtau)
            std::vector<T> a_null(nv), da_null(total);
            articulus::aba_jvp(model, ws, jvp, q.data(), v.data(), tau.data(),
                articulus::TangentGroup<T>(count).with_dtau(dtau.data()), a_null.data(),
                da_null.data());
            std::vector<T> zero(nv, T(0));
            for (int j = 0; j < count; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * nv;
                std::vector<T> ref_p(nv), ref_t(nv);
                articulus::aba_jvp(model, ws, jvp, q.data(), v.data(), tau.data(), zero.data(),
                    zero.data(), dtau.data() + off, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(da_null[off + i], ref_t[i], T(1e-12), "group aba null dq/dv");
                }
            }
        };

        for (int k : { 1, 5 }) {
            check(make_scalar_chain(), k);
            check(make_jvp_test_model_no_mimic(), k);
            check(make_jvp_test_model(), k);
        }
    }

    TestCases cases()
    {
        return {
            { "rnea_jvp", [] { test_rnea_jvp(); } },
            { "mass_matvec", [] { test_mass_matvec(); } },
            { "aba_jvp", [] { test_aba_jvp(); } },
            { "inverse_mass_matvec", [] { test_inverse_mass_matvec(); } },
            { "tangent_group_dynamics", [] { test_tangent_group_dynamics(); } },
        };
    }

} // namespace articulus_test::scalar_jvp
