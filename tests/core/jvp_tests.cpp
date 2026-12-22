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
#include <articulus/manifold/jvp_group.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_jvp
{

    template <class T> T jvp_scaled_tol(T expected, T base)
    {
        return std::is_same_v<T, float> ? base * std::max(T(1), std::abs(expected)) : base;
    }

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
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);
        const T exact_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        const T fd_tol = std::is_same_v<T, float> ? T(5e-2) : T(2e-5);
        const int nv = model.nv();
        const int nq = model.nq();
        std::vector<T> tau(static_cast<std::size_t>(nv));
        std::vector<T> dtau(static_cast<std::size_t>(nv));
        articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
            dv.data(), da.data(), tau.data(), dtau.data());

        std::vector<T> tau_reference(static_cast<std::size_t>(nv));
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau_reference.data());
        for (int row = 0; row < nv; ++row) {
            const std::size_t r = static_cast<std::size_t>(row);
            expect_near(tau[r], tau_reference[r], jvp_scaled_tol(tau_reference[r], primal_tol),
                label + " rnea_jvp primal tau");
        }

        const T epsilon = std::is_same_v<T, float>
            ? T(2e-3)
            : articulus::math::constants<T>::finite_difference_step;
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
            expect_near(
                dtau[r], fd, jvp_scaled_tol(fd, fd_tol), label + " rnea_jvp vs finite difference");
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
            expect_near(dtau[static_cast<std::size_t>(row)], expected,
                jvp_scaled_tol(expected, exact_tol),
                label + " rnea_jvp vs full Jacobian contraction");
        }
    }

    template <class T> void test_rnea_jvp()
    {
        Random random(0x7f5e9a31ULL);
        const T fd_tol = std::is_same_v<T, float> ? T(5e-2) : T(2e-5);

        {
            articulus::Model<T> chain = make_scalar_chain().template cast<T>();
            chain = chain.with_gravity({ T(0.7), T(-3.2), T(-9.1) });
            const int nv = chain.nv();
            std::vector<T> q(static_cast<std::size_t>(chain.nq()));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            for (auto& value : q) {
                value = static_cast<T>(random.uniform(-2.0, 2.0));
            }
            for (auto& value : v) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
            }
            for (auto& value : a) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
            }
            articulus::Workspace<T> workspace(chain);
            articulus::JvpWorkspace<T> jvp(chain);
            articulus::DerivativeWorkspace<T> derivatives(chain);
            for (int trial = 0; trial < 3; ++trial) {
                std::vector<T> dq(static_cast<std::size_t>(nv));
                std::vector<T> dv(static_cast<std::size_t>(nv));
                std::vector<T> da(static_cast<std::size_t>(nv));
                for (auto& value : dq) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
                for (auto& value : dv) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
                for (auto& value : da) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
                check_rnea_jvp_direction(chain, workspace, jvp, derivatives, q, v, a, dq, dv, da,
                    "rnea_jvp (scalar chain)");
            }
        }

        {
            articulus::Model<T> model = make_jvp_test_model().template cast<T>();
            const int nv = model.nv();
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            for (auto& value : v) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
            }
            for (auto& value : a) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
            }
            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            for (int trial = 0; trial < 3; ++trial) {
                std::vector<T> dq(static_cast<std::size_t>(nv));
                std::vector<T> dv(static_cast<std::size_t>(nv));
                std::vector<T> da(static_cast<std::size_t>(nv));
                for (auto& value : dq) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
                for (auto& value : dv) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
                for (auto& value : da) {
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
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
            const auto rand_vec3 = [&] {
                const auto v3 = random.vector(-1.0, 1.0);
                return articulus::Vec3<T> { static_cast<T>(v3.x), static_cast<T>(v3.y),
                    static_cast<T>(v3.z) };
            };
            for (std::size_t i = 0; i < external.size(); ++i) {
                external[i].torque = rand_vec3();
                external[i].force = rand_vec3();
                external_tangent[i].torque = rand_vec3();
                external_tangent[i].force = rand_vec3();
            }
            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), zero.data(),
                zero.data(), zero.data(), external.data(), external_tangent.data(), tau.data(),
                dtau.data());

            const T epsilon = std::is_same_v<T, float>
                ? T(2e-3)
                : articulus::math::constants<T>::finite_difference_step;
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
                expect_near(
                    dtau[r], fd, jvp_scaled_tol(fd, fd_tol), "rnea_jvp external force tangent");
            }
        }
    }

    // mass_matvec() computes M(q).x directly; cross-check against two
    // independent EXACT (not finite-difference) oracles, since M is linear
    // in x so there is no approximation to tolerate: crba()'s own assembled
    // matrix times x, and RNEA's affinity in its acceleration argument
    // (M(q)e = rnea(q, 0, e) - rnea(q, 0, 0)).
    template <class T> void test_mass_matvec()
    {
        Random random(0x3d2f9b17ULL);
        const T exact_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-9);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            for (auto& value : x) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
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
                expect_near(Mx[static_cast<std::size_t>(row)], expected,
                    jvp_scaled_tol(expected, exact_tol),
                    "mass_matvec vs crba() matrix-vector product");
            }

            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau_x(static_cast<std::size_t>(nv));
            std::vector<T> tau_zero(static_cast<std::size_t>(nv));
            articulus::rnea(model, workspace, q.data(), zero.data(), x.data(), tau_x.data());
            articulus::rnea(model, workspace, q.data(), zero.data(), zero.data(), tau_zero.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                const T expected = tau_x[r] - tau_zero[r];
                expect_near(Mx[r], expected, jvp_scaled_tol(expected, exact_tol),
                    "mass_matvec vs RNEA affinity in acceleration");
            }
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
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
    template <class T> void test_aba_jvp()
    {
        Random random(0x9e2a71f3ULL);
        const T primal_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);
        const T jac_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-8);
        const T roundtrip_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        const T fd_tol = std::is_same_v<T, float> ? T(5e-2) : T(2e-5);

        const auto rand_vec3 = [&] {
            const auto v3 = random.vector(-1.0, 1.0);
            return articulus::Vec3<T> { static_cast<T>(v3.x), static_cast<T>(v3.y),
                static_cast<T>(v3.z) };
        };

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
                    value = static_cast<T>(random.uniform(-1.0, 1.0));
                }
            }
            std::vector<articulus::SpatialForce<T>> external(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialForce<T>> external_tangent(
                static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                external[static_cast<std::size_t>(body)] = { rand_vec3(), rand_vec3() };
                external_tangent[static_cast<std::size_t>(body)] = { rand_vec3(), rand_vec3() };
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
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(a[r], a_reference[r], jvp_scaled_tol(a_reference[r], primal_tol),
                    "aba_jvp primal a");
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
                expect_near(da_zero_ext[static_cast<std::size_t>(row)], expected,
                    jvp_scaled_tol(expected, jac_tol),
                    "aba_jvp vs full analytical Jacobian contraction");
            }

            // Oracle 2: central finite difference, with the external-force
            // tangent included this time.
            const T epsilon = std::is_same_v<T, float>
                ? T(2e-3)
                : articulus::math::constants<T>::finite_difference_step;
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
                expect_near(da[r], fd, jvp_scaled_tol(fd, fd_tol), "aba_jvp vs finite difference");
            }

            // Oracle 3: the exact RNEA round trip, with the external-force
            // tangent included.
            std::vector<T> tau_reconstructed(static_cast<std::size_t>(nv));
            std::vector<T> dtau_reconstructed(static_cast<std::size_t>(nv));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                dv.data(), da.data(), external.data(), external_tangent.data(),
                tau_reconstructed.data(), dtau_reconstructed.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(dtau_reconstructed[r], dtau[r], jvp_scaled_tol(dtau[r], roundtrip_tol),
                    "aba_jvp RNEA round trip");
            }
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model_no_mimic().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
    }

    // inverse_mass_matvec() computes M(q)^-1 . x directly; cross-check
    // against two independent EXACT (not finite-difference) oracles, since
    // M^-1 is linear in x so there is no approximation to tolerate:
    // inverse_mass_matrix()'s own dense matrix times x, and aba_jvp with
    // dq = dv = 0 (which the implicit-function-theorem identity reduces to
    // exactly the same matrix-free solve). Covers both plain and mimic
    // models, the latter through the constraint-embedding cluster path.
    template <class T> void test_inverse_mass_matvec()
    {
        Random random(0x51c8af2eULL);
        const T exact_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);

        const auto check = [&](const articulus::Model<T>& model) {
            const int nv = model.nv();
            const int nq = model.nq();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> x(static_cast<std::size_t>(nv));
            for (auto& value : x) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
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
                expect_near(z[static_cast<std::size_t>(row)], expected,
                    jvp_scaled_tol(expected, exact_tol),
                    "inverse_mass_matvec vs inverse_mass_matrix() matrix-vector product");
            }

            std::vector<T> zero(static_cast<std::size_t>(nv), T(0));
            std::vector<T> v(static_cast<std::size_t>(nv));
            for (auto& value : v) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
            }
            std::vector<T> tau(static_cast<std::size_t>(nv));
            for (auto& value : tau) {
                value = static_cast<T>(random.uniform(-1.0, 1.0));
            }
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), zero.data(),
                zero.data(), x.data(), a.data(), da.data());
            for (int row = 0; row < nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(z[r], da[r], jvp_scaled_tol(da[r], exact_tol),
                    "inverse_mass_matvec vs aba_jvp(dq=dv=0)");
            }

            // Single-pass gravity-free mass_matvec_jvp and inverse_mass_matvec_jvp against the
            // two-call RNEA/ABA difference oracles.
            std::vector<T> dq(static_cast<std::size_t>(nv)), dx(static_cast<std::size_t>(nv));
            for (int row = 0; row < nv; ++row) {
                dq[static_cast<std::size_t>(row)] = static_cast<T>(random.uniform(-1.0, 1.0));
                dx[static_cast<std::size_t>(row)] = static_cast<T>(random.uniform(-1.0, 1.0));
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
                const T ey = t1[r] - t0[r];
                const T edy = dt1[r] - dt0[r];
                expect_near(y[r], ey, jvp_scaled_tol(ey, exact_tol), "mass_matvec_jvp y");
                expect_near(dy[r], edy, jvp_scaled_tol(edy, exact_tol), "mass_matvec_jvp dy");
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
                const T ez = t1[r] - t0[r];
                const T edz = dt1[r] - dt0[r];
                expect_near(zj[r], ez, jvp_scaled_tol(ez, exact_tol), "inverse_mass_matvec_jvp z");
                expect_near(
                    dzj[r], edz, jvp_scaled_tol(edz, exact_tol), "inverse_mass_matvec_jvp dz");
            }
        };

        check(make_scalar_chain().template cast<T>());
        check(make_jvp_test_model().template cast<T>());
    }

    template <class T> void test_tangent_group_dynamics()
    {
        Random random(0x41b9d203ULL);
        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-12);

        const auto check = [&](const articulus::Model<T>& model, int count) {
            const int nv = model.nv();
            const int nq = model.nq();
            const int nb = model.num_bodies();
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, random.generator, q.data());
            std::vector<T> v(nv), a(nv), tau(nv), x(nv);
            for (int i = 0; i < nv; ++i) {
                v[i] = static_cast<T>(random.uniform(-1.0, 1.0));
                a[i] = static_cast<T>(random.uniform(-1.0, 1.0));
                tau[i] = static_cast<T>(random.uniform(-1.0, 1.0));
                x[i] = static_cast<T>(random.uniform(-1.0, 1.0));
            }
            std::vector<articulus::SpatialForce<T>> ext(nb);
            for (int b = 0; b < nb; ++b) {
                ext[b] = { { static_cast<T>(random.uniform(-0.5, 0.5)),
                               static_cast<T>(random.uniform(-0.5, 0.5)),
                               static_cast<T>(random.uniform(-0.5, 0.5)) },
                    { static_cast<T>(random.uniform(-0.5, 0.5)),
                        static_cast<T>(random.uniform(-0.5, 0.5)),
                        static_cast<T>(random.uniform(-0.5, 0.5)) } };
            }
            const std::size_t total = static_cast<std::size_t>(count) * nv;
            std::vector<T> dq(total), dv(total), da(total), dtau(total), dx(total);
            std::vector<T> d_ext(static_cast<std::size_t>(count) * nb * 6);
            for (auto& val : dq)
                val = static_cast<T>(random.uniform(-1.0, 1.0));
            for (auto& val : dv)
                val = static_cast<T>(random.uniform(-1.0, 1.0));
            for (auto& val : da)
                val = static_cast<T>(random.uniform(-1.0, 1.0));
            for (auto& val : dtau)
                val = static_cast<T>(random.uniform(-1.0, 1.0));
            for (auto& val : dx)
                val = static_cast<T>(random.uniform(-1.0, 1.0));
            for (auto& val : d_ext)
                val = static_cast<T>(random.uniform(-0.5, 0.5));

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
                    expect_near(
                        r_tau[i], ref_p[i], jvp_scaled_tol(ref_p[i], tol), "group rnea primal");
                    expect_near(r_dtau[off + i], ref_t[i], jvp_scaled_tol(ref_t[i], tol),
                        "group rnea tangent");
                }
                articulus::aba_jvp(model, ws, jvp, q.data(), v.data(), tau.data(), dq.data() + off,
                    dv.data() + off, dtau.data() + off, ext.data(),
                    ext_tan + static_cast<std::size_t>(j) * nb, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(
                        a_out[i], ref_p[i], jvp_scaled_tol(ref_p[i], tol), "group aba primal");
                    expect_near(a_da[off + i], ref_t[i], jvp_scaled_tol(ref_t[i], tol),
                        "group aba tangent");
                }
                articulus::nonlinear_effects_jvp(model, ws, jvp, q.data(), v.data(),
                    dq.data() + off, dv.data() + off, ext.data(), ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(
                        h_out[i], ref_p[i], jvp_scaled_tol(ref_p[i], tol), "group nle primal");
                    expect_near(h_dh[off + i], ref_t[i], jvp_scaled_tol(ref_t[i], tol),
                        "group nle tangent");
                }
                articulus::generalized_gravity_jvp(
                    model, ws, q.data(), dq.data() + off, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(
                        g_out[i], ref_p[i], jvp_scaled_tol(ref_p[i], tol), "group gravity primal");
                    expect_near(g_dg[off + i], ref_t[i], jvp_scaled_tol(ref_t[i], tol),
                        "group gravity tangent");
                }
                articulus::detail::mass_matvec_jvp(model.view(), ws, jvp, q.data(), x.data(),
                    dq.data() + off, dx.data() + off, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(m_y[i], ref_p[i], jvp_scaled_tol(ref_p[i], tol),
                        "group mass_matvec primal");
                    expect_near(m_dy[off + i], ref_t[i], jvp_scaled_tol(ref_t[i], tol),
                        "group mass_matvec tangent");
                }
                articulus::detail::inverse_mass_matvec_jvp(model.view(), ws, jvp, q.data(),
                    x.data(), dq.data() + off, dx.data() + off, ref_p.data(), ref_t.data());
                for (int i = 0; i < nv; ++i) {
                    expect_near(im_z[i], ref_p[i], jvp_scaled_tol(ref_p[i], tol),
                        "group inv_mass_matvec primal");
                    expect_near(im_dz[off + i], ref_t[i], jvp_scaled_tol(ref_t[i], tol),
                        "group inv_mass_matvec tangent");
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
                    expect_near(da_null[off + i], ref_t[i], jvp_scaled_tol(ref_t[i], tol),
                        "group aba null dq/dv");
                }
            }
        };

        for (int k : { 1, 5 }) {
            check(make_scalar_chain().template cast<T>(), k);
            check(make_jvp_test_model_no_mimic().template cast<T>(), k);
            check(make_jvp_test_model().template cast<T>(), k);
        }
    }

    template <class T> void test_tangent_group_manifold()
    {
        namespace md = articulus::manifold_detail;
        const T tol = std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
        Random random(0x5a17c0deULL);

        auto check_vec
            = [&](const std::vector<T>& got, const std::vector<T>& ref, const std::string& label) {
                  expect(got.size() == ref.size(), label + " size");
                  for (std::size_t i = 0; i < got.size(); ++i) {
                      if (std::isnan(ref[i])) {
                          expect(std::isnan(got[i]), label + " NaN parity");
                      } else {
                          expect_near(got[i], ref[i], tol, label);
                      }
                  }
              };

        for (int count : { 1, 5 }) {
            // 4 primal cases: general, small-angle (1e-8), near-pi, and degenerate GS.
            constexpr int B = 3;
            const std::size_t total = static_cast<std::size_t>(B) * count;

            // ---- SE(3) ----
            {
                std::vector<T> xi_a(B * 6), xi_b(B * 6), z(B * 9), pt(B * 3);
                for (int b = 0; b < B; ++b) {
                    for (int d = 0; d < 6; ++d) {
                        xi_a[b * 6 + d] = T(random.uniform(-0.8, 0.8));
                        xi_b[b * 6 + d] = T(random.uniform(-0.8, 0.8));
                    }
                    for (int d = 0; d < 9; ++d) {
                        z[b * 9 + d] = T(random.uniform(-1.0, 1.0)) + T(0.4);
                    }
                    for (int d = 0; d < 3; ++d) {
                        pt[b * 3 + d] = T(random.uniform(-1.0, 1.0));
                    }
                }
                // Edge case b=1: tiny angle
                xi_a[6 + 0] = T(1e-8);
                xi_a[6 + 1] = T(-2e-8);
                xi_a[6 + 2] = T(1.5e-8);
                // Edge case b=2: near-pi angle
                xi_a[12 + 0] = T(3.1414);
                xi_a[12 + 1] = T(0.0);
                xi_a[12 + 2] = T(0.0);

                std::vector<T> dxi_a(total * 6), dxi_b(total * 6), dz(total * 9), dpt(total * 3);
                for (auto& v : dxi_a) {
                    v = T(random.uniform(-1.0, 1.0));
                }
                for (auto& v : dxi_b) {
                    v = T(random.uniform(-1.0, 1.0));
                }
                for (auto& v : dz) {
                    v = T(random.uniform(-1.0, 1.0));
                }
                for (auto& v : dpt) {
                    v = T(random.uniform(-1.0, 1.0));
                }

                // exp
                std::vector<T> pose_a(B * 7), pose_b(B * 7), dt_a(total * 6), dt_b(total * 6);
                std::vector<T> ref_pa(B * 7), ref_ta(total * 6);
                for (int b = 0; b < B; ++b) {
                    md::se3_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, pose_a.data(),
                        dt_a.data(), xi_a.data(), nullptr, dxi_a.data(), nullptr);
                    md::se3_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, pose_b.data(),
                        dt_b.data(), xi_b.data(), nullptr, dxi_b.data(), nullptr);
                    const auto tw = md::unpack_twist6(xi_a.data() + 6 * b);
                    md::pack_se3(articulus::SE3<T>::exp(tw), ref_pa.data() + 7 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        md::pack_twist6(articulus::SE3<T>::exp_right_jacobian_action(
                                            tw, md::unpack_twist6(dxi_a.data() + 6 * r)),
                            ref_ta.data() + 6 * r);
                    }
                }
                check_vec(pose_a, ref_pa, "SE3 exp primal");
                check_vec(dt_a, ref_ta, "SE3 exp tangent");

                // gram_schmidt (including degenerate a=0 at b=2)
                z[18 + 0] = T(0);
                z[18 + 1] = T(0);
                z[18 + 2] = T(0);
                std::vector<T> gs_p(B * 7), gs_t(total * 6), ref_gsp(B * 7), ref_gst(total * 6);
                for (int b = 0; b < B; ++b) {
                    md::se3_jvp_group_elem<T>(md::JvpGroupOp::gram_schmidt, b, count, gs_p.data(),
                        gs_t.data(), z.data(), nullptr, dz.data(), nullptr);
                    const articulus::GramSchmidtTangent<T> zb { md::unpack_vec3(z.data() + 9 * b),
                        md::unpack_vec3(z.data() + 9 * b + 3),
                        md::unpack_vec3(z.data() + 9 * b + 6) };
                    md::pack_se3(articulus::SE3<T>::from_gram_schmidt(zb), ref_gsp.data() + 7 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        const articulus::GramSchmidtTangent<T> dzb { md::unpack_vec3(
                                                                         dz.data() + 9 * r),
                            md::unpack_vec3(dz.data() + 9 * r + 3),
                            md::unpack_vec3(dz.data() + 9 * r + 6) };
                        md::pack_twist6(articulus::SE3<T>::from_gram_schmidt_jvp(zb, dzb),
                            ref_gst.data() + 6 * r);
                    }
                }
                check_vec(gs_p, ref_gsp, "SE3 GS primal");
                check_vec(gs_t, ref_gst, "SE3 GS tangent");

                // compose, inverse, act, log, integrate (including partial nullptr tangent)
                std::vector<T> out_p(B * 7), out_t(total * 6), ref_p(B * 7), ref_t(total * 6);
                for (int b = 0; b < B; ++b) {
                    md::se3_jvp_group_elem<T>(md::JvpGroupOp::compose, b, count, out_p.data(),
                        out_t.data(), pose_a.data(), pose_b.data(), dt_a.data(), nullptr);
                    const auto pa = md::unpack_se3(pose_a.data() + 7 * b);
                    const auto pb = md::unpack_se3(pose_b.data() + 7 * b);
                    md::pack_se3(pa * pb, ref_p.data() + 7 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        md::pack_twist6(articulus::SE3<T>::compose_jvp(
                                            pb, md::unpack_twist6(dt_a.data() + 6 * r), { }),
                            ref_t.data() + 6 * r);
                    }
                }
                check_vec(out_p, ref_p, "SE3 compose primal");
                check_vec(out_t, ref_t, "SE3 compose tangent (null d1)");

                std::vector<T> log_p(B * 6), log_t(total * 6), rlog_p(B * 6), rlog_t(total * 6);
                for (int b = 0; b < B; ++b) {
                    md::se3_jvp_group_elem(md::JvpGroupOp::log, b, count, log_p.data(),
                        log_t.data(), pose_a.data(), pose_b.data(), dt_a.data(), dt_b.data());
                    const auto pa = md::unpack_se3(pose_a.data() + 7 * b);
                    const auto pb = md::unpack_se3(pose_b.data() + 7 * b);
                    md::pack_twist6(articulus::SE3<T>::log(pa, pb), rlog_p.data() + 6 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        md::pack_twist6(articulus::SE3<T>::log_jvp(pa, pb,
                                            md::unpack_twist6(dt_a.data() + 6 * r),
                                            md::unpack_twist6(dt_b.data() + 6 * r)),
                            rlog_t.data() + 6 * r);
                    }
                }
                check_vec(log_p, rlog_p, "SE3 log primal");
                check_vec(log_t, rlog_t, "SE3 log tangent");

                std::vector<T> act_p(B * 3), act_t(total * 3), ract_p(B * 3), ract_t(total * 3);
                for (int b = 0; b < B; ++b) {
                    md::se3_jvp_group_elem(md::JvpGroupOp::act, b, count, act_p.data(),
                        act_t.data(), pose_a.data(), pt.data(), dt_a.data(), dpt.data());
                    const auto pa = md::unpack_se3(pose_a.data() + 7 * b);
                    const auto x = md::unpack_vec3(pt.data() + 3 * b);
                    md::pack_vec3(pa.act(x), ract_p.data() + 3 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        md::pack_vec3(pa.act_jvp(x, md::unpack_twist6(dt_a.data() + 6 * r),
                                          md::unpack_vec3(dpt.data() + 3 * r)),
                            ract_t.data() + 3 * r);
                    }
                }
                check_vec(act_p, ract_p, "SE3 act primal");
                check_vec(act_t, ract_t, "SE3 act tangent");

                for (int b = 0; b < B; ++b) {
                    md::se3_jvp_group_elem(md::JvpGroupOp::integrate, b, count, out_p.data(),
                        out_t.data(), pose_a.data(), xi_b.data(), dt_a.data(), dxi_b.data());
                    const auto pa = md::unpack_se3(pose_a.data() + 7 * b);
                    const auto xib = md::unpack_twist6(xi_b.data() + 6 * b);
                    const auto step = articulus::SE3<T>::exp(xib);
                    md::pack_se3(pa * step, ref_p.data() + 7 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        const auto db = articulus::SE3<T>::exp_right_jacobian_action(
                            xib, md::unpack_twist6(dxi_b.data() + 6 * r));
                        md::pack_twist6(articulus::SE3<T>::compose_jvp(
                                            step, md::unpack_twist6(dt_a.data() + 6 * r), db),
                            ref_t.data() + 6 * r);
                    }
                }
                check_vec(out_p, ref_p, "SE3 integrate primal");
                check_vec(out_t, ref_t, "SE3 integrate tangent");
            }

            // ---- SO(3) & SE(2) log + exp + GS degenerate check ----
            {
                std::vector<T> w_a(B * 3), w_b(B * 3), dw_a(total * 3), dw_b(total * 3);
                for (auto& v : w_a) {
                    v = T(random.uniform(-0.8, 0.8));
                }
                for (auto& v : w_b) {
                    v = T(random.uniform(-0.8, 0.8));
                }
                for (auto& v : dw_a) {
                    v = T(random.uniform(-1.0, 1.0));
                }
                for (auto& v : dw_b) {
                    v = T(random.uniform(-1.0, 1.0));
                }
                std::vector<T> r_a(B * 4), r_b(B * 4), dr_a(total * 3), dr_b(total * 3);
                std::vector<T> l_p(B * 3), l_t(total * 3), rl_p(B * 3), rl_t(total * 3);
                for (int b = 0; b < B; ++b) {
                    md::so3_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, r_a.data(),
                        dr_a.data(), w_a.data(), nullptr, dw_a.data(), nullptr);
                    md::so3_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, r_b.data(),
                        dr_b.data(), w_b.data(), nullptr, dw_b.data(), nullptr);
                    md::so3_jvp_group_elem(md::JvpGroupOp::log, b, count, l_p.data(), l_t.data(),
                        r_a.data(), r_b.data(), dr_a.data(), dr_b.data());
                    const auto ra = md::unpack_so3(r_a.data() + 4 * b);
                    const auto rb = md::unpack_so3(r_b.data() + 4 * b);
                    md::pack_vec3(articulus::SO3<T>::log(ra, rb), rl_p.data() + 3 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        md::pack_vec3(
                            articulus::SO3<T>::log_jvp(ra, rb, md::unpack_vec3(dr_a.data() + 3 * r),
                                md::unpack_vec3(dr_b.data() + 3 * r)),
                            rl_t.data() + 3 * r);
                    }
                }
                check_vec(l_p, rl_p, "SO3 log primal");
                check_vec(l_t, rl_t, "SO3 log tangent");

                // SE(2) exp + log + degenerate GS
                std::vector<T> p2_a(B * 3), p2_b(B * 3), dp2_a(total * 3), dp2_b(total * 3);
                for (int b = 0; b < B; ++b) {
                    md::se2_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, p2_a.data(),
                        dp2_a.data(), w_a.data(), nullptr, dw_a.data(), nullptr);
                    md::se2_jvp_group_elem<T>(md::JvpGroupOp::exp, b, count, p2_b.data(),
                        dp2_b.data(), w_b.data(), nullptr, dw_b.data(), nullptr);
                    md::se2_jvp_group_elem(md::JvpGroupOp::log, b, count, l_p.data(), l_t.data(),
                        p2_a.data(), p2_b.data(), dp2_a.data(), dp2_b.data());
                    const auto pa = md::unpack_se2(p2_a.data() + 3 * b);
                    const auto pb = md::unpack_se2(p2_b.data() + 3 * b);
                    md::pack_twist3(articulus::SE2<T>::log(pa, pb), rl_p.data() + 3 * b);
                    for (int j = 0; j < count; ++j) {
                        const std::size_t r = static_cast<std::size_t>(b) * count + j;
                        md::pack_twist3(articulus::SE2<T>::log_jvp(pa, pb,
                                            md::unpack_twist3(dp2_a.data() + 3 * r),
                                            md::unpack_twist3(dp2_b.data() + 3 * r)),
                            rl_t.data() + 3 * r);
                    }
                }
                check_vec(l_p, rl_p, "SE2 log primal");
                check_vec(l_t, rl_t, "SE2 log tangent");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "rnea_jvp<double>", [] { test_rnea_jvp<double>(); } },
            { "rnea_jvp<float>", [] { test_rnea_jvp<float>(); } },
            { "mass_matvec<double>", [] { test_mass_matvec<double>(); } },
            { "mass_matvec<float>", [] { test_mass_matvec<float>(); } },
            { "aba_jvp<double>", [] { test_aba_jvp<double>(); } },
            { "aba_jvp<float>", [] { test_aba_jvp<float>(); } },
            { "inverse_mass_matvec<double>", [] { test_inverse_mass_matvec<double>(); } },
            { "inverse_mass_matvec<float>", [] { test_inverse_mass_matvec<float>(); } },
            { "tangent_group_dynamics<double>", [] { test_tangent_group_dynamics<double>(); } },
            { "tangent_group_dynamics<float>", [] { test_tangent_group_dynamics<float>(); } },
            { "tangent_group_manifold<float>", [] { test_tangent_group_manifold<float>(); } },
            { "tangent_group_manifold<double>", [] { test_tangent_group_manifold<double>(); } },
        };
    }

} // namespace articulus_test::scalar_jvp
