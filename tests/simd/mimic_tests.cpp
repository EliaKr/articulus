#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/crba_derivatives.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/crba_derivatives.hpp>
#include <articulus/algorithm/simd/crba_jvp.hpp>
#include <articulus/algorithm/simd/crba_mvp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <random>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_mimic
{
    using articulus_test::set_batched_external_force;

    // A tree with a 6-DoF joint between a leader and its follower, two overlapping clusters,
    // followers in sibling branches, and a leader that is not an ancestor of its follower.
    template <class T> articulus::Model<T> make_test_model(bool floating = false)
    {
        using articulus::JointModel;
        using articulus::SE3;
        using articulus::SO3;
        using articulus::SpatialInertia;
        using articulus::Vec3;
        const auto place
            = [](T x, T y, T z) { return SE3<T> { SO3<T>::identity(), Vec3<T> { x, y, z } }; };
        const auto link = [](T m, T cx, T cy) {
            return SpatialInertia<T>::from_com(
                m, { cx, cy, T(0.05) }, articulus::Mat3<T>::identity() * T(0.02));
        };
        articulus::Model<T> model;
        // With a floating base every body index shifts by one and the base carries the tree.
        const int o = floating ? 1 : 0;
        const auto P = [&](int p) { return p == 0 ? o : p + o; };
        if (floating) {
            model.add_free_floating_base("base", link(T(2.0), T(0.05), T(0.0)));
        } else {
            model.add_root();
        }
        model.add_body("j1", P(0), JointModel<T>::revolute({ 0, 0, 1 }), place(0, 0, T(0.1)),
            link(T(1.0), T(0.1), T(0.0)));
        model.add_body("j2", P(1), JointModel<T>::revolute({ 0, 1, 0 }), place(T(0.2), 0, 0),
            link(T(0.9), T(0.0), T(0.1)));
        model.add_body("j3", P(2), JointModel<T>::se3(), place(T(0.1), T(0.1), 0),
            link(T(0.7), T(0.05), T(0.0)));
        model.add_body("j4", P(3), JointModel<T>::revolute({ 1, 0, 0 }), place(T(0.1), 0, T(0.2)),
            link(T(0.6), T(0.0), T(0.05)));
        model.add_mimic_body("f5", P(4), JointModel<T>::prismatic({ 0, 0, 1 }),
            place(0, T(0.1), T(0.1)), 1 + o, T(0.8), T(-0.1), link(T(0.4), T(0.02), T(0.03)));
        model.add_body("j6", P(1), JointModel<T>::revolute({ 0, 1, 0 }), place(T(-0.2), 0, 0),
            link(T(0.8), T(0.0), T(0.1)));
        model.add_mimic_body("f7", P(6), JointModel<T>::revolute({ 0, 0, 1 }), place(0, T(0.2), 0),
            4 + o, T(-1.3), T(0.2), link(T(0.5), T(0.02), T(0.03)));
        model.add_mimic_body("f8", P(2), JointModel<T>::revolute({ 1, 0, 0 }),
            place(T(0.1), 0, T(0.1)), 4 + o, T(0.6), T(0.0), link(T(0.3), T(0.02), T(0.03)));
        model.add_body("j9", P(8), JointModel<T>::revolute({ 0, 1, 0 }), place(0, 0, T(0.2)),
            link(T(0.3), T(0.0), T(0.05)));
        model.add_frame("tool", 9 + o, place(T(0.1), 0, 0));
        model.set_gravity({ T(0.4), T(-0.7), T(-9.6) });
        return model;
    }

    template <class T, int Width> void test_matches_scalar(int threads, bool floating = false)
    {
        const articulus::Model<T> model = make_test_model<T>(floating);
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const int bodies = model.num_bodies();
        const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;
        expect(model.num_mimic_joints() == 3, "model has mimic joints");

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> a(v), tau(v);
        std::vector<T> dq(v), dv(v), dtau(v), x(v);
        std::vector<T> tau_bar(v), a_bar(v);
        std::vector<T> external(static_cast<std::size_t>(bodies) * 6 * batch_size);
        std::vector<T> external_tangent(external);
        articulus::Workspace<T> scalar_workspace(model);
        articulus::DerivativeWorkspace<T> scalar_derivatives(model);
        articulus::JvpWorkspace<T> scalar_jvp(model);
        articulus::VjpWorkspace<T> scalar_vjp(model);
        const int jacobian_body = bodies - 1;

        struct Expected
        {
            std::vector<articulus::SE3<T>> pose;
            std::vector<articulus::SpatialMotion<T>> velocity;
            std::vector<T> jacobian, rnea, aba, M, minv, dq, dv, ddq, ddv, ddtau, acc;
            std::vector<T> rnea_jvp_tau, rnea_jvp_dtau, aba_jvp_a, aba_jvp_da, crba_mvp_Mx,
                crba_jvp_Mx;
            std::vector<T> rnea_vjp_tau, rnea_vjp_q_bar, rnea_vjp_v_bar, rnea_vjp_a_bar,
                aba_vjp_a, aba_vjp_tau_bar, aba_vjp_q_bar, aba_vjp_v_bar;
        };
        std::vector<Expected> expected(static_cast<std::size_t>(batch_size));

        std::mt19937_64 rng(3);
        std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_env(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, rng, q_env.data());
            std::vector<T> v_env(static_cast<std::size_t>(nv)), a_env(v_env), tau_env(v_env);
            std::vector<T> dq_env(v_env), dv_env(v_env), dtau_env(v_env), x_env(v_env);
            std::vector<T> tau_bar_env(v_env), a_bar_env(v_env);
            for (int dof = 0; dof < nv; ++dof) {
                v_env[dof] = uniform(rng);
                a_env[dof] = uniform(rng);
                tau_env[dof] = uniform(rng);
                dq_env[dof] = uniform(rng);
                dv_env[dof] = uniform(rng);
                dtau_env[dof] = uniform(rng);
                x_env[dof] = uniform(rng);
                tau_bar_env[dof] = uniform(rng);
                a_bar_env[dof] = uniform(rng);
            }
            std::vector<articulus::SpatialForce<T>> external_env(static_cast<std::size_t>(bodies));
            external_env[static_cast<std::size_t>(bodies - 1)]
                = { { T(0.3), T(-0.2), T(0.1) }, { T(1.0), T(0.5), T(-0.7) } };
            std::vector<articulus::SpatialForce<T>> external_tangent_env(
                static_cast<std::size_t>(bodies));
            external_tangent_env[static_cast<std::size_t>(bodies - 1)]
                = { { T(-0.1), T(0.2), T(0.05) }, { T(0.2), T(-0.3), T(0.1) } };
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
                v[idx] = v_env[dof];
                a[idx] = a_env[dof];
                tau[idx] = tau_env[dof];
                dq[idx] = dq_env[dof];
                dv[idx] = dv_env[dof];
                dtau[idx] = dtau_env[dof];
                x[idx] = x_env[dof];
                tau_bar[idx] = tau_bar_env[dof];
                a_bar[idx] = a_bar_env[dof];
            }
            for (int body = 0; body < bodies; ++body) {
                set_batched_external_force(external, body, batch_size, environment,
                    external_env[static_cast<std::size_t>(body)]);
                set_batched_external_force(external_tangent, body, batch_size, environment,
                    external_tangent_env[static_cast<std::size_t>(body)]);
            }

            Expected& e = expected[static_cast<std::size_t>(environment)];
            e.pose.resize(static_cast<std::size_t>(bodies));
            e.velocity.resize(static_cast<std::size_t>(bodies));
            e.jacobian.resize(static_cast<std::size_t>(6) * nv);
            e.rnea.resize(nv);
            e.aba.resize(nv);
            e.acc.resize(nv);
            for (auto* m : { &e.M, &e.minv, &e.dq, &e.dv, &e.ddq, &e.ddv, &e.ddtau }) {
                m->resize(nv2);
            }
            for (auto* m : { &e.rnea_jvp_tau, &e.rnea_jvp_dtau, &e.aba_jvp_a, &e.aba_jvp_da,
                     &e.crba_mvp_Mx, &e.crba_jvp_Mx }) {
                m->resize(static_cast<std::size_t>(nv));
            }
            for (auto* m :
                { &e.rnea_vjp_tau, &e.rnea_vjp_q_bar, &e.rnea_vjp_v_bar, &e.rnea_vjp_a_bar,
                    &e.aba_vjp_a, &e.aba_vjp_tau_bar, &e.aba_vjp_q_bar, &e.aba_vjp_v_bar }) {
                m->resize(static_cast<std::size_t>(nv));
            }
            articulus::forward_kinematics(model, scalar_workspace, q_env.data(), e.pose.data());
            articulus::forward_velocities(
                model, scalar_workspace, q_env.data(), v_env.data(), e.velocity.data());
            articulus::body_jacobian(model, scalar_workspace, q_env.data(), jacobian_body,
                e.jacobian.data(), articulus::ReferenceFrame::World);
            articulus::rnea(model, scalar_workspace, q_env.data(), v_env.data(), a_env.data(),
                external_env.data(), e.rnea.data());
            articulus::aba(model, scalar_workspace, q_env.data(), v_env.data(), tau_env.data(),
                external_env.data(), e.aba.data());
            articulus::crba(model, scalar_workspace, q_env.data(), e.M.data());
            articulus::crba_derivatives(model, scalar_workspace, q_env.data(), e.minv.data());
            articulus::rnea_derivatives(model, scalar_workspace, scalar_derivatives, q_env.data(),
                v_env.data(), a_env.data(), external_env.data(), e.dq.data(), e.dv.data());
            articulus::aba_derivatives(model, scalar_workspace, scalar_derivatives, q_env.data(),
                v_env.data(), tau_env.data(), external_env.data(), e.ddq.data(), e.ddv.data(),
                e.ddtau.data(), e.acc.data());
            articulus::rnea_jvp(model, scalar_workspace, scalar_jvp, q_env.data(), v_env.data(),
                a_env.data(), dq_env.data(), dv_env.data(), x_env.data(), external_env.data(),
                external_tangent_env.data(), e.rnea_jvp_tau.data(), e.rnea_jvp_dtau.data());
            articulus::aba_jvp(model, scalar_workspace, scalar_jvp, q_env.data(), v_env.data(),
                tau_env.data(), dq_env.data(), dv_env.data(), dtau_env.data(), external_env.data(),
                external_tangent_env.data(), e.aba_jvp_a.data(), e.aba_jvp_da.data());
            articulus::crba_mvp(model, scalar_workspace, scalar_jvp, q_env.data(), x_env.data(),
                e.crba_mvp_Mx.data());
            articulus::crba_jvp(model, scalar_workspace, scalar_jvp, q_env.data(), x_env.data(),
                e.crba_jvp_Mx.data());
            articulus::rnea_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), v_env.data(),
                a_env.data(), tau_bar_env.data(), e.rnea_vjp_tau.data(), e.rnea_vjp_q_bar.data(),
                e.rnea_vjp_v_bar.data(), e.rnea_vjp_a_bar.data());
            articulus::aba_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), v_env.data(),
                tau_env.data(), a_bar_env.data(), e.aba_vjp_a.data(), e.aba_vjp_tau_bar.data(),
                e.aba_vjp_q_bar.data(), e.aba_vjp_v_bar.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<articulus::SE3<T>> poses(static_cast<std::size_t>(bodies) * batch_size);
        std::vector<articulus::SpatialMotion<T>> velocities(poses.size());
        std::vector<T> jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> rnea(static_cast<std::size_t>(nv) * batch_size), aba(rnea.size()),
            acc(rnea.size());
        std::vector<T> M(nv2 * batch_size), minv(M), dq_dense(M), dv_dense(M), ddq(M), ddv(M),
            ddtau(M);
        std::vector<T> rnea_jvp_tau(rnea), rnea_jvp_dtau(rnea), aba_jvp_a(rnea),
            aba_jvp_da(rnea), crba_mvp_Mx(rnea), crba_jvp_Mx(rnea);
        std::vector<T> rnea_vjp_tau(rnea), rnea_vjp_q_bar(rnea), rnea_vjp_v_bar(rnea),
            rnea_vjp_a_bar(rnea), aba_vjp_a(rnea), aba_vjp_tau_bar(rnea), aba_vjp_q_bar(rnea),
            aba_vjp_v_bar(rnea);
        articulus::simd::forward_kinematics(model, workspace, q.data(), poses.data());
        articulus::simd::forward_velocities(
            model, workspace, q.data(), v.data(), velocities.data());
        articulus::simd::body_jacobian(model, workspace, q.data(), jacobian_body, jacobian.data(),
            articulus::ReferenceFrame::World);
        articulus::simd::rnea(
            model, workspace, q.data(), v.data(), a.data(), external.data(), rnea.data());
        articulus::simd::aba(
            model, workspace, q.data(), v.data(), tau.data(), external.data(), aba.data());
        articulus::simd::crba(model, workspace, q.data(), M.data());
        articulus::simd::crba_derivatives(model, workspace, q.data(), minv.data());
        articulus::simd::rnea_derivatives(model, workspace, q.data(), v.data(), a.data(),
            external.data(), dq_dense.data(), dv_dense.data());
        articulus::simd::aba_derivatives(model, workspace, q.data(), v.data(), tau.data(),
            external.data(), ddq.data(), ddv.data(), ddtau.data(), acc.data());
        articulus::simd::rnea_jvp(model, workspace, q.data(), v.data(), a.data(), dq.data(),
            dv.data(), x.data(), external.data(), external_tangent.data(), rnea_jvp_tau.data(),
            rnea_jvp_dtau.data());
        articulus::simd::aba_jvp(model, workspace, q.data(), v.data(), tau.data(), dq.data(),
            dv.data(), dtau.data(), external.data(), external_tangent.data(), aba_jvp_a.data(),
            aba_jvp_da.data());
        articulus::simd::crba_mvp(model, workspace, q.data(), x.data(), crba_mvp_Mx.data());
        articulus::simd::crba_jvp(model, workspace, q.data(), x.data(), crba_jvp_Mx.data());
        articulus::simd::rnea_vjp(model, workspace, q.data(), v.data(), a.data(), tau_bar.data(),
            rnea_vjp_tau.data(), rnea_vjp_q_bar.data(), rnea_vjp_v_bar.data(),
            rnea_vjp_a_bar.data());
        articulus::simd::aba_vjp(model, workspace, q.data(), v.data(), tau.data(), a_bar.data(),
            aba_vjp_a.data(), aba_vjp_tau_bar.data(), aba_vjp_q_bar.data(),
            aba_vjp_v_bar.data());

        const T tolerance = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            const Expected& e = expected[static_cast<std::size_t>(environment)];
            for (int body = 0; body < bodies; ++body) {
                const std::size_t index = static_cast<std::size_t>(body) * batch_size + environment;
                expect_near(poses[index].translation.x, e.pose[body].translation.x, tolerance,
                    "SIMD mimic pose x");
                expect_near(poses[index].translation.y, e.pose[body].translation.y, tolerance,
                    "SIMD mimic pose y");
                expect_near(poses[index].translation.z, e.pose[body].translation.z, tolerance,
                    "SIMD mimic pose z");
                expect_near(velocities[index].angular.x, e.velocity[body].angular.x, tolerance,
                    "SIMD mimic body velocity");
                expect_near(velocities[index].linear.y, e.velocity[body].linear.y, tolerance,
                    "SIMD mimic body velocity");
            }
            for (int row = 0; row < 6; ++row) {
                for (int column = 0; column < nv; ++column) {
                    expect_near(jacobian[(static_cast<std::size_t>(column) * 6 + row) * batch_size
                                    + environment],
                        e.jacobian[static_cast<std::size_t>(column) * 6 + row], tolerance,
                        "SIMD mimic Jacobian");
                }
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t index = static_cast<std::size_t>(dof) * batch_size + environment;
                expect_near(rnea[index], e.rnea[dof], tolerance, "SIMD mimic RNEA");
                expect_near(aba[index], e.aba[dof], tolerance, "SIMD mimic ABA");
                expect_near(acc[index], e.acc[dof], tolerance, "SIMD mimic ABA-derivative primal");
            }
            for (int row = 0; row < nv; ++row) {
                for (int column = 0; column < nv; ++column) {
                    const std::size_t entry = static_cast<std::size_t>(row) * nv + column;
                    const std::size_t index = entry * batch_size + environment;
                    expect_near(M[index], e.M[entry], tolerance, "SIMD mimic CRBA");
                    expect_near(minv[index], e.minv[entry], tolerance, "SIMD mimic Minv");
                    expect_near(dq_dense[index], e.dq[entry], tolerance, "SIMD mimic dtau/dq");
                    expect_near(dv_dense[index], e.dv[entry], tolerance, "SIMD mimic dtau/dv");
                    expect_near(ddq[index], e.ddq[entry], tolerance, "SIMD mimic da/dq");
                    expect_near(ddv[index], e.ddv[entry], tolerance, "SIMD mimic da/dv");
                    expect_near(ddtau[index], e.ddtau[entry], tolerance, "SIMD mimic da/dtau");
                }
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t index = static_cast<std::size_t>(dof) * batch_size + environment;
                expect_near(rnea_jvp_tau[index], e.rnea_jvp_tau[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic rnea_jvp tau");
                expect_near(rnea_jvp_dtau[index], e.rnea_jvp_dtau[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic rnea_jvp dtau");
                expect_near(aba_jvp_a[index], e.aba_jvp_a[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic aba_jvp a");
                expect_near(aba_jvp_da[index], e.aba_jvp_da[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic aba_jvp da");
                expect_near(crba_mvp_Mx[index], e.crba_mvp_Mx[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic crba_mvp Mx");
                expect_near(crba_jvp_Mx[index], e.crba_jvp_Mx[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic crba_jvp Mx");
                expect_near(rnea_vjp_tau[index], e.rnea_vjp_tau[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic rnea_vjp tau");
                expect_near(rnea_vjp_q_bar[index], e.rnea_vjp_q_bar[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic rnea_vjp q_bar");
                expect_near(rnea_vjp_v_bar[index], e.rnea_vjp_v_bar[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic rnea_vjp v_bar");
                expect_near(rnea_vjp_a_bar[index], e.rnea_vjp_a_bar[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic rnea_vjp a_bar");
                expect_near(aba_vjp_a[index], e.aba_vjp_a[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic aba_vjp a");
                expect_near(aba_vjp_tau_bar[index],
                    e.aba_vjp_tau_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD mimic aba_vjp tau_bar");
                expect_near(aba_vjp_q_bar[index], e.aba_vjp_q_bar[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic aba_vjp q_bar");
                expect_near(aba_vjp_v_bar[index], e.aba_vjp_v_bar[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD mimic aba_vjp v_bar");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "matches_scalar<float, native>(1)",
                [] { test_matches_scalar<float, articulus::simd::native_width_v<float>>(1); } },
            { "matches_scalar<double, native>(1)",
                [] { test_matches_scalar<double, articulus::simd::native_width_v<double>>(1); } },
            { "matches_scalar<double, native>(2)",
                [] { test_matches_scalar<double, articulus::simd::native_width_v<double>>(2); } },
            { "matches_scalar<double, 1>(1)", [] { test_matches_scalar<double, 1>(1); } },
            { "matches_scalar<float, native>(1, true)",
                [] {
                    test_matches_scalar<float, articulus::simd::native_width_v<float>>(1, true);
                } },
            { "matches_scalar<double, native>(2, true)",
                [] {
                    test_matches_scalar<double, articulus::simd::native_width_v<double>>(2, true);
                } },
        };
    }

} // namespace articulus_test::simd_mimic
