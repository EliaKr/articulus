#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_physics
{

    using articulus::ConstraintSettings;
    using articulus::ConstraintSolver;
    using articulus::ContactKind;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus::ReferenceFrame;
    using articulus::Workspace;

    namespace
    {

        double dot(const std::vector<double>& a, const std::vector<double>& b)
        {
            double sum = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                sum += a[i] * b[i];
            }
            return sum;
        }

        double total_energy(const Model<double>& model, Workspace<double>& ws,
            const std::vector<double>& q, const std::vector<double>& v)
        {
            return articulus::kinetic_energy(model, ws, q.data(), v.data())
                + articulus::potential_energy(model, ws, q.data());
        }

        void random_state(const Model<double>& model, unsigned seed, std::vector<double>& q,
            std::vector<double>& v, std::vector<double>& tau)
        {
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> dist(-0.8, 0.8);
            q.resize(static_cast<std::size_t>(model.nq()));
            v.resize(static_cast<std::size_t>(model.nv()));
            tau.resize(static_cast<std::size_t>(model.nv()));
            articulus::random_configuration(model, rng, q.data());
            for (std::size_t i = 0; i < v.size(); ++i) {
                v[i] = dist(rng);
                tau[i] = dist(rng);
            }
        }

    } // namespace

    // dE/dt = v . tau along ABA trajectories (E = T + V, central difference).
    void test_power_balance()
    {
        const Model<double> model = make_all_joints_model<double>();
        Workspace<double> ws(model);
        const int nq = model.nq(), nv = model.nv();
        const double h = 1e-6;

        for (unsigned seed : { 101u, 102u, 103u }) {
            std::vector<double> q, v, tau;
            random_state(model, seed, q, v, tau);
            std::vector<double> a(static_cast<std::size_t>(nv));
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());

            std::vector<double> qp(static_cast<std::size_t>(nq)), qm(static_cast<std::size_t>(nq));
            std::vector<double> vp(static_cast<std::size_t>(nv)), vm(static_cast<std::size_t>(nv));
            articulus::integrate(model, q.data(), v.data(), h, qp.data());
            articulus::integrate(model, q.data(), v.data(), -h, qm.data());
            for (int i = 0; i < nv; ++i) {
                vp[i] = v[i] + h * a[i];
                vm[i] = v[i] - h * a[i];
            }
            const double dE_dt
                = (total_energy(model, ws, qp, vp) - total_energy(model, ws, qm, vm)) / (2.0 * h);
            const double power = dot(v, tau);
            expect_near(
                dE_dt, power, 1e-6 * std::max(1.0, std::abs(power)), "power balance dE/dt = v.tau");
        }
    }

    // With armature, damping, and smooth Coulomb friction: dE/dt = v.tau - dissipation and
    // dissipation >= 0.
    void test_power_balance_with_joint_dynamics()
    {
        const Model<double> base = make_all_joints_model<double>();
        const int nq = base.nq(), nv = base.nv();
        std::vector<double> arm(static_cast<std::size_t>(nv)), damp(static_cast<std::size_t>(nv)),
            fric(static_cast<std::size_t>(nv)), scale(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            arm[i] = 0.05 + 0.02 * (i % 4);
            damp[i] = 0.1 + 0.05 * (i % 3);
            fric[i] = 0.08 + 0.03 * (i % 5);
            scale[i] = 0.15;
        }
        const Model<double> model
            = base.with_armature(arm).with_damping(damp).with_friction(fric, scale);
        Workspace<double> ws(model);
        const double h = 1e-6;

        for (unsigned seed : { 201u, 202u, 203u }) {
            std::vector<double> q, v, tau;
            random_state(model, seed, q, v, tau);
            std::vector<double> a(static_cast<std::size_t>(nv));
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());

            std::vector<double> qp(static_cast<std::size_t>(nq)), qm(static_cast<std::size_t>(nq));
            std::vector<double> vp(static_cast<std::size_t>(nv)), vm(static_cast<std::size_t>(nv));
            articulus::integrate(model, q.data(), v.data(), h, qp.data());
            articulus::integrate(model, q.data(), v.data(), -h, qm.data());
            for (int i = 0; i < nv; ++i) {
                vp[i] = v[i] + h * a[i];
                vm[i] = v[i] - h * a[i];
            }
            double dissipation = 0.0;
            for (int i = 0; i < nv; ++i) {
                const double vi = v[i];
                const double f_i
                    = damp[i] * vi + fric[i] * vi / std::sqrt(vi * vi + scale[i] * scale[i]);
                expect(vi * f_i >= 0.0, "joint dynamics only dissipate");
                dissipation += vi * f_i;
            }
            const double dE_dt
                = (total_energy(model, ws, qp, vp) - total_energy(model, ws, qm, vm)) / (2.0 * h);
            const double expected = dot(v, tau) - dissipation;
            expect_near(dE_dt, expected, 1e-6 * std::max(1.0, std::abs(dot(v, tau)) + dissipation),
                "power balance with joint dynamics");
        }
    }

    // With g = 0 and unactuated floating base, centroidal momentum rate dh == 0 regardless of
    // arbitrary internal joint torques.
    void test_momentum_conservation_zero_gravity()
    {
        const Model<double> model = make_all_joints_model<double>().with_gravity({ 0.0, 0.0, 0.0 });
        Workspace<double> ws(model);
        const int nv = model.nv();

        for (unsigned seed : { 301u, 302u, 303u }) {
            std::vector<double> q, v, tau;
            random_state(model, seed, q, v, tau);
            for (int i = 0; i < 6; ++i) {
                tau[i] = 0.0;
            }
            std::vector<double> a(static_cast<std::size_t>(nv));
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());
            double h[6] { }, dh[6] { };
            articulus::centroidal_momentum_time_variation(
                model, ws, q.data(), v.data(), a.data(), h, dh);
            for (int k = 0; k < 6; ++k) {
                expect_near(dh[k], 0.0, 1e-12, "momentum conserved at g=0");
            }
        }
    }

    // With gravity and unactuated floating base, dh = (0, m g) about COM and a_com = g regardless
    // of arbitrary internal joint torques.
    void test_momentum_rate_and_com_free_fall()
    {
        const articulus::Vec3<double> g { 0.3, -0.5, -9.81 };
        const Model<double> model = make_all_joints_model<double>().with_gravity(g);
        Workspace<double> ws(model);
        const int nv = model.nv();
        const double total_m = articulus::total_mass(model);

        for (unsigned seed : { 401u, 402u, 403u }) {
            std::vector<double> q, v, tau;
            random_state(model, seed, q, v, tau);
            for (int i = 0; i < 6; ++i) {
                tau[i] = 0.0;
            }
            std::vector<double> a(static_cast<std::size_t>(nv));
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());
            double h[6] { }, dh[6] { };
            articulus::centroidal_momentum_time_variation(
                model, ws, q.data(), v.data(), a.data(), h, dh);
            expect_vec_near({ dh[0], dh[1], dh[2] }, articulus::Vec3<double> { }, 1e-12,
                "angular momentum rate is 0");
            expect_vec_near(
                { dh[3], dh[4], dh[5] }, g * total_m, 1e-12, "linear momentum rate is m*g");

            articulus::Vec3<double> com, v_com, a_com;
            articulus::center_of_mass(
                model, ws, q.data(), v.data(), a.data(), &com, &v_com, &a_com);
            expect_vec_near(a_com, g, 1e-12, "COM free-fall acceleration equals g");
        }
    }

    // Rotating the floating-base orientation and gravity by the same world rotation R leaves RNEA
    // and CRBA unchanged (body-frame velocities and accelerations).
    void test_world_rotation_invariance()
    {
        const articulus::Vec3<double> g { 0.4, -0.7, -9.81 };
        const articulus::SO3<double> R = articulus::SO3<double>::exp({ 0.7, -1.1, 0.5 });
        const articulus::Quaternion<double> qR = R.quaternion();
        const Model<double> model = make_all_joints_model<double>().with_gravity(g);
        const Model<double> rotated = make_all_joints_model<double>().with_gravity(R.act(g));
        Workspace<double> ws1(model), ws2(rotated);
        const int nv = model.nv();
        const std::size_t N = static_cast<std::size_t>(nv);

        for (unsigned seed : { 501u, 502u, 503u }) {
            std::vector<double> q, v, a;
            random_state(model, seed, q, v, a);
            std::vector<double> q_rot = q;
            const articulus::Quaternion<double> qb { q[0], q[1], q[2], q[3] };
            const articulus::Quaternion<double> qb_rot = (qR * qb).normalized();
            const articulus::Vec3<double> tb = R.act({ q[4], q[5], q[6] });
            q_rot[0] = qb_rot.w;
            q_rot[1] = qb_rot.x;
            q_rot[2] = qb_rot.y;
            q_rot[3] = qb_rot.z;
            q_rot[4] = tb.x;
            q_rot[5] = tb.y;
            q_rot[6] = tb.z;

            std::vector<double> tau1(N), tau2(N), M1(N * N), M2(N * N);
            articulus::rnea(model, ws1, q.data(), v.data(), a.data(), tau1.data());
            articulus::rnea(rotated, ws2, q_rot.data(), v.data(), a.data(), tau2.data());
            expect_all_near_relative(tau2, tau1, 1e-12, "world rotation invariance of RNEA");

            articulus::crba(model, ws1, q.data(), M1.data());
            articulus::crba(rotated, ws2, q_rot.data(), M2.data());
            expect_all_near_relative(M2, M1, 1e-12, "world rotation invariance of CRBA");
        }
    }

    // Scaling every body's mass and inertia by k scales RNEA by k and leaves ABA unchanged when
    // tau is also scaled by k.
    void test_mass_scaling()
    {
        const Model<double> model = make_all_joints_model<double>();
        const double k = 2.75;
        std::vector<articulus::SpatialInertia<double>> scaled_inertias;
        scaled_inertias.reserve(static_cast<std::size_t>(model.num_bodies()));
        for (int b = 0; b < model.num_bodies(); ++b) {
            const auto& I = model.inertia()[static_cast<std::size_t>(b)];
            scaled_inertias.push_back(articulus::SpatialInertia<double>::from_com(
                I.mass * k, I.center, I.inertia_com * k));
        }
        const Model<double> scaled = model.with_inertias(scaled_inertias);
        Workspace<double> ws1(model), ws2(scaled);
        const std::size_t N = static_cast<std::size_t>(model.nv());

        std::vector<double> q, v, a;
        random_state(model, 601u, q, v, a);
        std::vector<double> tau1(N), tau2(N), k_tau1(N);
        articulus::rnea(model, ws1, q.data(), v.data(), a.data(), tau1.data());
        articulus::rnea(scaled, ws2, q.data(), v.data(), a.data(), tau2.data());
        for (std::size_t i = 0; i < N; ++i) {
            k_tau1[i] = k * tau1[i];
        }
        expect_all_near_relative(tau2, k_tau1, 1e-11, "mass scaling of RNEA");

        std::vector<double> a1(N), a2(N);
        articulus::aba(model, ws1, q.data(), v.data(), tau1.data(), a1.data());
        articulus::aba(scaled, ws2, q.data(), v.data(), k_tau1.data(), a2.data());
        expect_all_near_relative(a2, a1, 1e-11, "mass scaling invariance of ABA");
    }

    // Impacts: T+ <= T- for e in {0, 0.5}; T+ == T- for e = 1 (both Direct and Recursive).
    void test_impact_energy_bounds()
    {
        const Model<double> model = make_all_joints_model<double>();
        const int tip_a = model.frame_index("tip_a");
        const int tip_b = model.frame_index("tip_b");
        const ContactSet<double> set(model,
            { { tip_a, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                { tip_b, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        Workspace<double> ws(model);
        const std::size_t N = static_cast<std::size_t>(model.nv());
        const std::size_t M = static_cast<std::size_t>(set.force_dimension());

        std::vector<double> q, v, tau;
        random_state(model, 701u, q, v, tau);
        const double T_minus = articulus::kinetic_energy(model, ws, q.data(), v.data());

        for (const auto solver : { ConstraintSolver::Direct, ConstraintSolver::Recursive }) {
            ConstraintSettings<double> settings;
            settings.solver = solver;
            settings.mu = 1e-2;
            settings.tolerance = 1e-13;
            settings.max_iterations = 200;

            for (const double e : { 0.0, 0.5, 1.0 }) {
                std::vector<double> v_plus(N), impulse(M);
                articulus::impulse_dynamics(
                    model, ws, set, q.data(), v.data(), e, settings, v_plus.data(), impulse.data());
                const double T_plus = articulus::kinetic_energy(model, ws, q.data(), v_plus.data());
                if (e < 1.0) {
                    expect(T_plus <= T_minus + 1e-12, "inelastic impact does not create energy");
                } else {
                    expect_near(T_plus, T_minus, 1e-8 * std::max(1.0, T_minus),
                        "elastic impact conserves kinetic energy");
                }
            }
        }
    }

    // When J_c v == 0 (no Baumgarte), bilateral constraint forces do zero work: lambda.(J_c v) = 0
    // and dE/dt = v.tau along the constrained trajectory.
    void test_contact_forces_do_no_work()
    {
        const Model<double> model = make_all_joints_model<double>();
        const int tip_a = model.frame_index("tip_a");
        const ContactSet<double> set(
            model, { { tip_a, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        Workspace<double> ws(model);
        const int nq = model.nq(), nv = model.nv(), mc = set.force_dimension();
        const std::size_t N = static_cast<std::size_t>(nv), M = static_cast<std::size_t>(mc);

        std::vector<double> q, v_raw, tau;
        random_state(model, 801u, q, v_raw, tau);

        ConstraintSettings<double> direct;
        direct.solver = ConstraintSolver::Direct;
        direct.Kp = 0.0;
        direct.Kd = 0.0;

        // Project v_raw onto ker(J_c) via a perfectly inelastic impulse (e = 0).
        std::vector<double> v(N), imp(M);
        articulus::impulse_dynamics(
            model, ws, set, q.data(), v_raw.data(), 0.0, direct, v.data(), imp.data());

        // Verify J_c v == 0.
        std::vector<double> Jc(M * N);
        articulus::contact_jacobian(model, ws, set, q.data(), Jc.data());
        std::vector<double> cv(M, 0.0);
        for (int r = 0; r < mc; ++r) {
            for (int c = 0; c < nv; ++c) {
                cv[r] += Jc[static_cast<std::size_t>(c) * M + r] * v[c];
            }
            expect_near(cv[r], 0.0, 1e-12, "projected contact velocity is zero");
        }

        std::vector<double> a(N), lambda(M);
        articulus::constrained_aba(
            model, ws, set, q.data(), v.data(), tau.data(), direct, a.data(), lambda.data());
        expect_near(dot(lambda, cv), 0.0, 1e-12, "contact forces do no work");

        const double h = 1e-6;
        std::vector<double> qp(static_cast<std::size_t>(nq)), qm(static_cast<std::size_t>(nq));
        std::vector<double> vp(N), vm(N);
        articulus::integrate(model, q.data(), v.data(), h, qp.data());
        articulus::integrate(model, q.data(), v.data(), -h, qm.data());
        for (int i = 0; i < nv; ++i) {
            vp[i] = v[i] + h * a[i];
            vm[i] = v[i] - h * a[i];
        }
        const double dE_dt
            = (total_energy(model, ws, qp, vp) - total_energy(model, ws, qm, vm)) / (2.0 * h);
        const double power = dot(v, tau);
        expect_near(dE_dt, power, 1e-6 * std::max(1.0, std::abs(power)),
            "constrained power balance dE/dt = v.tau");
    }

    // Semi-implicit Euler step: first-order energy drift without damping (halving dt halves
    // drift), and monotonic energy decay with damping and tau = 0.
    void test_step_energy_order_and_damping()
    {
        const Model<double> model = make_all_joints_model<double>();
        Workspace<double> ws(model);
        const std::size_t N = static_cast<std::size_t>(model.nv());
        std::vector<double> q0, v0, unused_tau;
        random_state(model, 901u, q0, v0, unused_tau);
        const std::vector<double> zero_tau(N, 0.0);
        const double E0 = total_energy(model, ws, q0, v0);

        auto drift_at = [&](double dt) {
            const int steps = static_cast<int>(std::llround(0.2 / dt));
            std::vector<double> q = q0, v = v0, qn(q0.size()), vn(N);
            for (int s = 0; s < steps; ++s) {
                articulus::step(
                    model, ws, q.data(), v.data(), zero_tau.data(), dt, qn.data(), vn.data());
                q.swap(qn);
                v.swap(vn);
            }
            return std::abs(total_energy(model, ws, q, v) - E0);
        };
        const double e1 = drift_at(2e-4);
        const double e2 = drift_at(1e-4);
        const double e3 = drift_at(5e-5);
        expect(e1 > 1e-8 && e2 > 1e-8 && e3 > 1e-8, "nonzero energy drift for order check");
        const double r12 = e1 / e2;
        const double r23 = e2 / e3;
        expect(r12 >= 1.8 && r12 <= 2.2, "first-order energy drift ratio 2e-4/1e-4");
        expect(r23 >= 1.8 && r23 <= 2.2, "first-order energy drift ratio 1e-4/5e-5");

        // Monotonic decay with damping.
        const Model<double> damped = model.with_damping(std::vector<double>(N, 1.5));
        Workspace<double> dws(damped);
        std::vector<double> q = q0, v = v0, qn(q0.size()), vn(N);
        double prev_E = total_energy(damped, dws, q, v);
        const double start_E = prev_E;
        for (int s = 0; s < 50; ++s) {
            articulus::step(
                damped, dws, q.data(), v.data(), zero_tau.data(), 1e-3, qn.data(), vn.data());
            q.swap(qn);
            v.swap(vn);
            const double E = total_energy(damped, dws, q, v);
            expect(E <= prev_E + 1e-12, "damped step energy decreases monotonically");
            prev_E = E;
        }
        expect(prev_E < start_E, "damped step dissipates energy");
    }

    TestCases cases()
    {
        return {
            { "power_balance", test_power_balance },
            { "power_balance_with_joint_dynamics", test_power_balance_with_joint_dynamics },
            { "momentum_conservation_zero_gravity", test_momentum_conservation_zero_gravity },
            { "momentum_rate_and_com_free_fall", test_momentum_rate_and_com_free_fall },
            { "world_rotation_invariance", test_world_rotation_invariance },
            { "mass_scaling", test_mass_scaling },
            { "impact_energy_bounds", test_impact_energy_bounds },
            { "contact_forces_do_no_work", test_contact_forces_do_no_work },
            { "step_energy_order_and_damping", test_step_energy_order_and_damping },
        };
    }

} // namespace articulus_test::scalar_physics
