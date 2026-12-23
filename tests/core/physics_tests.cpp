#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/mimic_model.hpp"
#include "../support/parity/physics.hpp"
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
    namespace parity = articulus_test::parity;

    namespace
    {

        template <class T>
        T total_energy(const Model<T>& model, Workspace<T>& ws, const std::vector<T>& q,
            const std::vector<T>& v)
        {
            return articulus::kinetic_energy(model, ws, q.data(), v.data())
                + articulus::potential_energy(model, ws, q.data());
        }

        template <class T>
        void check_scalar_power_balance(const Model<T>& model, Workspace<T>& ws,
            const std::vector<T>& q, const std::vector<T>& v, const std::vector<T>& tau,
            const std::vector<T>& a, const std::string& label,
            const std::vector<double>* dissipation = nullptr)
        {
            using Tol = parity::PhysicsTolerances<T>;
            const int nq = model.nq();
            const int nv = model.nv();
            const T h = Tol::power_fd_step();

            std::vector<T> qp(static_cast<std::size_t>(nq)), qm(static_cast<std::size_t>(nq));
            std::vector<T> vp(static_cast<std::size_t>(nv)), vm(static_cast<std::size_t>(nv));
            articulus::integrate(model, q.data(), v.data(), h, qp.data());
            articulus::integrate(model, q.data(), v.data(), -h, qm.data());
            for (int i = 0; i < nv; ++i) {
                const auto idx = static_cast<std::size_t>(i);
                vp[idx] = v[idx] + h * a[idx];
                vm[idx] = v[idx] - h * a[idx];
            }
            const std::vector<T> Ep { total_energy(model, ws, qp, vp) };
            const std::vector<T> Em { total_energy(model, ws, qm, vm) };
            parity::verify_power_balance(1, nv, v, tau, Ep, Em, h, Tol::power_rel_tol(), label,
                dissipation, Tol::power_abs_tol());
        }

        template <class T>
        void check_translation_invariance_on(
            const Model<T>& model, unsigned seed, const std::string& label)
        {
            using Tol = parity::PhysicsTolerances<T>;
            Workspace<T> ws(model);
            const std::size_t N = static_cast<std::size_t>(model.nv());
            const articulus::Vec3<T> delta { T(1.75), T(-2.3), T(0.9) };

            std::vector<T> q, v, a;
            parity::sample_batch_state(model, 1, seed, q, v, a);
            const std::vector<T> q_shifted
                = parity::shift_floating_base_translation(model, q, 1, delta);

            std::vector<T> tau1(N), tau2(N), aba1(N), aba2(N), M1(N * N), M2(N * N), dV1(N), dV2(N);
            articulus::rnea(model, ws, q.data(), v.data(), a.data(), tau1.data());
            articulus::rnea(model, ws, q_shifted.data(), v.data(), a.data(), tau2.data());

            articulus::aba(model, ws, q.data(), v.data(), tau1.data(), aba1.data());
            articulus::aba(model, ws, q_shifted.data(), v.data(), tau1.data(), aba2.data());

            articulus::crba(model, ws, q.data(), M1.data());
            articulus::crba(model, ws, q_shifted.data(), M2.data());

            const std::vector<T> T1 { articulus::kinetic_energy(model, ws, q.data(), v.data()) };
            const std::vector<T> T2 { articulus::kinetic_energy(
                model, ws, q_shifted.data(), v.data()) };
            const std::vector<T> V1 { articulus::potential_energy(
                model, ws, q.data(), dV1.data()) };
            const std::vector<T> V2 { articulus::potential_energy(
                model, ws, q_shifted.data(), dV2.data()) };

            articulus::Vec3<T> com1, com2;
            articulus::center_of_mass(model, ws, q.data(), &com1);
            articulus::center_of_mass(model, ws, q_shifted.data(), &com2);

            parity::verify_translation_invariance(1, model.gravity(), articulus::total_mass(model),
                delta, tau1, tau2, aba1, aba2, M1, M2, T1, T2, V1, V2, dV1, dV2,
                std::vector<articulus::Vec3<T>> { com1 }, std::vector<articulus::Vec3<T>> { com2 },
                Tol::invariance_rel_tol(), label);
        }

        template <class T>
        void check_impact_set(const Model<T>& model, const ContactSet<T>& set, unsigned seed,
            bool check_recursive, const std::string& label)
        {
            using Tol = parity::PhysicsTolerances<T>;
            Workspace<T> ws(model);
            const int nv = model.nv();
            const int mc = set.force_dimension();
            const std::size_t N = static_cast<std::size_t>(nv);
            const std::size_t M = static_cast<std::size_t>(mc);

            std::vector<T> q, v, unused_tau;
            parity::sample_batch_state(model, 1, seed, q, v, unused_tau);

            std::vector<T> Jc(M * N);
            articulus::contact_jacobian(model, ws, set, q.data(), Jc.data());
            const std::vector<T> T_minus { articulus::kinetic_energy(
                model, ws, q.data(), v.data()) };

            std::vector<ConstraintSolver> solvers { ConstraintSolver::Direct };
            if (check_recursive) {
                solvers.push_back(ConstraintSolver::Recursive);
            }

            for (const auto solver : solvers) {
                ConstraintSettings<T> settings;
                settings.solver = solver;
                settings.mu = T(1e-2);
                settings.tolerance = Tol::is_double ? T(1e-13) : T(1e-6);
                settings.max_iterations = 200;

                const double elastic_tol = solver == ConstraintSolver::Direct
                    ? Tol::elastic_direct_rel_tol()
                    : Tol::elastic_recursive_rel_tol();
                const std::string solver_tag
                    = label + (solver == ConstraintSolver::Direct ? " [direct]" : " [recursive]");

                for (const T e : { T(0.0), T(0.5), T(1.0) }) {
                    std::vector<T> v_plus(N), impulse(M);
                    articulus::impulse_dynamics(model, ws, set, q.data(), v.data(), e, settings,
                        v_plus.data(), impulse.data());
                    const std::vector<T> T_plus { articulus::kinetic_energy(
                        model, ws, q.data(), v_plus.data()) };
                    parity::verify_impact_restitution_and_energy(1, nv, mc, e, Jc, v, v_plus,
                        T_minus, T_plus, Tol::restitution_tol(), elastic_tol,
                        Tol::min_impact_dissipation_ratio(),
                        solver_tag + " e=" + std::to_string(static_cast<double>(e)), &impulse);
                }
            }
        }

        template <class T>
        void check_contact_no_work_set(const Model<T>& model, const ContactSet<T>& set,
            unsigned seed, const std::string& label)
        {
            using Tol = parity::PhysicsTolerances<T>;
            Workspace<T> ws(model);
            const int nv = model.nv();
            const int mc = set.force_dimension();
            const std::size_t N = static_cast<std::size_t>(nv);
            const std::size_t M = static_cast<std::size_t>(mc);

            std::vector<T> q, v_raw, tau;
            parity::sample_batch_state(model, 1, seed, q, v_raw, tau);

            ConstraintSettings<T> direct;
            direct.solver = ConstraintSolver::Direct;
            direct.Kp = T(0);
            direct.Kd = T(0);

            // Project v_raw onto ker(J_c) via a perfectly inelastic impulse (e = 0).
            std::vector<T> v(N), imp(M);
            articulus::impulse_dynamics(
                model, ws, set, q.data(), v_raw.data(), T(0), direct, v.data(), imp.data());

            std::vector<T> Jc(M * N);
            articulus::contact_jacobian(model, ws, set, q.data(), Jc.data());
            const std::vector<double> cv
                = parity::contact_velocity_slice(Jc.data(), v.data(), nv, mc);
            const double zero_tol = Tol::is_double ? 1e-11 : 5e-4;
            for (int r = 0; r < mc; ++r) {
                expect_near(cv[static_cast<std::size_t>(r)], 0.0, zero_tol,
                    label + ": projected contact velocity is zero");
            }

            std::vector<T> a(N), lambda(M);
            articulus::constrained_aba(
                model, ws, set, q.data(), v.data(), tau.data(), direct, a.data(), lambda.data());
            double lambda_dot_cv = 0.0;
            for (int r = 0; r < mc; ++r) {
                lambda_dot_cv += static_cast<double>(lambda[static_cast<std::size_t>(r)])
                    * cv[static_cast<std::size_t>(r)];
            }
            expect_near(lambda_dot_cv, 0.0, zero_tol, label + ": contact forces do no work");

            check_scalar_power_balance(model, ws, q, v, tau, a, label + " constrained power");
        }

    } // namespace

    // dE/dt = v . tau along ABA trajectories (E = T + V, central difference).
    template <class T> void test_power_balance()
    {
        const Model<T> model = make_all_joints_model<T>();
        Workspace<T> ws(model);
        const std::size_t N = static_cast<std::size_t>(model.nv());

        for (unsigned seed : { 101u, 102u, 103u }) {
            std::vector<T> q, v, tau;
            parity::sample_batch_state(model, 1, seed, q, v, tau);
            std::vector<T> a(N);
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());
            check_scalar_power_balance(model, ws, q, v, tau, a, "power balance dE/dt = v.tau");
        }
    }

    // With armature, damping, and smooth Coulomb friction: dE/dt = v.tau - dissipation and
    // dissipation >= 0.
    template <class T> void test_power_balance_with_joint_dynamics()
    {
        const Model<T> base = make_all_joints_model<T>();
        const int nv = base.nv();
        const std::size_t N = static_cast<std::size_t>(nv);
        std::vector<T> arm(N), damp(N), fric(N), scale(N);
        for (int i = 0; i < nv; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            arm[idx] = static_cast<T>(0.05 + 0.02 * (i % 4));
            damp[idx] = static_cast<T>(0.1 + 0.05 * (i % 3));
            fric[idx] = static_cast<T>(0.08 + 0.03 * (i % 5));
            scale[idx] = T(0.15);
        }
        const Model<T> model
            = base.with_armature(arm).with_damping(damp).with_friction(fric, scale);
        Workspace<T> ws(model);

        for (unsigned seed : { 201u, 202u, 203u }) {
            std::vector<T> q, v, tau;
            parity::sample_batch_state(model, 1, seed, q, v, tau);
            std::vector<T> a(N);
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());
            const auto dissipation = parity::joint_dynamics_dissipation(
                1, nv, v, damp, fric, scale, "power balance joint dynamics");
            check_scalar_power_balance(
                model, ws, q, v, tau, a, "power balance with joint dynamics", &dissipation);
        }
    }

    // With g = 0 and unactuated floating base, centroidal momentum rate dh == 0 regardless of
    // arbitrary internal joint torques.
    template <class T> void test_momentum_conservation_zero_gravity()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const articulus::Vec3<T> zero_g { T(0), T(0), T(0) };
        const Model<T> model = make_all_joints_model<T>().with_gravity(zero_g);
        Workspace<T> ws(model);
        const std::size_t N = static_cast<std::size_t>(model.nv());

        for (unsigned seed : { 301u, 302u, 303u }) {
            std::vector<T> q, v, tau;
            parity::sample_batch_state(model, 1, seed, q, v, tau);
            for (int i = 0; i < 6; ++i) {
                tau[static_cast<std::size_t>(i)] = T(0);
            }
            std::vector<T> a(N), h(6), dh(6);
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());
            articulus::centroidal_momentum_time_variation(
                model, ws, q.data(), v.data(), a.data(), h.data(), dh.data());
            parity::verify_momentum_and_free_fall(1, zero_g, articulus::total_mass(model), dh,
                std::vector<T> { }, Tol::momentum_tol(), "momentum conserved at g=0");
        }
    }

    // With gravity and unactuated floating base, dh = (0, m g) about COM and a_com = g regardless
    // of arbitrary internal joint torques.
    template <class T> void test_momentum_rate_and_com_free_fall()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const articulus::Vec3<T> g { T(0.3), T(-0.5), T(-9.81) };
        const Model<T> model = make_all_joints_model<T>().with_gravity(g);
        Workspace<T> ws(model);
        const std::size_t N = static_cast<std::size_t>(model.nv());
        const T total_m = articulus::total_mass(model);

        for (unsigned seed : { 401u, 402u, 403u }) {
            std::vector<T> q, v, tau;
            parity::sample_batch_state(model, 1, seed, q, v, tau);
            for (int i = 0; i < 6; ++i) {
                tau[static_cast<std::size_t>(i)] = T(0);
            }
            std::vector<T> a(N), h(6), dh(6);
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());
            articulus::centroidal_momentum_time_variation(
                model, ws, q.data(), v.data(), a.data(), h.data(), dh.data());

            articulus::Vec3<T> com, v_com, a_com;
            articulus::center_of_mass(
                model, ws, q.data(), v.data(), a.data(), &com, &v_com, &a_com);
            const std::vector<articulus::Vec3<T>> a_com_vec { a_com };
            parity::verify_momentum_and_free_fall(1, g, total_m, std::vector<T> { }, dh,
                Tol::momentum_tol(), "free-fall momentum and COM", &a_com_vec);
        }
    }

    // Rotating the floating-base orientation and gravity by the same world rotation R leaves RNEA,
    // ABA, and CRBA unchanged (body-frame velocities and accelerations).
    template <class T> void test_world_rotation_invariance()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const articulus::Vec3<T> g { T(0.4), T(-0.7), T(-9.81) };
        const articulus::SO3<T> R = articulus::SO3<T>::exp({ T(0.7), T(-1.1), T(0.5) });
        const articulus::Quaternion<T> qR = R.quaternion();
        const Model<T> model = make_all_joints_model<T>().with_gravity(g);
        const Model<T> rotated = make_all_joints_model<T>().with_gravity(R.act(g));
        Workspace<T> ws1(model), ws2(rotated);
        const std::size_t N = static_cast<std::size_t>(model.nv());

        for (unsigned seed : { 501u, 502u, 503u }) {
            std::vector<T> q, v, a;
            parity::sample_batch_state(model, 1, seed, q, v, a);
            std::vector<T> q_rot = q;
            const articulus::Quaternion<T> qb { q[0], q[1], q[2], q[3] };
            const articulus::Quaternion<T> qb_rot = (qR * qb).normalized();
            const articulus::Vec3<T> tb = R.act({ q[4], q[5], q[6] });
            q_rot[0] = qb_rot.w;
            q_rot[1] = qb_rot.x;
            q_rot[2] = qb_rot.y;
            q_rot[3] = qb_rot.z;
            q_rot[4] = tb.x;
            q_rot[5] = tb.y;
            q_rot[6] = tb.z;

            std::vector<T> tau1(N), tau2(N), aba1(N), aba2(N), M1(N * N), M2(N * N);
            articulus::rnea(model, ws1, q.data(), v.data(), a.data(), tau1.data());
            articulus::rnea(rotated, ws2, q_rot.data(), v.data(), a.data(), tau2.data());
            expect_all_near_relative(
                tau2, tau1, Tol::invariance_rel_tol(), "world rotation invariance of RNEA");

            articulus::aba(model, ws1, q.data(), v.data(), tau1.data(), aba1.data());
            articulus::aba(rotated, ws2, q_rot.data(), v.data(), tau1.data(), aba2.data());
            expect_all_near_relative(
                aba2, aba1, Tol::invariance_rel_tol(), "world rotation invariance of ABA");

            articulus::crba(model, ws1, q.data(), M1.data());
            articulus::crba(rotated, ws2, q_rot.data(), M2.data());
            expect_all_near_relative(
                M2, M1, Tol::invariance_rel_tol(), "world rotation invariance of CRBA");
        }
    }

    // Shifting the floating-base world translation by delta leaves RNEA, ABA, CRBA, T, and dV/dq
    // unchanged, shifts V by -m g . delta, and shifts COM by +delta.
    template <class T> void test_world_translation_invariance()
    {
        const articulus::Vec3<T> g { T(0.4), T(-0.7), T(-9.81) };
        const Model<T> model = make_all_joints_model<T>().with_gravity(g);
        for (unsigned seed : { 551u, 552u, 553u }) {
            check_translation_invariance_on(model, seed, "all_joints world translation invariance");
        }
    }

    // Scaling every body's mass and inertia by k scales RNEA by k and leaves ABA unchanged when
    // tau is also scaled by k.
    template <class T> void test_mass_scaling()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const Model<T> model = make_all_joints_model<T>();
        const T k = T(2.75);
        std::vector<articulus::SpatialInertia<T>> scaled_inertias;
        scaled_inertias.reserve(static_cast<std::size_t>(model.num_bodies()));
        for (int b = 0; b < model.num_bodies(); ++b) {
            const auto& I = model.inertia()[static_cast<std::size_t>(b)];
            scaled_inertias.push_back(
                articulus::SpatialInertia<T>::from_com(I.mass * k, I.center, I.inertia_com * k));
        }
        const Model<T> scaled = model.with_inertias(scaled_inertias);
        Workspace<T> ws1(model), ws2(scaled);
        const std::size_t N = static_cast<std::size_t>(model.nv());

        std::vector<T> q, v, a;
        parity::sample_batch_state(model, 1, 601u, q, v, a);
        std::vector<T> tau1(N), tau2(N), k_tau1(N);
        articulus::rnea(model, ws1, q.data(), v.data(), a.data(), tau1.data());
        articulus::rnea(scaled, ws2, q.data(), v.data(), a.data(), tau2.data());
        for (std::size_t i = 0; i < N; ++i) {
            k_tau1[i] = k * tau1[i];
        }
        expect_all_near_relative(tau2, k_tau1, Tol::invariance_rel_tol(), "mass scaling of RNEA");

        std::vector<T> a1(N), a2(N);
        articulus::aba(model, ws1, q.data(), v.data(), tau1.data(), a1.data());
        articulus::aba(scaled, ws2, q.data(), v.data(), k_tau1.data(), a2.data());
        expect_all_near_relative(
            a2, a1, Tol::invariance_rel_tol(), "mass scaling invariance of ABA");
    }

    // Impacts: strict dissipation for e in {0, 0.5}, restitution law J_c v+ == -e J_c v, and
    // tight elastic conservation for e = 1 across Point/Wrench and Local/World/LocalWorldAligned.
    template <class T> void test_impact_energy_bounds()
    {
        const Model<T> model = make_all_joints_model<T>();
        const int tip_a = model.frame_index("tip_a");
        const int tip_b = model.frame_index("tip_b");

        const ContactSet<T> point_lwa(model,
            { { tip_a, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                { tip_b, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        check_impact_set(model, point_lwa, 701u, true, "Point/LWA impact");

        const ContactSet<T> wrench_local_point_world(model,
            { { tip_a, ContactKind::Wrench, ReferenceFrame::Local },
                { tip_b, ContactKind::Point, ReferenceFrame::World } });
        check_impact_set(model, wrench_local_point_world, 702u, true, "Wrench/Local+Point/World");

        const ContactSet<T> wrench_world_point_local(model,
            { { tip_b, ContactKind::Wrench, ReferenceFrame::World },
                { tip_a, ContactKind::Point, ReferenceFrame::Local } });
        check_impact_set(model, wrench_world_point_local, 703u, false, "Wrench/World+Point/Local");
    }

    // When J_c v == 0 (no Baumgarte), bilateral constraint forces do zero work: lambda.(J_c v) = 0
    // and dE/dt = v.tau along the constrained trajectory for Point and Wrench contacts across
    // LocalWorldAligned, Local, and World frames.
    template <class T> void test_contact_forces_do_no_work()
    {
        const Model<T> model = make_all_joints_model<T>();
        const int tip_a = model.frame_index("tip_a");
        const int tip_b = model.frame_index("tip_b");

        const ContactSet<T> point_lwa(
            model, { { tip_a, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        check_contact_no_work_set(model, point_lwa, 801u, "Point/LWA");

        const ContactSet<T> wrench_local(
            model, { { tip_a, ContactKind::Wrench, ReferenceFrame::Local } });
        check_contact_no_work_set(model, wrench_local, 802u, "Wrench/Local");

        const ContactSet<T> wrench_world(
            model, { { tip_b, ContactKind::Wrench, ReferenceFrame::World } });
        check_contact_no_work_set(model, wrench_world, 803u, "Wrench/World");
    }

    // Semi-implicit Euler step: first-order energy drift without damping (double), monotonic
    // energy decay with viscous damping, and monotonic energy decay with pure smooth Coulomb
    // friction.
    template <class T> void test_step_energy_order_and_dissipation()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const Model<T> model = make_all_joints_model<T>();
        Workspace<T> ws(model);
        const std::size_t N = static_cast<std::size_t>(model.nv());
        std::vector<T> q0, v0, unused_tau;
        parity::sample_batch_state(model, 1, 901u, q0, v0, unused_tau);
        const std::vector<T> zero_tau(N, T(0));

        if constexpr (std::is_same_v<T, double>) {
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
        }

        // Viscous damping monotonic decay.
        {
            const Model<T> damped = model.with_damping(std::vector<T>(N, T(1.5)));
            Workspace<T> dws(damped);
            std::vector<T> q = q0, v = v0, qn(q0.size()), vn(N);
            const std::vector<T> start_E { total_energy(damped, dws, q, v) };
            parity::verify_damped_step_decay(1, 50, start_E, Tol::step_mono_tol(),
                Tol::min_step_energy_drop(), "viscous-damped step", [&](int) {
                    articulus::step(damped, dws, q.data(), v.data(), zero_tau.data(), T(1e-3),
                        qn.data(), vn.data());
                    q.swap(qn);
                    v.swap(vn);
                    return std::vector<T> { total_energy(damped, dws, q, v) };
                });
        }

        // Pure smooth Coulomb friction (zero viscous damping) monotonic decay & strict
        // dissipation.
        {
            const Model<T> fric_model
                = model.with_friction(std::vector<T>(N, T(1.2)), std::vector<T>(N, T(0.1)));
            Workspace<T> fws(fric_model);
            std::vector<T> q = q0, v = v0, qn(q0.size()), vn(N);
            const std::vector<T> start_E { total_energy(fric_model, fws, q, v) };
            parity::verify_damped_step_decay(1, 50, start_E, Tol::step_mono_tol(),
                Tol::min_step_energy_drop(), "smooth Coulomb friction step", [&](int) {
                    articulus::step(fric_model, fws, q.data(), v.data(), zero_tau.data(), T(1e-3),
                        qn.data(), vn.data());
                    q.swap(qn);
                    v.swap(vn);
                    return std::vector<T> { total_energy(fric_model, fws, q, v) };
                });
        }
    }

    // Multi-step constrained_step: energy stability & dissipation (viscous + Coulomb friction)
    // and Baumgarte (Kp > 0, Kd > 0) vs unstabilized (Kp = Kd = 0) constraint drift control.
    template <class T> void test_constrained_step_energy_and_drift()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const Model<T> base = make_all_joints_model<T>();
        const int tip_a = base.frame_index("tip_a");
        const std::size_t N = static_cast<std::size_t>(base.nv());

        struct ContactCase
        {
            ContactKind kind;
            ReferenceFrame frame;
            std::string tag;
        };
        const std::vector<ContactCase> cases {
            { ContactKind::Point, ReferenceFrame::LocalWorldAligned, "Point/LWA" },
            { ContactKind::Wrench, ReferenceFrame::Local, "Wrench/Local" },
        };

        for (const ContactCase& spec : cases) {
            const ContactKind kind = spec.kind;
            const ReferenceFrame frame = spec.frame;
            const std::string& tag = spec.tag;
            const ContactSet<T> set(base, { { tip_a, kind, frame } });
            const std::size_t M = static_cast<std::size_t>(set.force_dimension());
            Workspace<T> ws(base);

            std::vector<T> q0, v_raw, unused_tau;
            parity::sample_batch_state(
                base, 1, kind == ContactKind::Point ? 951u : 952u, q0, v_raw, unused_tau);
            const std::vector<T> zero_tau(N, T(0));

            ConstraintSettings<T> unstab;
            unstab.solver = ConstraintSolver::Direct;
            unstab.Kp = T(0);
            unstab.Kd = T(0);

            // Project onto ker(J_c) so the trajectory starts on the velocity constraint manifold.
            std::vector<T> v0(N), imp(M);
            articulus::impulse_dynamics(
                base, ws, set, q0.data(), v_raw.data(), T(0), unstab, v0.data(), imp.data());

            std::vector<articulus::SE3<T>> init_poses;
            const std::vector<T> refs
                = parity::pack_contact_references(base, set, q0, 1, &init_poses);

            // 1) Dissipative rollout (viscous damping + Coulomb friction, Kp = Kd = 0) decays
            // monotonically and strictly dissipates energy.
            {
                const Model<T> diss
                    = base.with_damping(std::vector<T>(N, T(1.5)))
                          .with_friction(std::vector<T>(N, T(0.8)), std::vector<T>(N, T(0.1)));
                Workspace<T> dws(diss);
                std::vector<T> q = q0, v = v0, qn(q0.size()), vn(N), lam(M);
                const std::vector<T> start_E { total_energy(diss, dws, q, v) };
                parity::verify_damped_step_decay(1, 40, start_E, Tol::constrained_step_mono_tol(),
                    Tol::min_step_energy_drop(), "constrained_step damped " + tag, [&](int) {
                        articulus::constrained_step(diss, dws, set, q.data(), v.data(),
                            zero_tau.data(), T(1e-3), unstab, qn.data(), vn.data(), lam.data());
                        q.swap(qn);
                        v.swap(vn);
                        return std::vector<T> { total_energy(diss, dws, q, v) };
                    });
            }

            // 2) Undamped rollout: compare Kp = Kd = 0 vs Baumgarte Kp > 0, Kd > 0 over 160 steps.
            {
                auto rollout = [&](const ConstraintSettings<T>& cfg, const T* ref_ptr) {
                    std::vector<T> q = q0, v = v0, qn(q0.size()), vn(N), lam(M);
                    const double E0 = static_cast<double>(total_energy(base, ws, q, v));
                    double max_E_drift = 0.0;
                    for (int s = 0; s < 160; ++s) {
                        articulus::constrained_step(base, ws, set, q.data(), v.data(),
                            zero_tau.data(), T(2e-3), cfg, qn.data(), vn.data(), lam.data(),
                            ref_ptr);
                        q.swap(qn);
                        v.swap(vn);
                        const double E = static_cast<double>(total_energy(base, ws, q, v));
                        expect(std::isfinite(E), "constrained_step undamped finite energy " + tag);
                        max_E_drift = std::max(max_E_drift, std::abs(E - E0));
                    }
                    const double pose_drift
                        = parity::max_contact_pose_drift(base, set, init_poses, q, 1);
                    return std::pair<double, double> { max_E_drift, pose_drift };
                };

                ConstraintSettings<T> baumgarte = unstab;
                baumgarte.Kp = T(100.0);
                baumgarte.Kd = T(20.0);

                const auto [e_drift_unstab, pose_drift_unstab] = rollout(unstab, nullptr);
                const auto [e_drift_baum, pose_drift_baum] = rollout(baumgarte, refs.data());

                const double max_allowed_E = Tol::is_double ? 0.5 : 1.0;
                expect(e_drift_unstab < max_allowed_E,
                    "constrained_step unstabilized energy drift bounded " + tag);
                expect(e_drift_baum < max_allowed_E,
                    "constrained_step Baumgarte energy drift bounded " + tag);
                expect(pose_drift_baum < pose_drift_unstab,
                    "constrained_step Baumgarte reduces contact pose drift vs unstabilized (" + tag
                        + ": baum=" + std::to_string(pose_drift_baum)
                        + ", unstab=" + std::to_string(pose_drift_unstab) + ")");
                expect(pose_drift_baum < 1e-3,
                    "constrained_step Baumgarte keeps contact pose drift small " + tag);
            }
        }
    }

    // Floating mimic-model physics: power balance, momentum/free-fall, translation invariance,
    // Wrench/Point impacts, and constrained power balance on the mimic-descendant "tool" frame.
    template <class T> void test_mimic_physics()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const Model<T> model = mimic::make_model<T>(/*floating=*/true);
        Workspace<T> ws(model);
        const std::size_t N = static_cast<std::size_t>(model.nv());

        // Power balance.
        {
            std::vector<T> q, v, tau;
            parity::sample_batch_state(model, 1, 1001u, q, v, tau);
            std::vector<T> a(N);
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a.data());
            check_scalar_power_balance(model, ws, q, v, tau, a, "mimic power balance");
        }

        // Momentum conservation at g = 0 and free-fall under gravity.
        {
            const articulus::Vec3<T> g = model.gravity();
            const Model<T> zero_g = model.with_gravity({ T(0), T(0), T(0) });
            Workspace<T> ws0(zero_g);
            std::vector<T> q, v, tau;
            parity::sample_batch_state(model, 1, 1002u, q, v, tau);
            for (int i = 0; i < 6; ++i) {
                tau[static_cast<std::size_t>(i)] = T(0);
            }
            std::vector<T> a0(N), ag(N), h0(6), dh0(6), hg(6), dhg(6);
            articulus::aba(zero_g, ws0, q.data(), v.data(), tau.data(), a0.data());
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), ag.data());
            articulus::centroidal_momentum_time_variation(
                zero_g, ws0, q.data(), v.data(), a0.data(), h0.data(), dh0.data());
            articulus::centroidal_momentum_time_variation(
                model, ws, q.data(), v.data(), ag.data(), hg.data(), dhg.data());

            articulus::Vec3<T> com, v_com, a_com;
            articulus::center_of_mass(
                model, ws, q.data(), v.data(), ag.data(), &com, &v_com, &a_com);
            const std::vector<articulus::Vec3<T>> a_com_vec { a_com };
            parity::verify_momentum_and_free_fall(1, g, articulus::total_mass(model), dh0, dhg,
                Tol::momentum_tol(), "mimic momentum/free-fall", &a_com_vec);
        }

        // World translation invariance.
        check_translation_invariance_on(model, 1003u, "mimic world translation invariance");

        // Wrench/Local and Point/World impacts + contact forces do no work on "tool".
        const int tool = model.frame_index("tool");
        const ContactSet<T> wrench_local(
            model, { { tool, ContactKind::Wrench, ReferenceFrame::Local } });
        check_impact_set(model, wrench_local, 1004u, true, "mimic Wrench/Local impact");
        check_contact_no_work_set(model, wrench_local, 1005u, "mimic Wrench/Local");

        const ContactSet<T> point_world(
            model, { { tool, ContactKind::Point, ReferenceFrame::World } });
        check_impact_set(model, point_world, 1006u, false, "mimic Point/World impact");
    }

    TestCases cases()
    {
        return {
            { "power_balance<double>", test_power_balance<double> },
            { "power_balance<float>", test_power_balance<float> },
            { "power_balance_with_joint_dynamics<double>",
                test_power_balance_with_joint_dynamics<double> },
            { "power_balance_with_joint_dynamics<float>",
                test_power_balance_with_joint_dynamics<float> },
            { "momentum_conservation_zero_gravity<double>",
                test_momentum_conservation_zero_gravity<double> },
            { "momentum_conservation_zero_gravity<float>",
                test_momentum_conservation_zero_gravity<float> },
            { "momentum_rate_and_com_free_fall<double>",
                test_momentum_rate_and_com_free_fall<double> },
            { "momentum_rate_and_com_free_fall<float>",
                test_momentum_rate_and_com_free_fall<float> },
            { "world_rotation_invariance<double>", test_world_rotation_invariance<double> },
            { "world_rotation_invariance<float>", test_world_rotation_invariance<float> },
            { "world_translation_invariance<double>", test_world_translation_invariance<double> },
            { "world_translation_invariance<float>", test_world_translation_invariance<float> },
            { "mass_scaling<double>", test_mass_scaling<double> },
            { "mass_scaling<float>", test_mass_scaling<float> },
            { "impact_energy_bounds<double>", test_impact_energy_bounds<double> },
            { "impact_energy_bounds<float>", test_impact_energy_bounds<float> },
            { "contact_forces_do_no_work<double>", test_contact_forces_do_no_work<double> },
            { "contact_forces_do_no_work<float>", test_contact_forces_do_no_work<float> },
            { "step_energy_order_and_dissipation<double>",
                test_step_energy_order_and_dissipation<double> },
            { "step_energy_order_and_dissipation<float>",
                test_step_energy_order_and_dissipation<float> },
            { "constrained_step_energy_and_drift<double>",
                test_constrained_step_energy_and_drift<double> },
            { "constrained_step_energy_and_drift<float>",
                test_constrained_step_energy_and_drift<float> },
            { "mimic_physics<double>", test_mimic_physics<double> },
            { "mimic_physics<float>", test_mimic_physics<float> },
        };
    }

} // namespace articulus_test::scalar_physics
