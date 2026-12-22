#include <articulus/algorithm/simd/center_of_mass.hpp>
#include <articulus/algorithm/simd/centroidal.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/contacts.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/algorithm/simd/rnea.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/mimic_model.hpp"
#include "../support/parity/physics.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_physics
{

    namespace simd = articulus::simd;
    namespace parity = articulus_test::parity;
    using articulus::ConstraintSettings;
    using articulus::ConstraintSolver;
    using articulus::ContactKind;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus::ReferenceFrame;

    namespace
    {

        constexpr int kBatch = 7;

        template <class T, int Width>
        std::vector<T> batch_energy(const Model<T>& model, simd::Workspace<T, Width>& ws,
            const std::vector<T>& q, const std::vector<T>& v)
        {
            std::vector<T> T_val(kBatch), V_val(kBatch);
            simd::kinetic_energy(model, ws, q.data(), v.data(), T_val.data());
            simd::potential_energy(model, ws, q.data(), V_val.data());
            for (int r = 0; r < kBatch; ++r) {
                T_val[static_cast<std::size_t>(r)] += V_val[static_cast<std::size_t>(r)];
            }
            return T_val;
        }

        template <class T, int Width>
        void check_simd_power_balance(
            const Model<T>& model, unsigned seed, const std::string& label)
        {
            using Tol = parity::PhysicsTolerances<T>;
            simd::Workspace<T, Width> ws(model, kBatch, 2);
            const int nv = model.nv();
            std::vector<T> q, v, tau;
            parity::sample_batch_state(model, kBatch, seed, q, v, tau);
            std::vector<T> a(v.size());
            simd::aba(model, ws, q.data(), v.data(), tau.data(), a.data());

            const T h = Tol::power_fd_step();
            std::vector<T> qp(q.size()), qm(q.size()), vp(v.size()), vm(v.size());
            simd::integrate(model, ws, q.data(), v.data(), h, qp.data());
            simd::integrate(model, ws, q.data(), v.data(), -h, qm.data());
            for (std::size_t i = 0; i < v.size(); ++i) {
                vp[i] = v[i] + h * a[i];
                vm[i] = v[i] - h * a[i];
            }
            const auto Ep = batch_energy(model, ws, qp, vp);
            const auto Em = batch_energy(model, ws, qm, vm);
            parity::verify_power_balance(kBatch, nv, v, tau, Ep, Em, h, Tol::power_rel_tol(), label,
                nullptr, Tol::power_abs_tol());
        }

        template <class T, int Width>
        void check_simd_momentum_and_free_fall(const Model<T>& base, const articulus::Vec3<T>& g,
            unsigned seed, const std::string& label)
        {
            using Tol = parity::PhysicsTolerances<T>;
            const Model<T> zero_g = base.with_gravity({ T(0), T(0), T(0) });
            const Model<T> with_g = base.with_gravity(g);
            simd::Workspace<T, Width> ws0(zero_g, kBatch, 2), wsg(with_g, kBatch, 2);
            const int nv = zero_g.nv();
            const T total_m = articulus::total_mass(with_g);

            std::vector<T> q, v, tau;
            parity::sample_batch_state(zero_g, kBatch, seed, q, v, tau);
            for (int r = 0; r < kBatch; ++r) {
                for (int i = 0; i < 6; ++i) {
                    tau[static_cast<std::size_t>(r) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(i)] = T(0);
                }
            }
            std::vector<T> a0(v.size()), ag(v.size());
            simd::aba(zero_g, ws0, q.data(), v.data(), tau.data(), a0.data());
            simd::aba(with_g, wsg, q.data(), v.data(), tau.data(), ag.data());

            std::vector<T> h0(kBatch * 6), dh0(kBatch * 6), hg(kBatch * 6), dhg(kBatch * 6);
            simd::centroidal_momentum_time_variation(
                zero_g, ws0, q.data(), v.data(), a0.data(), h0.data(), dh0.data());
            simd::centroidal_momentum_time_variation(
                with_g, wsg, q.data(), v.data(), ag.data(), hg.data(), dhg.data());

            std::vector<articulus::Vec3<T>> com(kBatch), vcom(kBatch), acom(kBatch);
            simd::center_of_mass(
                with_g, wsg, q.data(), v.data(), ag.data(), com.data(), vcom.data(), acom.data());

            parity::verify_momentum_and_free_fall(
                kBatch, g, total_m, dh0, dhg, Tol::momentum_tol(), label, &acom);
        }

        template <class T, int Width>
        void check_simd_impact_set(const Model<T>& model, const ContactSet<T>& set, unsigned seed,
            const std::string& label)
        {
            using Tol = parity::PhysicsTolerances<T>;
            simd::Workspace<T, Width> ws(model, kBatch, 2);
            const int nv = model.nv();
            const int mc = set.force_dimension();
            std::vector<T> q, v, unused_tau;
            parity::sample_batch_state(model, kBatch, seed, q, v, unused_tau);

            std::vector<T> Jc(static_cast<std::size_t>(kBatch) * static_cast<std::size_t>(nv)
                * static_cast<std::size_t>(mc));
            simd::contact_jacobian(model, ws, set, q.data(), Jc.data());

            std::vector<T> T_minus(kBatch), T_plus(kBatch);
            simd::kinetic_energy(model, ws, q.data(), v.data(), T_minus.data());

            ConstraintSettings<T> settings;
            settings.solver = ConstraintSolver::Direct;
            for (const T e : { T(0.0), T(0.5), T(1.0) }) {
                std::vector<T> vp(v.size()),
                    imp(static_cast<std::size_t>(kBatch) * static_cast<std::size_t>(mc));
                simd::impulse_dynamics(
                    model, ws, set, q.data(), v.data(), e, settings, vp.data(), imp.data());
                simd::kinetic_energy(model, ws, q.data(), vp.data(), T_plus.data());
                parity::verify_impact_restitution_and_energy(kBatch, nv, mc, e, Jc, v, vp, T_minus,
                    T_plus, Tol::restitution_tol(), Tol::elastic_direct_rel_tol(),
                    Tol::min_impact_dissipation_ratio(),
                    label + " e=" + std::to_string(static_cast<double>(e)), &imp);
            }
        }

    } // namespace

    template <class T, int Width> void test_power_balance()
    {
        const Model<T> model = make_all_joints_model<T>();
        check_simd_power_balance<T, Width>(model, 1101u, "SIMD power balance dE/dt = v.tau");
    }

    template <class T, int Width> void test_momentum_and_free_fall()
    {
        const articulus::Vec3<T> g { T(0.3), T(-0.5), T(-9.81) };
        const Model<T> base = make_all_joints_model<T>();
        check_simd_momentum_and_free_fall<T, Width>(
            base, g, 1102u, "SIMD momentum conservation & free-fall");
    }

    template <class T, int Width> void test_translation_invariance()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const articulus::Vec3<T> g { T(0.4), T(-0.7), T(-9.81) };
        const articulus::Vec3<T> delta { T(1.75), T(-2.3), T(0.9) };
        const Model<T> model = make_all_joints_model<T>().with_gravity(g);
        simd::Workspace<T, Width> ws(model, kBatch, 2);
        const std::size_t nv = static_cast<std::size_t>(model.nv());

        std::vector<T> q, v, a;
        parity::sample_batch_state(model, kBatch, 1104u, q, v, a);
        const std::vector<T> q_shifted
            = parity::shift_floating_base_translation(model, q, kBatch, delta);

        std::vector<T> tau1(v.size()), tau2(v.size()), aba1(v.size()), aba2(v.size());
        std::vector<T> M1(static_cast<std::size_t>(kBatch) * nv * nv),
            M2(static_cast<std::size_t>(kBatch) * nv * nv);
        std::vector<T> T1(kBatch), T2(kBatch), V1(kBatch), V2(kBatch);
        std::vector<T> dV1(v.size()), dV2(v.size());
        std::vector<articulus::Vec3<T>> com1(kBatch), com2(kBatch);

        simd::rnea(model, ws, q.data(), v.data(), a.data(), tau1.data());
        simd::rnea(model, ws, q_shifted.data(), v.data(), a.data(), tau2.data());
        simd::aba(model, ws, q.data(), v.data(), tau1.data(), aba1.data());
        simd::aba(model, ws, q_shifted.data(), v.data(), tau1.data(), aba2.data());
        simd::crba(model, ws, q.data(), M1.data());
        simd::crba(model, ws, q_shifted.data(), M2.data());
        simd::kinetic_energy(model, ws, q.data(), v.data(), T1.data());
        simd::kinetic_energy(model, ws, q_shifted.data(), v.data(), T2.data());
        simd::potential_energy(model, ws, q.data(), V1.data(), dV1.data());
        simd::potential_energy(model, ws, q_shifted.data(), V2.data(), dV2.data());
        simd::center_of_mass(model, ws, q.data(), com1.data());
        simd::center_of_mass(model, ws, q_shifted.data(), com2.data());

        parity::verify_translation_invariance(kBatch, g, articulus::total_mass(model), delta, tau1,
            tau2, aba1, aba2, M1, M2, T1, T2, V1, V2, dV1, dV2, com1, com2,
            Tol::invariance_rel_tol(), "SIMD world translation invariance");
    }

    template <class T, int Width> void test_impact_and_dissipative_steps()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const Model<T> model = make_all_joints_model<T>();
        const int tip_a = model.frame_index("tip_a");
        const int tip_b = model.frame_index("tip_b");
        const int nv = model.nv();
        const std::size_t N = static_cast<std::size_t>(nv);

        const ContactSet<T> point_lwa(
            model, { { tip_a, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        check_simd_impact_set<T, Width>(model, point_lwa, 1103u, "SIMD Point/LWA impact");

        const ContactSet<T> wrench_local_point_world(model,
            { { tip_a, ContactKind::Wrench, ReferenceFrame::Local },
                { tip_b, ContactKind::Point, ReferenceFrame::World } });
        check_simd_impact_set<T, Width>(
            model, wrench_local_point_world, 1105u, "SIMD Wrench/Local+Point/World impact");

        std::vector<T> q, v, unused_tau;
        parity::sample_batch_state(model, kBatch, 1103u, q, v, unused_tau);
        const std::vector<T> zero_tau(v.size(), T(0));

        // Viscous-damped step monotonic decay.
        {
            const Model<T> damped = model.with_damping(std::vector<T>(N, T(1.5)));
            simd::Workspace<T, Width> dws(damped, kBatch, 2);
            std::vector<T> cur_q = q, cur_v = v, qn(q.size()), vn(v.size());
            const std::vector<T> start_E = batch_energy(damped, dws, cur_q, cur_v);
            parity::verify_damped_step_decay(kBatch, 30, start_E, Tol::step_mono_tol(),
                Tol::min_step_energy_drop(), "SIMD viscous-damped step", [&](int) {
                    simd::step(damped, dws, cur_q.data(), cur_v.data(), zero_tau.data(), T(1e-3),
                        qn.data(), vn.data());
                    cur_q.swap(qn);
                    cur_v.swap(vn);
                    return batch_energy(damped, dws, cur_q, cur_v);
                });
        }

        // Pure smooth Coulomb friction step monotonic decay.
        {
            const Model<T> fric
                = model.with_friction(std::vector<T>(N, T(1.2)), std::vector<T>(N, T(0.1)));
            simd::Workspace<T, Width> fws(fric, kBatch, 2);
            std::vector<T> cur_q = q, cur_v = v, qn(q.size()), vn(v.size());
            const std::vector<T> start_E = batch_energy(fric, fws, cur_q, cur_v);
            parity::verify_damped_step_decay(kBatch, 30, start_E, Tol::step_mono_tol(),
                Tol::min_step_energy_drop(), "SIMD smooth Coulomb friction step", [&](int) {
                    simd::step(fric, fws, cur_q.data(), cur_v.data(), zero_tau.data(), T(1e-3),
                        qn.data(), vn.data());
                    cur_q.swap(qn);
                    cur_v.swap(vn);
                    return batch_energy(fric, fws, cur_q, cur_v);
                });
        }

        // Multi-step constrained_step: damped energy decay + Baumgarte vs unstabilized drift.
        {
            const ContactSet<T> wrench_set(
                model, { { tip_a, ContactKind::Wrench, ReferenceFrame::Local } });
            const std::size_t mc = static_cast<std::size_t>(wrench_set.force_dimension());
            simd::Workspace<T, Width> ws(model, kBatch, 2);

            ConstraintSettings<T> unstab;
            unstab.solver = ConstraintSolver::Direct;
            unstab.Kp = T(0);
            unstab.Kd = T(0);

            std::vector<T> v0(v.size()), imp(static_cast<std::size_t>(kBatch) * mc);
            simd::impulse_dynamics(
                model, ws, wrench_set, q.data(), v.data(), T(0), unstab, v0.data(), imp.data());

            std::vector<articulus::SE3<T>> init_poses;
            const std::vector<T> refs
                = parity::pack_contact_references(model, wrench_set, q, kBatch, &init_poses);

            // Damped constrained_step rollout.
            {
                const Model<T> diss
                    = model.with_damping(std::vector<T>(N, T(1.5)))
                          .with_friction(std::vector<T>(N, T(0.8)), std::vector<T>(N, T(0.1)));
                simd::Workspace<T, Width> dws(diss, kBatch, 2);
                std::vector<T> cq = q, cv = v0, qn(q.size()), vn(v.size()),
                               lam(static_cast<std::size_t>(kBatch) * mc);
                const std::vector<T> start_E = batch_energy(diss, dws, cq, cv);
                parity::verify_damped_step_decay(kBatch, 30, start_E,
                    Tol::constrained_step_mono_tol(), Tol::min_step_energy_drop(),
                    "SIMD constrained_step damped Wrench/Local", [&](int) {
                        simd::constrained_step(diss, dws, wrench_set, cq.data(), cv.data(),
                            zero_tau.data(), T(1e-3), unstab, qn.data(), vn.data(), lam.data());
                        cq.swap(qn);
                        cv.swap(vn);
                        return batch_energy(diss, dws, cq, cv);
                    });
            }

            // Undamped Baumgarte vs unstabilized contact drift.
            {
                auto run_drift = [&](const ConstraintSettings<T>& cfg, const T* ref_ptr) {
                    std::vector<T> cq = q, cv = v0, qn(q.size()), vn(v.size()),
                                   lam(static_cast<std::size_t>(kBatch) * mc);
                    for (int s = 0; s < 60; ++s) {
                        simd::constrained_step(model, ws, wrench_set, cq.data(), cv.data(),
                            zero_tau.data(), T(2e-3), cfg, qn.data(), vn.data(), lam.data(),
                            ref_ptr);
                        cq.swap(qn);
                        cv.swap(vn);
                    }
                    return parity::max_contact_pose_drift(
                        model, wrench_set, init_poses, cq, kBatch);
                };
                ConstraintSettings<T> baum = unstab;
                baum.Kp = T(100.0);
                baum.Kd = T(20.0);
                const double drift_unstab = run_drift(unstab, nullptr);
                const double drift_baum = run_drift(baum, refs.data());
                expect(drift_baum < drift_unstab,
                    "SIMD constrained_step Baumgarte reduces contact drift (baum="
                        + std::to_string(drift_baum) + ", unstab=" + std::to_string(drift_unstab)
                        + ")");
                expect(drift_baum < 1e-3, "SIMD constrained_step Baumgarte drift remains small");
            }
        }
    }

    template <class T, int Width> void test_mimic_physics()
    {
        const Model<T> model = mimic::make_model<T>(/*floating=*/true);
        check_simd_power_balance<T, Width>(model, 1110u, "SIMD mimic power balance");
        check_simd_momentum_and_free_fall<T, Width>(
            model, model.gravity(), 1111u, "SIMD mimic momentum & free-fall");

        const int tool = model.frame_index("tool");
        const ContactSet<T> wrench_local(
            model, { { tool, ContactKind::Wrench, ReferenceFrame::Local } });
        check_simd_impact_set<T, Width>(model, wrench_local, 1112u, "SIMD mimic Wrench/Local");
    }

    TestCases cases()
    {
        constexpr int Wd = articulus::simd::native_width_v<double>;
        constexpr int Wf = articulus::simd::native_width_v<float>;
        return {
            { "power_balance<double, native>", [] { test_power_balance<double, Wd>(); } },
            { "power_balance<float, native>", [] { test_power_balance<float, Wf>(); } },
            { "momentum_and_free_fall<double, native>",
                [] { test_momentum_and_free_fall<double, Wd>(); } },
            { "momentum_and_free_fall<float, native>",
                [] { test_momentum_and_free_fall<float, Wf>(); } },
            { "translation_invariance<double, native>",
                [] { test_translation_invariance<double, Wd>(); } },
            { "translation_invariance<float, native>",
                [] { test_translation_invariance<float, Wf>(); } },
            { "impact_and_dissipative_steps<double, native>",
                [] { test_impact_and_dissipative_steps<double, Wd>(); } },
            { "impact_and_dissipative_steps<float, native>",
                [] { test_impact_and_dissipative_steps<float, Wf>(); } },
            { "mimic_physics<double, native>", [] { test_mimic_physics<double, Wd>(); } },
            { "mimic_physics<float, native>", [] { test_mimic_physics<float, Wf>(); } },
        };
    }

} // namespace articulus_test::simd_physics
