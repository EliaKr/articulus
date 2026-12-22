#include <articulus/algorithm/simd/centroidal.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_physics
{

    namespace simd = articulus::simd;
    using articulus::ConstraintSettings;
    using articulus::ConstraintSolver;
    using articulus::ContactKind;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus::ReferenceFrame;

    namespace
    {

        constexpr int kBatch = 7;

        void random_batch(const Model<double>& model, unsigned seed, std::vector<double>& q,
            std::vector<double>& v, std::vector<double>& tau)
        {
            const int nq = model.nq(), nv = model.nv();
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> dist(-0.8, 0.8);
            q.resize(static_cast<std::size_t>(kBatch) * nq);
            v.resize(static_cast<std::size_t>(kBatch) * nv);
            tau.resize(static_cast<std::size_t>(kBatch) * nv);
            for (int r = 0; r < kBatch; ++r) {
                articulus::random_configuration(model, rng, q.data() + r * nq);
            }
            for (std::size_t i = 0; i < v.size(); ++i) {
                v[i] = dist(rng);
                tau[i] = dist(rng);
            }
        }

        template <int Width>
        std::vector<double> batch_energy(const Model<double>& model,
            simd::Workspace<double, Width>& ws, const std::vector<double>& q,
            const std::vector<double>& v)
        {
            std::vector<double> T(kBatch), V(kBatch);
            simd::kinetic_energy(model, ws, q.data(), v.data(), T.data());
            simd::potential_energy(model, ws, q.data(), V.data());
            for (int r = 0; r < kBatch; ++r) {
                T[r] += V[r];
            }
            return T;
        }

    } // namespace

    template <int Width> void test_power_balance()
    {
        const Model<double> model = make_all_joints_model<double>();
        simd::Workspace<double, Width> ws(model, kBatch, 2);
        const int nv = model.nv();
        std::vector<double> q, v, tau;
        random_batch(model, 1101u, q, v, tau);
        std::vector<double> a(v.size());
        simd::aba(model, ws, q.data(), v.data(), tau.data(), a.data());

        const double h = 1e-6;
        std::vector<double> qp(q.size()), qm(q.size()), vp(v.size()), vm(v.size());
        simd::integrate(model, ws, q.data(), v.data(), h, qp.data());
        simd::integrate(model, ws, q.data(), v.data(), -h, qm.data());
        for (std::size_t i = 0; i < v.size(); ++i) {
            vp[i] = v[i] + h * a[i];
            vm[i] = v[i] - h * a[i];
        }
        const auto Ep = batch_energy(model, ws, qp, vp);
        const auto Em = batch_energy(model, ws, qm, vm);
        for (int r = 0; r < kBatch; ++r) {
            double power = 0.0;
            for (int i = 0; i < nv; ++i) {
                power += v[r * nv + i] * tau[r * nv + i];
            }
            const double dE_dt = (Ep[r] - Em[r]) / (2.0 * h);
            expect_near(dE_dt, power, 1e-6 * std::max(1.0, std::abs(power)),
                "SIMD power balance dE/dt = v.tau");
        }
    }

    template <int Width> void test_momentum_and_free_fall()
    {
        const articulus::Vec3<double> g { 0.3, -0.5, -9.81 };
        const Model<double> zero_g
            = make_all_joints_model<double>().with_gravity({ 0.0, 0.0, 0.0 });
        const Model<double> with_g = make_all_joints_model<double>().with_gravity(g);
        simd::Workspace<double, Width> ws0(zero_g, kBatch, 2), wsg(with_g, kBatch, 2);
        const int nv = zero_g.nv();
        const double total_m = articulus::total_mass(with_g);

        std::vector<double> q, v, tau;
        random_batch(zero_g, 1102u, q, v, tau);
        for (int r = 0; r < kBatch; ++r) {
            for (int i = 0; i < 6; ++i) {
                tau[r * nv + i] = 0.0;
            }
        }
        std::vector<double> a0(v.size()), ag(v.size());
        simd::aba(zero_g, ws0, q.data(), v.data(), tau.data(), a0.data());
        simd::aba(with_g, wsg, q.data(), v.data(), tau.data(), ag.data());

        std::vector<double> h0(kBatch * 6), dh0(kBatch * 6), hg(kBatch * 6), dhg(kBatch * 6);
        simd::centroidal_momentum_time_variation(
            zero_g, ws0, q.data(), v.data(), a0.data(), h0.data(), dh0.data());
        simd::centroidal_momentum_time_variation(
            with_g, wsg, q.data(), v.data(), ag.data(), hg.data(), dhg.data());

        for (int r = 0; r < kBatch; ++r) {
            for (int k = 0; k < 6; ++k) {
                expect_near(dh0[r * 6 + k], 0.0, 1e-12, "SIMD zero-g momentum conservation");
            }
            expect_near(dhg[r * 6 + 0], 0.0, 1e-12, "SIMD gravity angular momentum rate x");
            expect_near(dhg[r * 6 + 1], 0.0, 1e-12, "SIMD gravity angular momentum rate y");
            expect_near(dhg[r * 6 + 2], 0.0, 1e-12, "SIMD gravity angular momentum rate z");
            expect_near(
                dhg[r * 6 + 3], total_m * g.x, 1e-12, "SIMD gravity linear momentum rate x");
            expect_near(
                dhg[r * 6 + 4], total_m * g.y, 1e-12, "SIMD gravity linear momentum rate y");
            expect_near(
                dhg[r * 6 + 5], total_m * g.z, 1e-12, "SIMD gravity linear momentum rate z");
        }
    }

    template <int Width> void test_impact_energy_and_damped_step()
    {
        const Model<double> model = make_all_joints_model<double>();
        const int tip_a = model.frame_index("tip_a");
        const ContactSet<double> set(
            model, { { tip_a, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        simd::Workspace<double, Width> ws(model, kBatch, 2);
        const int nv = model.nv(), mc = set.force_dimension();
        std::vector<double> q, v, unused_tau;
        random_batch(model, 1103u, q, v, unused_tau);

        std::vector<double> T_minus(kBatch), T_plus(kBatch);
        simd::kinetic_energy(model, ws, q.data(), v.data(), T_minus.data());
        ConstraintSettings<double> settings;
        settings.solver = ConstraintSolver::Direct;
        for (const double e : { 0.0, 0.5, 1.0 }) {
            std::vector<double> vp(v.size()), imp(static_cast<std::size_t>(kBatch) * mc);
            simd::impulse_dynamics(
                model, ws, set, q.data(), v.data(), e, settings, vp.data(), imp.data());
            simd::kinetic_energy(model, ws, q.data(), vp.data(), T_plus.data());
            for (int r = 0; r < kBatch; ++r) {
                if (e < 1.0) {
                    expect(T_plus[r] <= T_minus[r] + 1e-12, "SIMD inelastic impact energy bound");
                } else {
                    expect_near(T_plus[r], T_minus[r], 1e-8 * std::max(1.0, T_minus[r]),
                        "SIMD elastic impact conserves kinetic energy");
                }
            }
        }

        // Damped step monotonic decay.
        const Model<double> damped
            = model.with_damping(std::vector<double>(static_cast<std::size_t>(nv), 1.5));
        simd::Workspace<double, Width> dws(damped, kBatch, 2);
        const std::vector<double> zero_tau(v.size(), 0.0);
        std::vector<double> cur_q = q, cur_v = v, qn(q.size()), vn(v.size());
        std::vector<double> prev_E = batch_energy(damped, dws, cur_q, cur_v);
        const std::vector<double> start_E = prev_E;
        for (int s = 0; s < 30; ++s) {
            simd::step(damped, dws, cur_q.data(), cur_v.data(), zero_tau.data(), 1e-3, qn.data(),
                vn.data());
            cur_q.swap(qn);
            cur_v.swap(vn);
            const auto E = batch_energy(damped, dws, cur_q, cur_v);
            for (int r = 0; r < kBatch; ++r) {
                expect(
                    E[r] <= prev_E[r] + 1e-12, "SIMD damped step energy decreases monotonically");
            }
            prev_E = E;
        }
        for (int r = 0; r < kBatch; ++r) {
            expect(prev_E[r] < start_E[r], "SIMD damped step dissipates energy");
        }
    }

    TestCases cases()
    {
        constexpr int W = articulus::simd::native_width_v<double>;
        return {
            { "power_balance<double, native>", [] { test_power_balance<W>(); } },
            { "momentum_and_free_fall<double, native>", [] { test_momentum_and_free_fall<W>(); } },
            { "impact_energy_and_damped_step<double, native>",
                [] { test_impact_energy_and_damped_step<W>(); } },
        };
    }

} // namespace articulus_test::simd_physics
