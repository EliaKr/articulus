#include <articulus/cuda.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/test_runner.hpp"

namespace
{

    namespace cu = articulus::cuda;
    using articulus::ConstraintSettings;
    using articulus::ConstraintSolver;
    using articulus::ContactKind;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus_test::DeviceArray;
    using articulus_test::expect;
    using articulus_test::expect_near;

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

    std::vector<double> cuda_energy(const cu::DeviceModel<double>& device, cu::Batch<double>& batch,
        const Model<double>& model, const std::vector<double>& q, const std::vector<double>& v)
    {
        articulus::BatchState<double> state(model, kBatch);
        state.q = q;
        state.v = v;
        batch.upload_state(state);
        DeviceArray<double> d_T(kBatch), d_V(kBatch);
        cu::kinetic_energy(device, batch, d_T.data, false);
        cu::potential_energy(device, batch, d_V.data, false);
        const auto T = d_T.download();
        const auto V = d_V.download();
        std::vector<double> E(kBatch);
        for (int r = 0; r < kBatch; ++r) {
            E[r] = T[r] + V[r];
        }
        return E;
    }

    void test_cuda_power_balance()
    {
        const Model<double> model = articulus_test::make_all_joints_model<double>();
        cu::DeviceModel<double> device(model);
        cu::Batch<double> batch(device, kBatch);
        const int nq = model.nq(), nv = model.nv();

        std::vector<double> q, v, tau;
        random_batch(model, 1201u, q, v, tau);
        articulus::BatchState<double> state(model, kBatch);
        state.q = q;
        state.v = v;
        state.tau = tau;
        batch.upload_state(state);
        batch.upload_tau(state);
        cu::aba(device, batch);
        batch.download_accelerations(state);
        const auto& a = state.a;

        const double h = 1e-6;
        std::vector<double> qp(q.size()), qm(q.size()), vp(v.size()), vm(v.size());
        for (int r = 0; r < kBatch; ++r) {
            articulus::integrate(
                model, q.data() + r * nq, v.data() + r * nv, h, qp.data() + r * nq);
            articulus::integrate(
                model, q.data() + r * nq, v.data() + r * nv, -h, qm.data() + r * nq);
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
            vp[i] = v[i] + h * a[i];
            vm[i] = v[i] - h * a[i];
        }
        const auto Ep = cuda_energy(device, batch, model, qp, vp);
        const auto Em = cuda_energy(device, batch, model, qm, vm);
        for (int r = 0; r < kBatch; ++r) {
            double power = 0.0;
            for (int i = 0; i < nv; ++i) {
                power += v[r * nv + i] * tau[r * nv + i];
            }
            const double dE_dt = (Ep[r] - Em[r]) / (2.0 * h);
            expect_near(dE_dt, power, 1e-6 * std::max(1.0, std::abs(power)),
                "CUDA power balance dE/dt = v.tau");
        }
    }

    void test_cuda_momentum_and_free_fall()
    {
        const articulus::Vec3<double> g { 0.3, -0.5, -9.81 };
        const Model<double> zero_g
            = articulus_test::make_all_joints_model<double>().with_gravity({ 0.0, 0.0, 0.0 });
        const Model<double> with_g
            = articulus_test::make_all_joints_model<double>().with_gravity(g);
        const int nv = zero_g.nv();
        const double total_m = articulus::total_mass(with_g);

        std::vector<double> q, v, tau;
        random_batch(zero_g, 1202u, q, v, tau);
        for (int r = 0; r < kBatch; ++r) {
            for (int i = 0; i < 6; ++i) {
                tau[r * nv + i] = 0.0;
            }
        }

        auto run_case = [&](const Model<double>& m) {
            cu::DeviceModel<double> dev(m);
            cu::Batch<double> bat(dev, kBatch);
            articulus::BatchState<double> st(m, kBatch);
            st.q = q;
            st.v = v;
            st.tau = tau;
            bat.upload_state(st);
            bat.upload_tau(st);
            cu::aba(dev, bat);
            bat.download_accelerations(st);
            bat.upload_state(st);
            DeviceArray<double> d_h(kBatch * 6), d_dh(kBatch * 6);
            cu::centroidal_momentum_time_variation(dev, bat, d_h.data, d_dh.data);
            return d_dh.download();
        };

        const auto dh0 = run_case(zero_g);
        const auto dhg = run_case(with_g);
        for (int r = 0; r < kBatch; ++r) {
            for (int k = 0; k < 6; ++k) {
                expect_near(dh0[r * 6 + k], 0.0, 1e-12, "CUDA zero-g momentum conservation");
            }
            expect_near(dhg[r * 6 + 0], 0.0, 1e-12, "CUDA gravity angular momentum rate x");
            expect_near(dhg[r * 6 + 1], 0.0, 1e-12, "CUDA gravity angular momentum rate y");
            expect_near(dhg[r * 6 + 2], 0.0, 1e-12, "CUDA gravity angular momentum rate z");
            expect_near(
                dhg[r * 6 + 3], total_m * g.x, 1e-12, "CUDA gravity linear momentum rate x");
            expect_near(
                dhg[r * 6 + 4], total_m * g.y, 1e-12, "CUDA gravity linear momentum rate y");
            expect_near(
                dhg[r * 6 + 5], total_m * g.z, 1e-12, "CUDA gravity linear momentum rate z");
        }
    }

    void test_cuda_impact_energy_and_damped_step()
    {
        const Model<double> model = articulus_test::make_all_joints_model<double>();
        const int tip_a = model.frame_index("tip_a");
        const ContactSet<double> set(
            model, { { tip_a, ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned } });
        const int nv = model.nv(), mc = set.force_dimension();
        std::vector<double> q, v, unused_tau;
        random_batch(model, 1203u, q, v, unused_tau);

        cu::DeviceModel<double> device(model);
        cu::Batch<double> batch(device, kBatch);
        articulus::BatchState<double> state(model, kBatch);
        state.q = q;
        state.v = v;
        batch.upload_state(state);
        DeviceArray<double> d_Tm(kBatch), d_Tp(kBatch);
        cu::kinetic_energy(device, batch, d_Tm.data, false);
        const auto T_minus = d_Tm.download();

        batch.upload_contacts(set);
        ConstraintSettings<double> settings;
        settings.solver = ConstraintSolver::Direct;
        for (const double e : { 0.0, 0.5, 1.0 }) {
            batch.upload_state(state);
            DeviceArray<double> d_vp(v.size()), d_imp(static_cast<std::size_t>(kBatch) * mc);
            cu::impulse_dynamics(device, batch, e, settings, d_vp.data, d_imp.data);
            articulus::BatchState<double> st_p(model, kBatch);
            st_p.q = q;
            st_p.v = d_vp.download();
            batch.upload_state(st_p);
            cu::kinetic_energy(device, batch, d_Tp.data, false);
            const auto T_plus = d_Tp.download();
            for (int r = 0; r < kBatch; ++r) {
                if (e < 1.0) {
                    expect(T_plus[r] <= T_minus[r] + 1e-12, "CUDA inelastic impact energy bound");
                } else {
                    expect_near(T_plus[r], T_minus[r], 1e-8 * std::max(1.0, T_minus[r]),
                        "CUDA elastic impact conserves kinetic energy");
                }
            }
        }
        batch.clear_contacts();

        // Damped step monotonic decay.
        const Model<double> damped
            = model.with_damping(std::vector<double>(static_cast<std::size_t>(nv), 1.5));
        cu::DeviceModel<double> ddev(damped);
        cu::Batch<double> dbat(ddev, kBatch);
        std::vector<double> cur_q = q, cur_v = v;
        const std::vector<double> zero_tau(v.size(), 0.0);
        std::vector<double> prev_E = cuda_energy(ddev, dbat, damped, cur_q, cur_v);
        const std::vector<double> start_E = prev_E;
        DeviceArray<double> d_qn(q.size()), d_vn(v.size());
        for (int s = 0; s < 30; ++s) {
            articulus::BatchState<double> st(damped, kBatch);
            st.q = cur_q;
            st.v = cur_v;
            st.tau = zero_tau;
            dbat.upload_state(st);
            dbat.upload_tau(st);
            cu::step(ddev, dbat, 1e-3, d_qn.data, d_vn.data);
            cur_q = d_qn.download();
            cur_v = d_vn.download();
            const auto E = cuda_energy(ddev, dbat, damped, cur_q, cur_v);
            for (int r = 0; r < kBatch; ++r) {
                expect(
                    E[r] <= prev_E[r] + 1e-12, "CUDA damped step energy decreases monotonically");
            }
            prev_E = E;
        }
        for (int r = 0; r < kBatch; ++r) {
            expect(prev_E[r] < start_E[r], "CUDA damped step dissipates energy");
        }
    }

} // namespace

articulus_test::TestCases cuda_physics_cases()
{
    return {
        { "power_balance<double>", test_cuda_power_balance },
        { "momentum_and_free_fall<double>", test_cuda_momentum_and_free_fall },
        { "impact_energy_and_damped_step<double>", test_cuda_impact_energy_and_damped_step },
    };
}
