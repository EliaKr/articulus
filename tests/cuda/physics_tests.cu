#include <articulus/cuda.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/mimic_model.hpp"
#include "../support/parity/physics.hpp"
#include "../support/test_runner.hpp"

namespace
{

    namespace cu = articulus::cuda;
    namespace parity = articulus_test::parity;
    using articulus::ConstraintSettings;
    using articulus::ConstraintSolver;
    using articulus::ContactKind;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus::ReferenceFrame;
    using articulus_test::DeviceArray;
    using articulus_test::expect;

    constexpr int kBatch = 7;

    template <class T> std::vector<articulus::Vec3<T>> unpack_vec3s(const std::vector<T>& flat)
    {
        std::vector<articulus::Vec3<T>> out(static_cast<std::size_t>(kBatch));
        for (int r = 0; r < kBatch; ++r) {
            const auto off = static_cast<std::size_t>(r) * 3u;
            out[static_cast<std::size_t>(r)] = { flat[off + 0], flat[off + 1], flat[off + 2] };
        }
        return out;
    }

    template <class T>
    std::vector<T> cuda_energy(const cu::DeviceModel<T>& device, cu::Batch<T>& batch,
        const Model<T>& model, const std::vector<T>& q, const std::vector<T>& v)
    {
        articulus::BatchState<T> state(model, kBatch);
        state.q = q;
        state.v = v;
        batch.upload_state(state);
        DeviceArray<T> d_T(kBatch), d_V(kBatch);
        cu::kinetic_energy(device, batch, d_T.data, false);
        cu::potential_energy(device, batch, d_V.data, false);
        const auto T_val = d_T.download();
        const auto V_val = d_V.download();
        std::vector<T> E(kBatch);
        for (int r = 0; r < kBatch; ++r) {
            const auto rr = static_cast<std::size_t>(r);
            E[rr] = T_val[rr] + V_val[rr];
        }
        return E;
    }

    template <class T>
    void check_cuda_power_balance(const Model<T>& model, unsigned seed, const std::string& label)
    {
        using Tol = parity::PhysicsTolerances<T>;
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, kBatch);
        const int nv = model.nv();

        std::vector<T> q, v, tau;
        parity::sample_batch_state(model, kBatch, seed, q, v, tau);
        articulus::BatchState<T> state(model, kBatch);
        state.q = q;
        state.v = v;
        state.tau = tau;
        batch.upload_state(state);
        batch.upload_tau(state);
        cu::aba(device, batch);
        batch.download_accelerations(state);
        const auto& a = state.a;

        const T h = Tol::power_fd_step();
        DeviceArray<T> d_qp(q.size()), d_qm(q.size());
        cu::integrate(device, batch, batch.q_data(), batch.v_data(), h, d_qp.data);
        cu::integrate(device, batch, batch.q_data(), batch.v_data(), -h, d_qm.data);
        const auto qp = d_qp.download();
        const auto qm = d_qm.download();

        std::vector<T> vp(v.size()), vm(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
            vp[i] = v[i] + h * a[i];
            vm[i] = v[i] - h * a[i];
        }
        const auto Ep = cuda_energy(device, batch, model, qp, vp);
        const auto Em = cuda_energy(device, batch, model, qm, vm);
        parity::verify_power_balance(kBatch, nv, v, tau, Ep, Em, h, Tol::power_rel_tol(), label,
            nullptr, Tol::power_abs_tol());
    }

    template <class T>
    void check_cuda_momentum_and_free_fall(
        const Model<T>& base, const articulus::Vec3<T>& g, unsigned seed, const std::string& label)
    {
        using Tol = parity::PhysicsTolerances<T>;
        const Model<T> zero_g = base.with_gravity({ T(0), T(0), T(0) });
        const Model<T> with_g = base.with_gravity(g);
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

        auto run_case = [&](const Model<T>& m, std::vector<articulus::Vec3<T>>* acom_out) {
            cu::DeviceModel<T> dev(m);
            cu::Batch<T> bat(dev, kBatch);
            articulus::BatchState<T> st(m, kBatch);
            st.q = q;
            st.v = v;
            st.tau = tau;
            bat.upload_state(st);
            bat.upload_tau(st);
            cu::aba(dev, bat);
            bat.download_accelerations(st);
            bat.upload_state(st);
            DeviceArray<T> d_h(kBatch * 6), d_dh(kBatch * 6);
            cu::centroidal_momentum_time_variation(dev, bat, d_h.data, d_dh.data);
            if (acom_out != nullptr) {
                cu::center_of_mass_acceleration(dev, bat);
                std::vector<T> flat_acom;
                bat.download_center_of_mass_acceleration(flat_acom);
                *acom_out = unpack_vec3s(flat_acom);
            }
            return d_dh.download();
        };

        std::vector<articulus::Vec3<T>> acom;
        const auto dh0 = run_case(zero_g, nullptr);
        const auto dhg = run_case(with_g, &acom);
        parity::verify_momentum_and_free_fall(
            kBatch, g, total_m, dh0, dhg, Tol::momentum_tol(), label, &acom);
    }

    template <class T>
    void check_cuda_impact_set(
        const Model<T>& model, const ContactSet<T>& set, unsigned seed, const std::string& label)
    {
        using Tol = parity::PhysicsTolerances<T>;
        const int nv = model.nv();
        const int mc = set.force_dimension();
        std::vector<T> q, v, unused_tau;
        parity::sample_batch_state(model, kBatch, seed, q, v, unused_tau);

        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, kBatch);
        articulus::BatchState<T> state(model, kBatch);
        state.q = q;
        state.v = v;
        batch.upload_state(state);

        DeviceArray<T> d_Tm(kBatch), d_Tp(kBatch);
        cu::kinetic_energy(device, batch, d_Tm.data, false);
        const auto T_minus = d_Tm.download();

        batch.upload_contacts(set);
        DeviceArray<T> d_Jc(static_cast<std::size_t>(kBatch) * static_cast<std::size_t>(nv)
            * static_cast<std::size_t>(mc));
        cu::contact_jacobian(device, batch, d_Jc.data);
        const auto Jc = d_Jc.download();

        ConstraintSettings<T> settings;
        settings.solver = ConstraintSolver::Direct;
        for (const T e : { T(0.0), T(0.5), T(1.0) }) {
            batch.upload_state(state);
            DeviceArray<T> d_vp(v.size()),
                d_imp(static_cast<std::size_t>(kBatch) * static_cast<std::size_t>(mc));
            cu::impulse_dynamics(device, batch, e, settings, d_vp.data, d_imp.data);
            const auto vp = d_vp.download();
            const auto imp = d_imp.download();

            articulus::BatchState<T> st_p(model, kBatch);
            st_p.q = q;
            st_p.v = vp;
            batch.upload_state(st_p);
            cu::kinetic_energy(device, batch, d_Tp.data, false);
            const auto T_plus = d_Tp.download();

            parity::verify_impact_restitution_and_energy(kBatch, nv, mc, e, Jc, v, vp, T_minus,
                T_plus, Tol::restitution_tol(), Tol::elastic_direct_rel_tol(),
                Tol::min_impact_dissipation_ratio(),
                label + " e=" + std::to_string(static_cast<double>(e)), &imp);
        }
        batch.clear_contacts();
    }

    template <class T> void test_cuda_power_balance()
    {
        const Model<T> model = articulus_test::make_all_joints_model<T>();
        check_cuda_power_balance(model, 1201u, "CUDA power balance dE/dt = v.tau");
    }

    template <class T> void test_cuda_momentum_and_free_fall()
    {
        const articulus::Vec3<T> g { T(0.3), T(-0.5), T(-9.81) };
        const Model<T> base = articulus_test::make_all_joints_model<T>();
        check_cuda_momentum_and_free_fall(base, g, 1202u, "CUDA momentum conservation & free-fall");
    }

    template <class T> void test_cuda_translation_invariance()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const articulus::Vec3<T> g { T(0.4), T(-0.7), T(-9.81) };
        const articulus::Vec3<T> delta { T(1.75), T(-2.3), T(0.9) };
        const Model<T> model = articulus_test::make_all_joints_model<T>().with_gravity(g);

        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, kBatch);

        std::vector<T> q, v, a;
        parity::sample_batch_state(model, kBatch, 1204u, q, v, a);
        const std::vector<T> q_shifted
            = parity::shift_floating_base_translation(model, q, kBatch, delta);

        struct Eval
        {
            std::vector<T> tau, aba, M, T_val, V_val, dV;
            std::vector<articulus::Vec3<T>> com;
        };

        auto evaluate = [&](const std::vector<T>& q_in, const std::vector<T>* aba_tau) -> Eval {
            Eval out;
            articulus::BatchState<T> st(model, kBatch);
            st.q = q_in;
            st.v = v;
            st.a = a;
            batch.upload_state(st);
            cu::rnea(device, batch);
            batch.download_tau(st);
            out.tau = st.tau;

            st.tau = aba_tau != nullptr ? *aba_tau : out.tau;
            batch.upload_state(st);
            batch.upload_tau(st);
            cu::aba(device, batch);
            batch.download_accelerations(st);
            out.aba = st.a;

            batch.upload_state(st);
            cu::crba(device, batch);
            batch.download_mass_matrix(out.M);

            DeviceArray<T> d_T(kBatch), d_V(kBatch);
            cu::kinetic_energy(device, batch, d_T.data, false);
            cu::potential_energy(device, batch, d_V.data, false);
            out.T_val = d_T.download();
            out.V_val = d_V.download();

            cu::generalized_gravity(device, batch);
            out.dV.resize(v.size());
            batch.download_tau(out.dV.data());

            cu::center_of_mass(device, batch);
            std::vector<T> flat_com;
            batch.download_center_of_mass(flat_com);
            out.com = unpack_vec3s(flat_com);
            return out;
        };

        const Eval e1 = evaluate(q, nullptr);
        const Eval e2 = evaluate(q_shifted, &e1.tau);

        parity::verify_translation_invariance(kBatch, g, articulus::total_mass(model), delta,
            e1.tau, e2.tau, e1.aba, e2.aba, e1.M, e2.M, e1.T_val, e2.T_val, e1.V_val, e2.V_val,
            e1.dV, e2.dV, e1.com, e2.com, Tol::invariance_rel_tol(),
            "CUDA world translation invariance");
    }

    template <class T> void test_cuda_impact_and_dissipative_steps()
    {
        using Tol = parity::PhysicsTolerances<T>;
        const Model<T> model = articulus_test::make_all_joints_model<T>();
        const int tip_a = model.frame_index("tip_a");
        const int tip_b = model.frame_index("tip_b");
        const int nv = model.nv();
        const std::size_t N = static_cast<std::size_t>(nv);

        const ContactSet<T> point_lwa(
            model, { { tip_a, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        check_cuda_impact_set(model, point_lwa, 1203u, "CUDA Point/LWA impact");

        const ContactSet<T> wrench_local_point_world(model,
            { { tip_a, ContactKind::Wrench, ReferenceFrame::Local },
                { tip_b, ContactKind::Point, ReferenceFrame::World } });
        check_cuda_impact_set(
            model, wrench_local_point_world, 1205u, "CUDA Wrench/Local+Point/World impact");

        std::vector<T> q, v, unused_tau;
        parity::sample_batch_state(model, kBatch, 1203u, q, v, unused_tau);
        const std::vector<T> zero_tau(v.size(), T(0));

        auto run_dissipative_step = [&](const Model<T>& diss_model, const std::string& label) {
            cu::DeviceModel<T> ddev(diss_model);
            cu::Batch<T> dbat(ddev, kBatch);
            std::vector<T> cur_q = q, cur_v = v;
            const std::vector<T> start_E = cuda_energy(ddev, dbat, diss_model, cur_q, cur_v);
            DeviceArray<T> d_qn(q.size()), d_vn(v.size());
            parity::verify_damped_step_decay(kBatch, 30, start_E, Tol::step_mono_tol(),
                Tol::min_step_energy_drop(), label, [&](int) {
                    articulus::BatchState<T> st(diss_model, kBatch);
                    st.q = cur_q;
                    st.v = cur_v;
                    st.tau = zero_tau;
                    dbat.upload_state(st);
                    dbat.upload_tau(st);
                    cu::step(ddev, dbat, T(1e-3), d_qn.data, d_vn.data);
                    cur_q = d_qn.download();
                    cur_v = d_vn.download();
                    return cuda_energy(ddev, dbat, diss_model, cur_q, cur_v);
                });
        };

        // Viscous-damped step monotonic decay.
        run_dissipative_step(
            model.with_damping(std::vector<T>(N, T(1.5))), "CUDA viscous-damped step");

        // Pure smooth Coulomb friction step monotonic decay.
        run_dissipative_step(
            model.with_friction(std::vector<T>(N, T(1.2)), std::vector<T>(N, T(0.1))),
            "CUDA smooth Coulomb friction step");

        // Multi-step constrained_step: damped energy decay + Baumgarte vs unstabilized drift.
        {
            const ContactSet<T> wrench_set(
                model, { { tip_a, ContactKind::Wrench, ReferenceFrame::Local } });
            const std::size_t mc = static_cast<std::size_t>(wrench_set.force_dimension());

            ConstraintSettings<T> unstab;
            unstab.solver = ConstraintSolver::Direct;
            unstab.Kp = T(0);
            unstab.Kd = T(0);

            // Project onto ker(J_c) via CUDA impulse_dynamics.
            cu::DeviceModel<T> dev(model);
            cu::Batch<T> bat(dev, kBatch);
            articulus::BatchState<T> st0(model, kBatch);
            st0.q = q;
            st0.v = v;
            bat.upload_state(st0);
            bat.upload_contacts(wrench_set);
            DeviceArray<T> d_v0(v.size()), d_imp(static_cast<std::size_t>(kBatch) * mc);
            cu::impulse_dynamics(dev, bat, T(0), unstab, d_v0.data, d_imp.data);
            const std::vector<T> v0 = d_v0.download();

            std::vector<articulus::SE3<T>> init_poses;
            const std::vector<T> refs
                = parity::pack_contact_references(model, wrench_set, q, kBatch, &init_poses);
            DeviceArray<T> d_refs(refs);

            // Damped constrained_step rollout.
            {
                const Model<T> diss
                    = model.with_damping(std::vector<T>(N, T(1.5)))
                          .with_friction(std::vector<T>(N, T(0.8)), std::vector<T>(N, T(0.1)));
                cu::DeviceModel<T> ddev(diss);
                cu::Batch<T> dbat(ddev, kBatch);
                dbat.upload_contacts(wrench_set);
                std::vector<T> cq = q, cv = v0;
                const std::vector<T> start_E = cuda_energy(ddev, dbat, diss, cq, cv);
                DeviceArray<T> d_qn(q.size()), d_vn(v.size()),
                    d_lam(static_cast<std::size_t>(kBatch) * mc);
                parity::verify_damped_step_decay(kBatch, 30, start_E,
                    Tol::constrained_step_mono_tol(), Tol::min_step_energy_drop(),
                    "CUDA constrained_step damped Wrench/Local", [&](int) {
                        articulus::BatchState<T> st(diss, kBatch);
                        st.q = cq;
                        st.v = cv;
                        st.tau = zero_tau;
                        dbat.upload_state(st);
                        dbat.upload_tau(st);
                        cu::constrained_step(
                            ddev, dbat, unstab, T(1e-3), d_qn.data, d_vn.data, d_lam.data);
                        cq = d_qn.download();
                        cv = d_vn.download();
                        return cuda_energy(ddev, dbat, diss, cq, cv);
                    });
            }

            // Undamped Baumgarte vs unstabilized contact drift.
            {
                auto run_drift = [&](const ConstraintSettings<T>& cfg, const T* ref_dev_ptr) {
                    std::vector<T> cq = q, cv = v0;
                    DeviceArray<T> d_qn(q.size()), d_vn(v.size()),
                        d_lam(static_cast<std::size_t>(kBatch) * mc);
                    for (int s = 0; s < 60; ++s) {
                        articulus::BatchState<T> st(model, kBatch);
                        st.q = cq;
                        st.v = cv;
                        st.tau = zero_tau;
                        bat.upload_state(st);
                        bat.upload_tau(st);
                        cu::constrained_step(
                            dev, bat, cfg, T(2e-3), d_qn.data, d_vn.data, d_lam.data, ref_dev_ptr);
                        cq = d_qn.download();
                        cv = d_vn.download();
                    }
                    return parity::max_contact_pose_drift(
                        model, wrench_set, init_poses, cq, kBatch);
                };
                ConstraintSettings<T> baum = unstab;
                baum.Kp = T(100.0);
                baum.Kd = T(20.0);
                const double drift_unstab = run_drift(unstab, nullptr);
                const double drift_baum = run_drift(baum, d_refs.data);
                expect(drift_baum < drift_unstab,
                    "CUDA constrained_step Baumgarte reduces contact drift (baum="
                        + std::to_string(drift_baum) + ", unstab=" + std::to_string(drift_unstab)
                        + ")");
                expect(drift_baum < 1e-3, "CUDA constrained_step Baumgarte drift remains small");
            }
            bat.clear_contacts();
        }
    }

    template <class T> void test_cuda_mimic_physics()
    {
        const Model<T> model = articulus_test::mimic::make_model<T>(/*floating=*/true);
        check_cuda_power_balance(model, 1210u, "CUDA mimic power balance");
        check_cuda_momentum_and_free_fall(
            model, model.gravity(), 1211u, "CUDA mimic momentum & free-fall");

        const int tool = model.frame_index("tool");
        const ContactSet<T> wrench_local(
            model, { { tool, ContactKind::Wrench, ReferenceFrame::Local } });
        check_cuda_impact_set(model, wrench_local, 1212u, "CUDA mimic Wrench/Local");
    }

} // namespace

articulus_test::TestCases cuda_physics_cases()
{
    return {
        { "power_balance<double>", test_cuda_power_balance<double> },
        { "power_balance<float>", test_cuda_power_balance<float> },
        { "momentum_and_free_fall<double>", test_cuda_momentum_and_free_fall<double> },
        { "momentum_and_free_fall<float>", test_cuda_momentum_and_free_fall<float> },
        { "translation_invariance<double>", test_cuda_translation_invariance<double> },
        { "translation_invariance<float>", test_cuda_translation_invariance<float> },
        { "impact_and_dissipative_steps<double>", test_cuda_impact_and_dissipative_steps<double> },
        { "impact_and_dissipative_steps<float>", test_cuda_impact_and_dissipative_steps<float> },
        { "mimic_physics<double>", test_cuda_mimic_physics<double> },
        { "mimic_physics<float>", test_cuda_mimic_physics<float> },
    };
}
