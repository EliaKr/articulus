#include <articulus/cuda.hpp>

#include <articulus/algorithm/configuration.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

#if defined(ARTICULUS_CUDA_HAS_URDF_ASSETS)
#include "../support/robot_assets.hpp"
#endif

namespace
{
    namespace cu = articulus::cuda;

    template <class T> articulus::Mat3<T> diag3(T x, T y, T z)
    {
        return { x, T(0), T(0), T(0), y, T(0), T(0), T(0), z };
    }

    // Synthetic wide branching model:
    //   - Floating base (6-DoF SE3 -> exercises HasMultiDof)
    //   - 4 primary branches at level 2
    //   - 36 leaf bodies at level 3 (9 children per branch -> level width 36 > 32,
    //     forcing cross-warp scatter under BlockExec and color-0 sibling interleaving!)
    //   - 4 frames on different branches
    template <class T> articulus::Model<T> make_wide_branching_model()
    {
        articulus::Model<T> model;
        const auto base_inertia = articulus::SpatialInertia<T>::from_com(
            T(4.5), { T(0.01), T(-0.02), T(0.03) }, diag3(T(0.12), T(0.15), T(0.18)));
        const int base = model.add_free_floating_base("base", base_inertia);

        const auto link_inertia = articulus::SpatialInertia<T>::from_com(
            T(0.6), { T(0.02), T(0.01), T(-0.01) }, diag3(T(0.015), T(0.018), T(0.02)));

        for (int b = 0; b < 4; ++b) {
            const T angle = T(0.3) * T(b + 1);
            const articulus::SE3<T> x_branch(
                articulus::SO3<T>(articulus::Mat3<T>::rotation_z(angle)),
                { T(0.15) * T(b - 1), T(0.1), T(0.05) });
            const int branch = model.add_body("branch_" + std::to_string(b), base,
                articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), x_branch, link_inertia);
            // 9 children per branch -> 36 bodies at level 3 (> 32 warp size)
            for (int c = 0; c < 9; ++c) {
                const articulus::SE3<T> x_leaf(
                    articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(0.1) * T(c + 1))),
                    { T(0.08), T(0.03) * T(c - 4), T(-0.04) });
                const auto joint = (c % 2 == 0)
                    ? articulus::JointModel<T>::revolute({ T(0), T(1), T(0) })
                    : articulus::JointModel<T>::revolute({ T(1), T(0), T(0) });
                const int leaf
                    = model.add_body("leaf_" + std::to_string(b) + "_" + std::to_string(c), branch,
                        joint, x_leaf, link_inertia);
                if (c == 0) {
                    model.add_frame("tip_" + std::to_string(b), leaf,
                        { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
                            { T(0.05), T(0.0), T(-0.02) } });
                }
            }
        }
        return model;
    }

    // Synthetic branching model with mimic joints to test RNEA multi-regime mimic parity.
    template <class T> articulus::Model<T> make_mimic_branching_model()
    {
        articulus::Model<T> model;
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            T(0.8), { T(0.02), T(0.0), T(0.01) }, diag3(T(0.02), T(0.025), T(0.03)));
        const int universe = model.add_root();
        const int root = model.add_body("root", universe,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            inertia);
        const int left
            = model.add_body("left", root, articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
                { articulus::SO3<T>::identity(), { T(0.2), T(0.1), T(0.0) } }, inertia);
        const int right = model.add_mimic_body("right", root,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            { articulus::SO3<T>::identity(), { T(0.2), T(-0.1), T(0.0) } }, left, T(-0.75), T(0.1),
            inertia);
        for (int i = 0; i < 4; ++i) {
            model.add_body("child_" + std::to_string(i), i % 2 == 0 ? left : right,
                articulus::JointModel<T>::revolute({ T(1), T(0), T(0) }),
                { articulus::SO3<T>::identity(), { T(0.12), T(0.02) * T(i), T(-0.03) } }, inertia);
        }
        return model;
    }

    template <class T>
    void fill_deterministic_state(const articulus::Model<T>& model, int batch_size,
        articulus::BatchState<T>& state, std::vector<T>& dq, std::vector<T>& dv, std::vector<T>& da,
        std::vector<T>& dtau, std::vector<T>& bar)
    {
        const int nv = model.nv();
        dq.resize(static_cast<std::size_t>(batch_size) * nv);
        dv.resize(dq.size());
        da.resize(dq.size());
        dtau.resize(dq.size());
        bar.resize(dq.size());

        std::vector<T> q_neutral(static_cast<std::size_t>(model.nq()));
        articulus::neutral(model, q_neutral.data());
        std::vector<T> q_tmp(static_cast<std::size_t>(model.nq()));
        std::vector<T> v_step(static_cast<std::size_t>(nv));

        for (int env = 0; env < batch_size; ++env) {
            const T s = T(env + 1) / T(batch_size + 1);
            for (int k = 0; k < nv; ++k) {
                v_step[static_cast<std::size_t>(k)] = T(0.15) * std::sin(T(k + 1) * T(0.37) + s);
            }
            articulus::integrate(model, q_neutral.data(), v_step.data(), T(1), q_tmp.data());
            for (int k = 0; k < model.nq(); ++k) {
                state.q_of(env)[k] = q_tmp[static_cast<std::size_t>(k)];
            }
            for (int k = 0; k < nv; ++k) {
                const std::size_t idx = static_cast<std::size_t>(env) * nv + k;
                state.v_of(env)[k] = T(0.08) * std::cos(T(k + 1) * T(0.29) + s);
                state.a_of(env)[k] = T(0.06) * std::sin(T(k + 1) * T(0.41) - s);
                state.tau_of(env)[k] = T(0.12) * std::cos(T(k + 1) * T(0.23) + s);
                dq[idx] = T(0.05) * std::sin(T(k + 1) * T(0.17) + s);
                dv[idx] = T(0.04) * std::cos(T(k + 1) * T(0.31) - s);
                da[idx] = T(0.03) * std::sin(T(k + 1) * T(0.53) + s);
                dtau[idx] = T(0.07) * std::cos(T(k + 1) * T(0.19) + s);
                bar[idx] = T(0.09) * std::sin(T(k + 1) * T(0.47) - s);
            }
        }
    }

    template <class T>
    void expect_vectors_near(const std::vector<T>& actual, const std::vector<T>& expected, T tol,
        const std::string& label)
    {
        articulus_test::expect(actual.size() == expected.size(), label + " size mismatch");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            articulus_test::expect_near(
                actual[i], expected[i], tol, label + " mismatch at index " + std::to_string(i));
        }
    }

    template <class T> std::vector<T> copy_device(const T* device_ptr, std::size_t count)
    {
        std::vector<T> host(count);
        cudaMemcpy(host.data(), device_ptr, count * sizeof(T), cudaMemcpyDeviceToHost);
        return host;
    }

    template <class T>
    void check_all_regimes_parity(
        const articulus::Model<T>& model, const std::string& tag, bool with_contacts)
    {
        // Batch size 5 is intentionally not a multiple of 4 (partial warp block).
        constexpr int B = 5;
        const T tol = std::is_same_v<T, float> ? T(2e-2) : T(1e-9);
        const int nv = model.nv();
        const std::size_t b_nv = static_cast<std::size_t>(B) * nv;

        articulus::BatchState<T> state(model, B);
        std::vector<T> dq, dv, da, dtau, bar;
        fill_deterministic_state(model, B, state, dq, dv, da, dtau, bar);

        cu::DeviceModel<T> device_model(model);
        const cu::LaunchConfig::Regime regimes[3] = {
            cu::LaunchConfig::Regime::thread,
            cu::LaunchConfig::Regime::warp,
            cu::LaunchConfig::Regime::block,
        };

        std::vector<T> ref_rnea, ref_aba, ref_crba, ref_minv, ref_coriolis, ref_nle;
        std::vector<T> ref_rnea_jvp, ref_aba_jvp, ref_rnea_vjp_q, ref_aba_vjp_q;
        std::vector<T> ref_m_mv, ref_minv_mv, ref_m_vjp_q, ref_minv_vjp_q;
        std::vector<T> ref_com_jac, ref_com_jac_dot, ref_ag, ref_reg_grav;
        std::vector<T> ref_caba;

        std::vector<articulus::Contact> contact_specs;
        if (with_contacts && model.num_frames() >= 2) {
            contact_specs.push_back(articulus::Contact {
                0, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned });
            contact_specs.push_back(articulus::Contact { model.num_frames() - 1,
                articulus::ContactKind::Point, articulus::ReferenceFrame::Local });
        }
        const articulus::ContactSet<T> contacts(model, contact_specs);
        std::vector<T> contact_forces;
        if (!contact_specs.empty()) {
            contact_forces.assign(
                static_cast<std::size_t>(B) * contacts.force_dimension(), T(0.05));
        }

        for (int r = 0; r < 3; ++r) {
            cu::LaunchConfig cfg = cu::LaunchConfig::automatic_config();
            cfg.regime = regimes[r];
            cu::Batch<T> batch(device_model, B, cfg);
            batch.upload_state(state);
            batch.upload_tau(state);
            batch.upload_dq(dq);
            batch.upload_dv(dv);
            batch.upload_da(da);
            batch.upload_dtau(dtau);
            batch.upload_tau_bar(bar);
            batch.upload_a_bar(bar);
            batch.upload_inverse_mass_matvec_vjp_y_bar(bar);
            if (!contact_forces.empty()) {
                batch.upload_contacts(contacts);
                batch.upload_contact_forces(contact_forces);
            }

            const std::string rtag = tag + " regime=" + std::to_string(r);

            // 1. RNEA
            cu::rnea(device_model, batch);
            std::vector<T> got_rnea(b_nv);
            batch.download_tau(got_rnea.data());
            batch.upload_tau(state);

            // 2. ABA
            cu::aba(device_model, batch);
            const std::vector<T> got_aba = copy_device(batch.a_data(), b_nv);
            batch.upload_state(state);

            // 3. CRBA
            cu::crba(device_model, batch);
            std::vector<T> got_crba(b_nv * static_cast<std::size_t>(nv));
            batch.download_mass_matrix(got_crba);

            // 4. Minv
            cu::inverse_mass_matrix(device_model, batch);
            std::vector<T> got_minv(b_nv * static_cast<std::size_t>(nv));
            batch.download_inverse_mass_matrix(got_minv);

            // 5. Coriolis
            cu::coriolis_matrix(device_model, batch);
            const std::vector<T> got_coriolis
                = copy_device(batch.dtau_dq_device(), b_nv * static_cast<std::size_t>(nv));

            // 6. NLE
            cu::nonlinear_effects(device_model, batch);
            std::vector<T> got_nle(b_nv);
            batch.download_tau(got_nle.data());
            batch.upload_tau(state);

            // 7. RNEA-JVP & ABA-JVP
            cu::rnea_jvp(device_model, batch);
            const std::vector<T> got_rnea_jvp = copy_device(batch.rnea_jvp_dtau_device(), b_nv);
            batch.upload_tau(state);

            cu::aba_jvp(device_model, batch);
            const std::vector<T> got_aba_jvp = copy_device(batch.aba_jvp_da_device(), b_nv);
            batch.upload_state(state);

            // 8. RNEA-VJP & ABA-VJP
            cu::rnea_vjp(device_model, batch);
            const std::vector<T> got_rnea_vjp_q = copy_device(batch.rnea_vjp_q_bar_device(), b_nv);
            batch.upload_tau(state);

            cu::aba_vjp(device_model, batch);
            const std::vector<T> got_aba_vjp_q = copy_device(batch.aba_vjp_q_bar_device(), b_nv);
            batch.upload_state(state);

            // 9. Mass / Minv matvec & VJP
            cu::mass_matvec(device_model, batch);
            const std::vector<T> got_m_mv = copy_device(batch.mass_matvec_Mx_device(), b_nv);

            cu::inverse_mass_matvec(device_model, batch);
            const std::vector<T> got_minv_mv
                = copy_device(batch.inverse_mass_matvec_z_device(), b_nv);

            cu::mass_matvec_vjp(device_model, batch);
            const std::vector<T> got_m_vjp_q
                = copy_device(batch.mass_matvec_vjp_q_bar_device(), b_nv);

            cu::inverse_mass_matvec_vjp(device_model, batch);
            const std::vector<T> got_minv_vjp_q
                = copy_device(batch.inverse_mass_matvec_vjp_q_bar_device(), b_nv);

            // 10. Kinematics, Jacobians, Jdot, COM Jacobian, COM Jacobian dot
            cu::forward_kinematics(device_model, batch);
            cu::compute_jacobians(device_model, batch);
            cu::compute_jacobians_time_derivative(device_model, batch);
            cu::center_of_mass_jacobian(device_model, batch);
            std::vector<T> got_com_jac(b_nv * 3);
            batch.download_center_of_mass_jacobian(got_com_jac);

            cu::center_of_mass_jacobian_time_derivative(device_model, batch);
            std::vector<T> got_com_jac_dot(b_nv * 3);
            batch.download_center_of_mass_jacobian_time_derivative(got_com_jac_dot);

            // 11. Centroidal AG
            std::vector<T> got_ag(b_nv * 6);
            {
                T* d_ag = nullptr;
                cudaMalloc(&d_ag, got_ag.size() * sizeof(T));
                cu::centroidal_map_columns(
                    device_model, batch, d_ag, static_cast<T*>(nullptr), static_cast<T*>(nullptr));
                cudaMemcpy(got_ag.data(), d_ag, got_ag.size() * sizeof(T), cudaMemcpyDeviceToHost);
                cudaFree(d_ag);
            }

            // 12. RNEA gravity Jacobian
            std::vector<T> got_reg_grav(b_nv * 3);
            {
                T* d_g = nullptr;
                cudaMalloc(&d_g, got_reg_grav.size() * sizeof(T));
                cu::rnea_gravity_jacobian(device_model, batch, d_g);
                cudaMemcpy(got_reg_grav.data(), d_g, got_reg_grav.size() * sizeof(T),
                    cudaMemcpyDeviceToHost);
                cudaFree(d_g);
            }

            // 13. Constrained ABA (Recursive) when contacts are present
            std::vector<T> got_caba;
            if (!contact_forces.empty()) {
                articulus::ConstraintSettings<T> settings;
                settings.solver = articulus::ConstraintSolver::Recursive;
                T* d_a = nullptr;
                T* d_lam = nullptr;
                cudaMalloc(&d_a, b_nv * sizeof(T));
                cudaMalloc(&d_lam, contact_forces.size() * sizeof(T));
                cu::constrained_aba(device_model, batch, settings, d_a, d_lam);
                got_caba = copy_device(d_a, b_nv);
                cudaFree(d_a);
                cudaFree(d_lam);
            }

            if (r == 0) {
                ref_rnea = got_rnea;
                ref_aba = got_aba;
                ref_crba = got_crba;
                ref_minv = got_minv;
                ref_coriolis = got_coriolis;
                ref_nle = got_nle;
                ref_rnea_jvp = got_rnea_jvp;
                ref_aba_jvp = got_aba_jvp;
                ref_rnea_vjp_q = got_rnea_vjp_q;
                ref_aba_vjp_q = got_aba_vjp_q;
                ref_m_mv = got_m_mv;
                ref_minv_mv = got_minv_mv;
                ref_m_vjp_q = got_m_vjp_q;
                ref_minv_vjp_q = got_minv_vjp_q;
                ref_com_jac = got_com_jac;
                ref_com_jac_dot = got_com_jac_dot;
                ref_ag = got_ag;
                ref_reg_grav = got_reg_grav;
                ref_caba = got_caba;
            } else {
                expect_vectors_near(got_rnea, ref_rnea, tol, rtag + " rnea");
                expect_vectors_near(got_aba, ref_aba, tol, rtag + " aba");
                expect_vectors_near(got_crba, ref_crba, tol, rtag + " crba");
                expect_vectors_near(got_minv, ref_minv, tol, rtag + " minv");
                expect_vectors_near(got_coriolis, ref_coriolis, tol, rtag + " coriolis");
                expect_vectors_near(got_nle, ref_nle, tol, rtag + " nle");
                expect_vectors_near(got_rnea_jvp, ref_rnea_jvp, tol, rtag + " rnea_jvp");
                expect_vectors_near(got_aba_jvp, ref_aba_jvp, tol, rtag + " aba_jvp");
                expect_vectors_near(got_rnea_vjp_q, ref_rnea_vjp_q, tol, rtag + " rnea_vjp");
                expect_vectors_near(got_aba_vjp_q, ref_aba_vjp_q, tol, rtag + " aba_vjp");
                expect_vectors_near(got_m_mv, ref_m_mv, tol, rtag + " mass_matvec");
                expect_vectors_near(got_minv_mv, ref_minv_mv, tol, rtag + " inverse_mass_matvec");
                expect_vectors_near(got_m_vjp_q, ref_m_vjp_q, tol, rtag + " mass_matvec_vjp");
                expect_vectors_near(
                    got_minv_vjp_q, ref_minv_vjp_q, tol, rtag + " inverse_mass_matvec_vjp");
                expect_vectors_near(got_com_jac, ref_com_jac, tol, rtag + " com_jacobian");
                expect_vectors_near(
                    got_com_jac_dot, ref_com_jac_dot, tol, rtag + " com_jacobian_dot");
                expect_vectors_near(got_ag, ref_ag, tol, rtag + " centroidal_ag");
                expect_vectors_near(got_reg_grav, ref_reg_grav, tol, rtag + " gravity_jacobian");
                if (!contact_forces.empty()) {
                    expect_vectors_near(got_caba, ref_caba, tol, rtag + " constrained_aba");
                }
            }
        }
    }

    template <class T> void test_mimic_rnea_regimes()
    {
        const auto model = make_mimic_branching_model<T>();
        constexpr int B = 5;
        const T tol = std::is_same_v<T, float> ? T(5e-3) : T(1e-10);
        articulus::BatchState<T> state(model, B);
        std::vector<T> dq, dv, da, dtau, bar;
        fill_deterministic_state(model, B, state, dq, dv, da, dtau, bar);

        cu::DeviceModel<T> device_model(model);
        std::vector<T> ref;
        for (const auto regime : { cu::LaunchConfig::Regime::thread, cu::LaunchConfig::Regime::warp,
                 cu::LaunchConfig::Regime::block }) {
            cu::LaunchConfig cfg = cu::LaunchConfig::automatic_config();
            cfg.regime = regime;
            cu::Batch<T> batch(device_model, B, cfg);
            batch.upload_state(state);
            cu::rnea(device_model, batch);
            std::vector<T> got(static_cast<std::size_t>(B) * model.nv());
            batch.download_tau(got.data());
            if (ref.empty()) {
                ref = got;
            } else {
                expect_vectors_near(got, ref, tol, "mimic rnea regime parity");
            }
        }

        // Also verify LaunchConfig::block_scratch = false with Regime::automatic
        // falls back cleanly to ThreadPerItem and matches the thread reference.
        {
            cu::LaunchConfig cfg = cu::LaunchConfig::automatic_config();
            cfg.regime = cu::LaunchConfig::Regime::automatic;
            cfg.block_scratch = false;
            cu::Batch<T> batch(device_model, B, cfg);
            batch.upload_state(state);
            cu::rnea(device_model, batch);
            std::vector<T> got(static_cast<std::size_t>(B) * model.nv());
            batch.download_tau(got.data());
            expect_vectors_near(got, ref, tol, "mimic rnea block_scratch=false");
        }
    }

    template <class T> void test_wide_tree_regimes()
    {
        const auto model = make_wide_branching_model<T>();
        check_all_regimes_parity<T>(model, "wide_tree", true);
    }

    template <class T> void test_all_joints_regimes()
    {
        const auto model = articulus_test::make_all_joints_model<T>();
        check_all_regimes_parity<T>(model, "all_joints", true);
    }

#if defined(ARTICULUS_CUDA_HAS_URDF_ASSETS)
    template <class T> void test_humanoid_asset_regimes()
    {
        const articulus_test::robot_assets::Asset talos { "talos", "talos/talos_reduced.urdf",
            true };
        const auto model = articulus_test::robot_assets::load<T>(talos);
        check_all_regimes_parity<T>(model, "talos", true);
    }
#endif

} // namespace

articulus_test::TestCases cuda_regime_cases()
{
    articulus_test::TestCases cases = {
        { "wide_tree<float>", [] { test_wide_tree_regimes<float>(); } },
        { "wide_tree<double>", [] { test_wide_tree_regimes<double>(); } },
        { "all_joints<float>", [] { test_all_joints_regimes<float>(); } },
        { "all_joints<double>", [] { test_all_joints_regimes<double>(); } },
        { "mimic_rnea<float>", [] { test_mimic_rnea_regimes<float>(); } },
        { "mimic_rnea<double>", [] { test_mimic_rnea_regimes<double>(); } },
    };
#if defined(ARTICULUS_CUDA_HAS_URDF_ASSETS)
    cases.push_back({ "talos<float>", [] { test_humanoid_asset_regimes<float>(); } });
    cases.push_back({ "talos<double>", [] { test_humanoid_asset_regimes<double>(); } });
#endif
    return cases;
}
