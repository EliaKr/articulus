#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <random>
#include <type_traits>
#include <vector>

#include "../support/models.hpp"
#include "../support/parity/parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_parameters
{
    using namespace articulus_test::per_robot;
    using namespace articulus_test::parity;

    template <class T, int Width>
    Results<T> batch_results(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& workspace, const Inputs<T>& in)
    {
        namespace simd = articulus::simd;
        const int batch = in.state.batch_size;
        const T* q = in.state.q.data();
        const T* v = in.state.v.data();
        const T* a = in.state.a.data();
        const T* tau = in.state.tau.data();
        const T* none = nullptr;
        Results<T> out(model.nv(), batch);
        std::vector<T> scratch(out.tau.size());

        simd::rnea(model, workspace, q, v, a, out.tau.data());
        simd::aba(model, workspace, q, v, tau, out.a.data());
        simd::crba(model, workspace, q, out.M.data());
        simd::inverse_mass_matrix(model, workspace, q, out.Minv.data());
        simd::rnea_derivatives(
            model, workspace, q, v, a, none, out.dtau_dq.data(), out.dtau_dv.data());
        simd::aba_derivatives(model, workspace, q, v, tau, none, out.ddq_dq.data(),
            out.ddq_dv.data(), out.ddq_dtau.data());
        simd::mass_matvec(model, workspace, q, in.da.data(), out.Mx.data());
        simd::inverse_mass_matvec(model, workspace, q, in.dtau.data(), out.z.data());
        simd::rnea_jvp(model, workspace, q, v, a, in.dq.data(), in.dv.data(), in.da.data(), none,
            none, scratch.data(), out.jvp_dtau.data());
        simd::aba_jvp(model, workspace, q, v, tau, in.dq.data(), in.dv.data(), in.dtau.data(), none,
            none, scratch.data(), out.jvp_da.data());
        simd::rnea_vjp(model, workspace, q, v, a, in.tau_bar.data(), none, scratch.data(),
            out.rnea_q_bar.data(), out.rnea_v_bar.data(), out.rnea_a_bar.data());
        simd::aba_vjp(model, workspace, q, v, tau, in.a_bar.data(), none, scratch.data(),
            out.aba_tau_bar.data(), out.aba_q_bar.data(), out.aba_v_bar.data());
        simd::mass_matvec_vjp(model, workspace, q, in.da.data(), in.a_bar.data(), scratch.data(),
            out.mass_q_bar.data(), out.mass_x_bar.data());
        simd::inverse_mass_matvec_vjp(model, workspace, q, in.dtau.data(), in.a_bar.data(),
            scratch.data(), out.inverse_q_bar.data(), out.inverse_x_bar.data());
        simd::center_of_mass(model, workspace, q, out.com.data());
        return out;
    }

    // Every robot differs, including those in the partial last pack.
    template <class T, int Width> void test_every_algorithm(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const Parameters<T> parameters = make_parameters(model, batch);
        const Inputs<T> in(model, batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch);
        workspace.upload_inertias(parameters.inertias);
        workspace.upload_gravity(parameters.gravity);
        expect_results_near(
            batch_results(model, workspace, in), scalar_results(parameters.models, in));
    }

    // The same armature, damping and friction for all robots come from the model, at no
    // per-robot cost.
    template <class T, int Width> void test_shared_joint_dynamics(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const articulus::Model<T> shared = with_robot_joint_dynamics(model, 3);
        const Inputs<T> in(model, batch);
        articulus::simd::Workspace<T, Width> workspace(shared, batch);
        expect(workspace.parameter_override_bytes() == 0, "shared values hold no per-robot memory");
        const std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch), shared);
        expect_results_near(batch_results(shared, workspace, in), scalar_results(models, in));
    }

    template <class T, int Width>
    void test_per_robot_joint_dynamics(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const JointParameters<T> parameters = make_joint_parameters(model, batch);
        const Inputs<T> in(model, batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        workspace.upload_armature(parameters.armature);
        workspace.upload_damping(parameters.damping);
        workspace.upload_friction(parameters.friction, parameters.friction_velocity);
        expect_results_near(
            batch_results(model, workspace, in), scalar_results(parameters.models, in));
    }

    // Uploads for some robots of a model with its own values leave the others on those values;
    // clearing returns all of them; a kind that was not uploaded keeps the model's.
    template <class T, int Width> void test_partial_joint_dynamics(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const PartialJointDynamicsCase<T> c(model, batch, { 0, batch - 1 });
        articulus::simd::Workspace<T, Width> workspace(c.shared, batch);
        workspace.upload_armature(c.robots, c.armature);
        workspace.upload_damping(c.robots, c.damping);
        workspace.upload_friction(c.robots, c.friction, c.velocity);
        expect_results_near(
            batch_results(c.shared, workspace, c.in), scalar_results(c.expected_models, c.in));

        workspace.clear_parameter_overrides();
        expect(workspace.parameter_override_bytes() == 0, "clearing frees the uploads");
        expect_results_near(
            batch_results(c.shared, workspace, c.in), scalar_results(c.nominal_models, c.in));

        workspace.upload_damping(c.robots, c.damping);
        expect_results_near(
            batch_results(c.shared, workspace, c.in), scalar_results(c.only_damping_models, c.in));
    }

    template <class T, int Width> void test_invalid_joint_dynamics()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::simd::Workspace<T, Width> workspace(model, 3);
        verify_invalid_joint_dynamics(workspace, model, 3);
    }

    // Workers share nothing but their own block of scratch, whichever packs they happen to run.
    template <class T, int Width> void test_workers(const articulus::Model<T>& model)
    {
        constexpr int threads = 4;
        const int batch = 16 * Width + 1;
        const Parameters<T> parameters = make_parameters(model, batch);
        const Inputs<T> in(model, batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch, threads);
        expect(workspace.thread_count() == threads, "the workspace runs several workers");
        workspace.upload_inertias(parameters.inertias);
        workspace.upload_gravity(parameters.gravity);
        for (int repeat = 0; repeat < 5; ++repeat) {
            expect_results_near(
                batch_results(model, workspace, in), scalar_results(parameters.models, in));
        }
    }

    // Dynamics keeps its scratch per worker, so queries after it must recompute per robot.
    template <class T, int Width> void test_kinematics_after_dynamics()
    {
        namespace simd = articulus::simd;
        const articulus::Model<T> model = models::branching_tree<T>();
        constexpr int threads = 2;
        const int batch = 8 * Width + 1;
        const Inputs<T> in(model, batch);
        simd::Workspace<T, Width> workspace(model, batch, threads);
        const std::size_t count = static_cast<std::size_t>(model.num_bodies()) * batch;
        const T* q = in.state.q.data();
        const T* v = in.state.v.data();
        const T* a = in.state.a.data();
        std::vector<articulus::SpatialMotion<T>> before(count);
        std::vector<articulus::SpatialMotion<T>> after(count);
        simd::forward_velocities(model, workspace, q, v, before.data());
        std::vector<T> tau(static_cast<std::size_t>(model.nv()) * batch);
        simd::rnea(model, workspace, q, v, a, tau.data());
        expect(!workspace.has_body_poses(), "dynamics leaves no body state to query");
        simd::forward_velocities(model, workspace, q, v, after.data());
        for (std::size_t i = 0; i < count; ++i) {
            expect_motion_near(after[i], before[i], T(0), "velocity after dynamics");
        }
    }

    // Uploads for some robots change only those; clearing restores the model's values.
    template <class T, int Width> void test_partial_upload_and_clear()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch = 2 * Width + 1;
        const PartialInertiasCase<T> c(model, batch, { 1, batch - 1 });
        articulus::simd::Workspace<T, Width> workspace(model, batch);
        expect(workspace.parameter_override_bytes() == 0, "no upload, no memory");

        workspace.upload_inertias(c.robots, c.some_inertias);
        workspace.upload_gravity(c.robots, c.some_gravity);
        expect(workspace.parameter_override_bytes() > 0, "uploads hold memory");
        expect_results_near(
            batch_results(model, workspace, c.in), scalar_results(c.expected_models, c.in));

        workspace.clear_parameter_overrides();
        expect(workspace.parameter_override_bytes() == 0, "clearing frees the uploads");
        expect_results_near(
            batch_results(model, workspace, c.in), scalar_results(c.nominal_models, c.in));
    }

    template <class T> void test_invalid_uploads()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::simd::Workspace<T> workspace(model, 3);
        verify_invalid_uploads(workspace, model, 3);
    }

    template <class T, int Width>
    void test_placements_every_algorithm(
        const articulus::Model<T>& model, bool also_vary_inertias = false)
    {
        namespace simd = articulus::simd;
        const int batch = 2 * Width + 1;
        const PlacementParameters<T> parameters
            = make_placement_parameters(model, batch, also_vary_inertias);
        const Inputs<T> in(model, batch);
        simd::Workspace<T, Width> workspace(model, batch);
        expect(workspace.parameter_override_bytes() == 0, "no placement bytes before upload");
        workspace.upload_placements(parameters.placements);
        if (also_vary_inertias) {
            workspace.upload_inertias(parameters.inertias);
            workspace.upload_gravity(parameters.gravity);
        }
        expect(workspace.parameter_override_bytes() > 0, "placement bytes allocated");
        expect_results_near(
            batch_results(model, workspace, in), scalar_results(parameters.models, in));

        // Also check forward kinematics poses and body Jacobians.
        simd::forward_kinematics(model, workspace, in.state.q.data());
        const int target_body = model.num_bodies() - 1;
        std::vector<T> J_batch(static_cast<std::size_t>(batch) * 6 * model.nv());
        simd::body_jacobian(model, workspace, in.state.q.data(), target_body, J_batch.data());
        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-11);
        verify_placement_fk_and_body_jacobian(
            parameters.models, in.state.q, target_body,
            [&](int body, int robot) { return workspace.body_pose(body, robot); }, J_batch, tol,
            "simd");

        // Also check constrained ABA with per-robot placements (when the model has frames).
        if (model.num_frames() > 0) {
            const int frame = model.num_frames() - 1;
            const std::vector<articulus::Contact> contact_specs { { frame,
                articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned } };
            const articulus::ContactSet<T> contacts(model, contact_specs);
            const articulus::ConstraintSettings<T> settings { };
            const int nc = contacts.force_dimension();
            std::vector<T> a_c(static_cast<std::size_t>(batch) * model.nv());
            std::vector<T> lam_c(static_cast<std::size_t>(batch) * nc);
            simd::constrained_aba(model, workspace, contacts, in.state.q.data(), in.state.v.data(),
                in.state.tau.data(), settings, a_c.data(), lam_c.data());
            const T ctol = std::is_same_v<T, float> ? T(5e-3) : T(1e-7);
            verify_placement_constrained_aba(
                parameters.models, contact_specs, in.state, settings, a_c, lam_c, ctol, "simd");
        }
    }

    template <class T, int Width> void test_placements_partial_translations_and_clear()
    {
        namespace simd = articulus::simd;
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch = 2 * Width + 1;
        const PartialPlacementsCase<T> c(model, batch, { 0, Width, batch - 1 }, Width);

        // Verify upload order invariance (inertias then placements vs placements then inertias).
        simd::Workspace<T, Width> ws_ip(model, batch);
        ws_ip.upload_inertias(c.parameters.inertias);
        ws_ip.upload_placements(c.parameters.placements);
        ws_ip.upload_gravity(c.parameters.gravity);
        expect_results_near(
            batch_results(model, ws_ip, c.in), scalar_results(c.parameters.models, c.in));

        // Partial upload_placements + upload_translations preserving rotations.
        simd::Workspace<T, Width> ws(model, batch);
        ws.upload_placements(c.robots, c.some_placements);
        expect_results_near(
            batch_results(model, ws, c.in), scalar_results(c.expected_models, c.in));

        ws.upload_translations({ c.target_robot }, c.shifted_translations);
        expect_results_near(
            batch_results(model, ws, c.in), scalar_results(c.after_translations_models, c.in));

        // Clearing restores nominal model and frees bytes.
        ws.clear_parameter_overrides();
        expect(ws.parameter_override_bytes() == 0, "clearing placements frees bytes");
        expect_results_near(batch_results(model, ws, c.in), scalar_results(c.nominal_models, c.in));
    }

    template <class T> void test_placements_invalid()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::simd::Workspace<T> workspace(model, 3);
        verify_invalid_placements(workspace, model, 3);
    }

    template <class T, int Width>
    void test_parameter_derivatives_and_regressors(
        const articulus::Model<T>& base_model, bool with_constrained)
    {
        namespace simd = articulus::simd;
        using namespace articulus;
        constexpr int B = 7; // non-multiple of AVX2 Width (4/8) to exercise tail lanes
        constexpr int K = 3;
        const int nq = base_model.nq();
        const int nv = base_model.nv();
        const int nb = base_model.num_bodies();

        const FullPerRobotOverrides<T> overrides(base_model, B, 4242);
        // Attach 2 threads to verify thread-safe cotangent accumulation/negation.
        simd::Workspace<T, Width> ws(base_model, B, 2);
        overrides.upload_to(ws);

        const ParamDerivInputs<T> in(base_model, B, K, 4243);
        const T tol = std::is_same_v<T, double> ? T(1e-10) : T(5e-4);
        const T c_tol = std::is_same_v<T, double> ? T(1e-7) : T(5e-3);

        // 1. RNEA & ABA JVP/VJP (physical + 6D placement, and standard + 3D translation)
        for (int mode = 0; mode < 2; ++mode) {
            const ParameterTangents<T> pt
                = (mode == 0) ? in.pt_physical(false) : in.pt_standard(false, true);

            std::vector<T> tau_out(B * nv), dtau_out(B * nv), a_out(B * nv), da_out(B * nv);
            simd::rnea_jvp(base_model, ws, in.state.q.data(), in.state.v.data(), in.state.a.data(),
                in.dq.data(), in.dv.data(), in.da.data(), pt, tau_out.data(), dtau_out.data());
            simd::aba_jvp(base_model, ws, in.state.q.data(), in.state.v.data(), in.state.tau.data(),
                in.dq.data(), in.dv.data(), in.dtau.data(), pt, a_out.data(), da_out.data());
            verify_rnea_jvp_parity(overrides.models, in, pt, dtau_out, tol, "SIMD rnea_jvp param");
            verify_aba_jvp_parity(overrides.models, in, pt, da_out, tol, "SIMD aba_jvp param");

            std::vector<T> r_qb(B * nv), r_vb(B * nv), r_ab(B * nv), r_tau(B * nv);
            HostCotangents<T> rc(B, nb, nv, T(9));
            auto rc_view = rc.view();
            simd::rnea_vjp(base_model, ws, in.state.q.data(), in.state.v.data(), in.state.a.data(),
                in.tau_bar.data(), r_tau.data(), r_qb.data(), r_vb.data(), r_ab.data(), rc_view);
            verify_rnea_vjp_parity(overrides.models, in, rc, tol, "SIMD rnea_vjp");

            std::vector<T> a_v(B * nv), a_tb(B * nv), a_qb(B * nv), a_vb(B * nv);
            HostCotangents<T> ac(B, nb, nv, T(9));
            auto ac_view = ac.view();
            simd::aba_vjp(base_model, ws, in.state.q.data(), in.state.v.data(), in.state.tau.data(),
                in.a_bar.data(), a_v.data(), a_tb.data(), a_qb.data(), a_vb.data(), ac_view);
            verify_aba_vjp_parity(overrides.models, in, ac, tol, "SIMD aba_vjp");
        }

        // 2. Multi-tangent TangentGroup parity (K=3) for rnea, aba, step
        {
            ParameterTangents<T> pt_g;
            pt_g.mass = in.g_dm.data();
            pt_g.placements = in.g_dpl.data();
            pt_g.gravity = in.g_dg.data();
            pt_g.armature = in.g_darm.data();
            TangentGroup<T> tg(K);
            tg.with_dq(in.g_dq.data())
                .with_dv(in.g_dv.data())
                .with_da(in.g_da.data())
                .with_dtau(in.g_dtau.data())
                .with_parameters(pt_g);
            std::vector<T> tau_g(B * nv), dtau_out_g(B * K * nv), a_g(B * nv), da_out_g(B * K * nv);
            std::vector<T> qn_g(B * nq), vn_g(B * nv), dqn_g(B * K * nv), dvn_g(B * K * nv);
            const T dt = T(0.02);
            simd::rnea_jvp(base_model, ws, in.state.q.data(), in.state.v.data(), in.state.a.data(),
                tg, tau_g.data(), dtau_out_g.data());
            simd::aba_jvp(base_model, ws, in.state.q.data(), in.state.v.data(), in.state.tau.data(),
                tg, a_g.data(), da_out_g.data());
            simd::step_jvp(base_model, ws, in.state.q.data(), in.state.v.data(),
                in.state.tau.data(), tg, dt, qn_g.data(), vn_g.data(), dqn_g.data(), dvn_g.data());
            verify_rnea_tg_jvp_parity(
                overrides.models, in, false, dtau_out_g, tol, "SIMD rnea TG param");
            verify_aba_tg_jvp_parity(
                overrides.models, in, false, da_out_g, tol, "SIMD aba TG param");
            verify_step_tg_jvp_parity(
                overrides.models, in, false, dt, dqn_g, dvn_g, tol, "SIMD step TG");
        }

        // 3. step_vjp parity (subset of cotangents: mass, placements, gravity, armature)
        {
            const T dt = T(0.02);
            std::vector<T> qn(B * nq), vn(B * nv), qb(B * nv), vb(B * nv), tb(B * nv);
            simd::step(base_model, ws, in.state.q.data(), in.state.v.data(), in.state.tau.data(),
                dt, qn.data(), vn.data());
            HostCotangents<T> sc;
            sc.mass.assign(B * nb, T(5));
            sc.pl.assign(B * nb * 6, T(5));
            sc.grav.assign(B * 3, T(5));
            sc.arm.assign(B * nv, T(5));
            auto sc_view = sc.view();
            simd::step_vjp(base_model, ws, in.state.q.data(), in.state.v.data(),
                in.state.tau.data(), dt, vn.data(), in.qn_bar.data(), in.vn_bar.data(), qb.data(),
                vb.data(), tb.data(), sc_view);
            verify_step_vjp_parity(overrides.models, in, dt, vn, sc, tol, "SIMD step_vjp");
        }

        // 4. Constrained ABA, impulse dynamics, and constrained_step (Direct & Recursive, incl.
        //    redundant contacts and applied contact forces!)
        if (with_constrained && base_model.num_frames() >= 2) {
            const std::vector<Contact> specs = {
                { 0, ContactKind::Point, ReferenceFrame::World },
                { 0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
            };
            const ContactSet<T> set(base_model, specs);
            const int m = set.force_dimension();
            const std::vector<Contact> app_specs
                = { { 1, ContactKind::Point, ReferenceFrame::LocalWorldAligned } };
            const ContactSet<T> app_set(base_model, app_specs);
            const int ma = app_set.force_dimension();
            std::mt19937 rng(9911);
            std::uniform_real_distribution<double> u(-0.4, 0.4);
            const auto fill_rand = [&](std::size_t n) {
                std::vector<T> buf(n);
                for (T& x : buf) {
                    x = static_cast<T>(0.7 * u(rng));
                }
                return buf;
            };
            const std::vector<T> lam_bar = fill_rand(static_cast<std::size_t>(B) * m);
            const std::vector<T> app_f = fill_rand(static_cast<std::size_t>(B) * ma);
            const std::vector<T> app_df = fill_rand(static_cast<std::size_t>(B) * ma);
            std::vector<T> app_fbar(static_cast<std::size_t>(B) * ma);
            ContactForces<T> applied { &app_set, app_f.data(), app_df.data(), app_fbar.data() };

            const ParameterTangents<T> pt = in.pt_constrained();
            const T restitution = T(0.3);
            const T dt = T(0.015);
            for (ConstraintSolver solver :
                { ConstraintSolver::Direct, ConstraintSolver::Recursive }) {
                ConstraintSettings<T> settings;
                settings.solver = solver;
                settings.Kd = T(1.5);
                settings.tolerance = std::is_same_v<T, double> ? T(1e-10) : T(1e-4);
                settings.max_iterations = 80;

                std::vector<T> ca(B * nv), clam(B * m), cda(B * nv), cdlam(B * m);
                simd::constrained_aba_jvp(base_model, ws, set, in.state.q.data(), in.state.v.data(),
                    in.state.tau.data(), in.dq.data(), in.dv.data(), in.dtau.data(), pt, settings,
                    ca.data(), clam.data(), cda.data(), cdlam.data());
                verify_constrained_aba_jvp_parity(overrides.models, in, specs, pt, settings, cda,
                    cdlam, c_tol, "SIMD constrained_aba");

                std::vector<T> cqb(B * nv), cvb(B * nv), ctb(B * nv);
                HostCotangents<T> cpc;
                cpc.mass.assign(B * nb, T(3));
                cpc.pl.assign(B * nb * 6, T(3));
                cpc.grav.assign(B * 3, T(3));
                cpc.arm.assign(B * nv, T(3));
                auto cpc_view = cpc.view();
                simd::constrained_aba_vjp(base_model, ws, set, in.state.q.data(), in.state.v.data(),
                    in.state.tau.data(), in.a_bar.data(), lam_bar.data(), settings, ca.data(),
                    clam.data(), cqb.data(), cvb.data(), ctb.data(), cpc_view);
                verify_constrained_aba_vjp_parity(overrides.models, in, specs, lam_bar, settings,
                    cpc, c_tol, "SIMD constrained_aba_vjp");

                std::vector<T> vp(B * nv), imp(B * m), dvp(B * nv), dimp(B * m);
                simd::impulse_dynamics_jvp(base_model, ws, set, in.state.q.data(),
                    in.state.v.data(), restitution, in.dq.data(), in.dv.data(), pt, settings,
                    vp.data(), imp.data(), dvp.data(), dimp.data());
                verify_impulse_jvp_parity(overrides.models, in, specs, restitution, pt, settings,
                    dvp, dimp, c_tol, "SIMD impulse");

                std::vector<T> iqb(B * nv), ivb(B * nv);
                HostCotangents<T> ipc;
                ipc.mass.assign(B * nb, T(3));
                ipc.pl.assign(B * nb * 6, T(3));
                ipc.grav.assign(B * 3, T(3));
                ipc.arm.assign(B * nv, T(3));
                auto ipc_view = ipc.view();
                simd::impulse_dynamics_vjp(base_model, ws, set, in.state.q.data(),
                    in.state.v.data(), restitution, in.a_bar.data(), lam_bar.data(), settings,
                    vp.data(), imp.data(), iqb.data(), ivb.data(), ipc_view);
                verify_impulse_vjp_parity(overrides.models, in, specs, restitution, lam_bar,
                    settings, ipc, c_tol, "SIMD impulse_vjp");

                std::vector<T> csqn(B * nq), csvn(B * nv), cslam(B * m), csdqn(B * nv),
                    csdvn(B * nv), csdlam(B * m);
                simd::constrained_step_jvp(base_model, ws, set, in.state.q.data(),
                    in.state.v.data(), in.state.tau.data(), in.dq.data(), in.dv.data(),
                    in.dtau.data(), pt, dt, settings, csqn.data(), csvn.data(), cslam.data(),
                    csdqn.data(), csdvn.data(), csdlam.data(), static_cast<const T*>(nullptr),
                    &applied);
                verify_constrained_step_jvp_parity(overrides.models, in, specs, pt, dt, settings,
                    app_specs, app_f, app_df, csdqn, csdvn, c_tol, "SIMD constrained_step");

                HostCotangents<T> cspc;
                cspc.mass.assign(B * nb, T(3));
                cspc.pl.assign(B * nb * 6, T(3));
                auto cspc_view = cspc.view();
                simd::constrained_step_vjp(base_model, ws, set, in.state.q.data(),
                    in.state.v.data(), in.state.tau.data(), dt, csvn.data(), in.qn_bar.data(),
                    in.vn_bar.data(), lam_bar.data(), settings, cslam.data(), cqb.data(),
                    cvb.data(), ctb.data(), cspc_view, static_cast<const T*>(nullptr), &applied);
                verify_constrained_step_vjp_parity(overrides.models, in, specs, dt, csvn, lam_bar,
                    settings, app_specs, app_f, cspc, c_tol, "SIMD constrained_step_vjp");
            }
        }

        // 5. Dense regressors: joint_torque_regressor (all outputs, dirty buffers),
        //    rnea_gravity_jacobian, rnea_joint_dynamics_jacobian
        {
            std::vector<T> Y(static_cast<std::size_t>(B) * nv * nb * 10, T(777));
            std::vector<T> dpl_out(static_cast<std::size_t>(B) * nv * nb * 6, T(-555));
            std::vector<T> dg_out(static_cast<std::size_t>(B) * nv * 3, T(333));
            std::vector<T> da_out(static_cast<std::size_t>(B) * nv, T(111));
            std::vector<T> dd_out(static_cast<std::size_t>(B) * nv, T(222));
            std::vector<T> df_out(static_cast<std::size_t>(B) * nv, T(444));
            ParameterRegressorOutputs<T> outs { Y.data(), dpl_out.data(), dg_out.data(),
                da_out.data(), dd_out.data(), df_out.data() };
            simd::joint_torque_regressor(
                base_model, ws, in.state.q.data(), in.state.v.data(), in.state.a.data(), outs);

            std::vector<T> dg_standalone(static_cast<std::size_t>(B) * nv * 3, T(-888));
            simd::rnea_gravity_jacobian(base_model, ws, in.state.q.data(), dg_standalone.data());
            verify_vector_near(dg_standalone, dg_out, tol, "SIMD standalone gravity Jacobian");

            std::vector<T> da2(B * nv), dd2(B * nv), df2(B * nv);
            simd::rnea_joint_dynamics_jacobian(base_model, ws, in.state.v.data(), in.state.a.data(),
                da2.data(), dd2.data(), df2.data());
            verify_vector_near(da2, da_out, tol, "SIMD standalone armature Jacobian");
            verify_vector_near(dd2, dd_out, tol, "SIMD standalone damping Jacobian");
            verify_vector_near(df2, df_out, tol, "SIMD standalone friction Jacobian");

            verify_regressors_parity(overrides.models, in, Y, dpl_out, dg_out, da_out, dd_out,
                df_out, tol, "SIMD joint_torque_regressor");
        }
    }

    TestCases cases()
    {
        constexpr int float_width = articulus::simd::native_width_v<float>;
        constexpr int double_width = articulus::simd::native_width_v<double>;
        return {
            { "every_algorithm<float, native>",
                [] { test_every_algorithm<float, float_width>(models::branching_tree<float>()); } },
            { "every_algorithm<double, native>",
                [] {
                    test_every_algorithm<double, double_width>(models::branching_tree<double>());
                } },
            { "every_algorithm<double, 1>",
                [] { test_every_algorithm<double, 1>(models::branching_tree<double>()); } },
            { "every_algorithm_mimic<float, native>",
                [] { test_every_algorithm<float, float_width>(simd_mimic::make_model<float>()); } },
            { "every_algorithm_mimic<double, native>",
                [] {
                    test_every_algorithm<double, double_width>(simd_mimic::make_model<double>());
                } },
            { "every_algorithm_mimic_floating<double, native>",
                [] {
                    test_every_algorithm<double, double_width>(
                        simd_mimic::make_model<double>(true));
                } },
            { "joint_dynamics_shared<double, native>",
                [] {
                    test_shared_joint_dynamics<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "joint_dynamics_shared<float, native>",
                [] {
                    test_shared_joint_dynamics<float, float_width>(models::branching_tree<float>());
                } },
            { "joint_dynamics_shared_mimic<double, native>",
                [] {
                    test_shared_joint_dynamics<double, double_width>(
                        simd_mimic::make_model<double>());
                } },
            { "joint_dynamics_per_robot<double, native>",
                [] {
                    test_per_robot_joint_dynamics<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "joint_dynamics_per_robot<double, 1>",
                [] {
                    test_per_robot_joint_dynamics<double, 1>(models::branching_tree<double>());
                } },
            { "joint_dynamics_per_robot_mimic<double, native>",
                [] {
                    test_per_robot_joint_dynamics<double, double_width>(
                        simd_mimic::make_model<double>());
                } },
            { "joint_dynamics_per_robot_mimic_floating<double, native>",
                [] {
                    test_per_robot_joint_dynamics<double, double_width>(
                        simd_mimic::make_model<double>(true));
                } },
            { "joint_dynamics_partial<double, native>",
                [] {
                    test_partial_joint_dynamics<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "joint_dynamics_partial_mimic<double, native>",
                [] {
                    test_partial_joint_dynamics<double, double_width>(
                        simd_mimic::make_model<double>());
                } },
            { "joint_dynamics_invalid<double, native>",
                [] { test_invalid_joint_dynamics<double, double_width>(); } },
            { "workers<float, native>",
                [] { test_workers<float, float_width>(models::branching_tree<float>()); } },
            { "workers<double, native>",
                [] { test_workers<double, double_width>(models::branching_tree<double>()); } },
            { "workers_mimic<double, native>",
                [] { test_workers<double, double_width>(simd_mimic::make_model<double>()); } },
            { "kinematics_after_dynamics<float, native>",
                [] { test_kinematics_after_dynamics<float, float_width>(); } },
            { "kinematics_after_dynamics<double, native>",
                [] { test_kinematics_after_dynamics<double, double_width>(); } },
            { "partial_upload_and_clear<float, native>",
                [] { test_partial_upload_and_clear<float, float_width>(); } },
            { "partial_upload_and_clear<double, native>",
                [] { test_partial_upload_and_clear<double, double_width>(); } },
            { "invalid_uploads<double>", [] { test_invalid_uploads<double>(); } },
            { "placements_every_algorithm<float, native>",
                [] {
                    test_placements_every_algorithm<float, float_width>(
                        models::branching_tree<float>());
                } },
            { "placements_every_algorithm<double, native>",
                [] {
                    test_placements_every_algorithm<double, double_width>(
                        models::branching_tree<double>(), true);
                } },
            { "placements_every_algorithm<double, 1>",
                [] {
                    test_placements_every_algorithm<double, 1>(
                        models::branching_tree<double>(), true);
                } },
            { "placements_every_algorithm_mimic<double, native>",
                [] {
                    test_placements_every_algorithm<double, double_width>(
                        simd_mimic::make_model<double>(), true);
                } },
            { "placements_every_algorithm_mimic_floating<double, native>",
                [] {
                    test_placements_every_algorithm<double, double_width>(
                        simd_mimic::make_model<double>(true), true);
                } },
            { "placements_partial_translations_and_clear<float, native>",
                [] { test_placements_partial_translations_and_clear<float, float_width>(); } },
            { "placements_partial_translations_and_clear<double, native>",
                [] { test_placements_partial_translations_and_clear<double, double_width>(); } },
            { "placements_invalid<double>", [] { test_placements_invalid<double>(); } },
            { "param_derivatives_regressors<float, native>",
                [] {
                    test_parameter_derivatives_and_regressors<float, float_width>(
                        models::branching_tree<float>(), false);
                } },
            { "param_derivatives_regressors<double, native>",
                [] {
                    test_parameter_derivatives_and_regressors<double, double_width>(
                        models::branching_tree<double>(), false);
                } },
            { "param_derivatives_regressors_mimic<double, native>",
                [] {
                    test_parameter_derivatives_and_regressors<double, double_width>(
                        simd_mimic::make_model<double>(false), false);
                } },
            { "param_derivatives_regressors_mimic_floating<double, native>",
                [] {
                    test_parameter_derivatives_and_regressors<double, double_width>(
                        simd_mimic::make_model<double>(true), true);
                } },
        };
    }

} // namespace articulus_test::simd_parameters
