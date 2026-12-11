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

#include <limits>
#include <stdexcept>
#include <vector>

#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_parameters
{
    using namespace articulus_test::per_robot;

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
        const int nv = model.nv();
        const articulus::Model<T> shared = with_robot_joint_dynamics(model, 1);
        const Inputs<T> in(model, batch);
        articulus::simd::Workspace<T, Width> workspace(shared, batch);
        const std::vector<int> robots { 0, batch - 1 };
        std::vector<T> armature, damping, friction, velocity;
        for (const int robot : robots) {
            for (int i = 0; i < nv; ++i) {
                armature.push_back(varied_armature<T>(i, robot + 10));
                damping.push_back(varied_damping<T>(i, robot + 10));
                friction.push_back(varied_friction<T>(i, robot + 10));
                velocity.push_back(varied_friction_velocity<T>(i, robot + 10));
            }
        }
        workspace.upload_armature(robots, armature);
        workspace.upload_damping(robots, damping);
        workspace.upload_friction(robots, friction, velocity);
        std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch), shared);
        for (const int robot : robots) {
            models[static_cast<std::size_t>(robot)] = with_robot_joint_dynamics(model, robot + 10);
        }
        expect_results_near(batch_results(shared, workspace, in), scalar_results(models, in));

        workspace.clear_parameter_overrides();
        expect(workspace.parameter_override_bytes() == 0, "clearing frees the uploads");
        const std::vector<articulus::Model<T>> nominal(static_cast<std::size_t>(batch), shared);
        expect_results_near(batch_results(shared, workspace, in), scalar_results(nominal, in));

        workspace.upload_damping(robots, damping);
        std::vector<articulus::Model<T>> only_damping(static_cast<std::size_t>(batch), shared);
        for (std::size_t r = 0; r < robots.size(); ++r) {
            std::vector<T> own(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                own[static_cast<std::size_t>(i)] = damping[static_cast<std::size_t>(r) * nv + i];
            }
            only_damping[static_cast<std::size_t>(robots[r])] = shared.with_damping(own);
        }
        expect_results_near(batch_results(shared, workspace, in), scalar_results(only_damping, in));
    }

    template <class T, int Width> void test_invalid_joint_dynamics()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::simd::Workspace<T, Width> workspace(model, 3);
        const std::size_t count = static_cast<std::size_t>(model.nv()) * 3;
        std::vector<T> good(count, T(0.1));
        std::vector<T> negative = good;
        negative[1] = T(-1);
        std::vector<T> zero = good;
        zero[1] = T(0);
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_armature(std::vector<T>(1)); }, "wrong count");
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_damping(negative); }, "negative damping");
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_friction(good, zero); }, "zero scale");
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_armature({ 0, 0 }, std::vector<T>(count * 2 / 3)); },
            "repeated robot");
        expect(workspace.parameter_override_bytes() == 0, "a rejected upload holds no memory");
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
            for (int axis = 0; axis < 3; ++axis) {
                expect_near(after[i].angular[axis], before[i].angular[axis], T(0),
                    "velocity after dynamics");
                expect_near(
                    after[i].linear[axis], before[i].linear[axis], T(0), "velocity after dynamics");
            }
        }
    }

    // Uploads for some robots change only those; clearing restores the model's values.
    template <class T, int Width> void test_partial_upload_and_clear()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch = 2 * Width + 1;
        const Parameters<T> parameters = make_parameters(model, batch);
        const Inputs<T> in(model, batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch);
        expect(workspace.parameter_override_bytes() == 0, "no upload, no memory");

        const std::vector<int> robots { 1, batch - 1 };
        const int bodies = model.num_bodies();
        std::vector<articulus::SpatialInertia<T>> some(static_cast<std::size_t>(bodies) * 2);
        for (int body = 0; body < bodies; ++body) {
            for (int i = 0; i < 2; ++i) {
                some[static_cast<std::size_t>(i) * bodies + body]
                    = parameters
                          .inertias[static_cast<std::size_t>(robots[static_cast<std::size_t>(i)])
                                  * bodies
                              + body];
            }
        }
        workspace.upload_inertias(robots, some);
        workspace.upload_gravity(robots,
            { parameters.gravity[static_cast<std::size_t>(robots[0])],
                parameters.gravity[static_cast<std::size_t>(robots[1])] });
        expect(workspace.parameter_override_bytes() > 0, "uploads hold memory");

        std::vector<articulus::Model<T>> expected(static_cast<std::size_t>(batch), model);
        for (const int robot : robots) {
            expected[static_cast<std::size_t>(robot)]
                = parameters.models[static_cast<std::size_t>(robot)];
        }
        expect_results_near(batch_results(model, workspace, in), scalar_results(expected, in));

        workspace.clear_parameter_overrides();
        expect(workspace.parameter_override_bytes() == 0, "clearing frees the uploads");
        const std::vector<articulus::Model<T>> nominal(static_cast<std::size_t>(batch), model);
        expect_results_near(batch_results(model, workspace, in), scalar_results(nominal, in));
    }

    template <class T> void test_invalid_uploads()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::simd::Workspace<T> workspace(model, 3);
        std::vector<articulus::SpatialInertia<T>> inertias(
            static_cast<std::size_t>(model.num_bodies()) * 3, model.inertia()[1]);
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_inertias(std::vector<articulus::SpatialInertia<T>>(1)); },
            "wrong inertia count");
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_gravity(std::vector<articulus::Vec3<T>>(1)); },
            "wrong gravity count");
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_gravity({ 3 }, { articulus::Vec3<T> { } }); },
            "robot out of range");
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_gravity({ 1, 1 }, std::vector<articulus::Vec3<T>>(2)); },
            "repeated robot");
        expect_throws_as<std::invalid_argument>(
            [&] {
                workspace.upload_gravity(std::vector<articulus::Vec3<T>>(
                    3, articulus::Vec3<T> { T(0), std::numeric_limits<T>::quiet_NaN(), T(0) }));
            },
            "non-finite gravity");
        inertias[2].mass = T(-1);
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_inertias(inertias); }, "negative mass");
        inertias[2].mass = std::numeric_limits<T>::infinity();
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_inertias(inertias); }, "non-finite mass");
        expect(workspace.parameter_override_bytes() == 0, "a rejected upload holds no memory");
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
        for (int robot = 0; robot < batch; ++robot) {
            articulus::Workspace<T> sw(parameters.models[static_cast<std::size_t>(robot)]);
            const T* q_r = in.state.q.data() + static_cast<std::size_t>(robot) * model.nq();
            articulus::forward_kinematics(
                parameters.models[static_cast<std::size_t>(robot)], sw, q_r);
            for (int body = 0; body < model.num_bodies(); ++body) {
                const articulus::SE3<T> got = workspace.body_pose(body, robot);
                const articulus::SE3<T>& ref = sw.pose[static_cast<std::size_t>(body)];
                expect_vec_near(got.translation, ref.translation, tol, "simd placement fk trans");
                for (int entry = 0; entry < 9; ++entry) {
                    expect_near(got.rotation.matrix().v[entry], ref.rotation.matrix().v[entry], tol,
                        "simd placement fk rot");
                }
            }
            std::vector<T> J_ref(static_cast<std::size_t>(6) * model.nv());
            articulus::body_jacobian(parameters.models[static_cast<std::size_t>(robot)], sw, q_r,
                target_body, J_ref.data());
            for (int entry = 0; entry < 6 * model.nv(); ++entry) {
                const T got = J_batch[static_cast<std::size_t>(robot) * 6 * model.nv() + entry];
                expect_near(got, J_ref[static_cast<std::size_t>(entry)], tol,
                    "simd placement body jacobian");
            }
        }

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
            for (int robot = 0; robot < batch; ++robot) {
                const articulus::Model<T>& rm = parameters.models[static_cast<std::size_t>(robot)];
                articulus::Workspace<T> sw(rm);
                const articulus::ContactSet<T> rc(rm, contact_specs);
                std::vector<T> a_ref(static_cast<std::size_t>(model.nv()));
                std::vector<T> lam_ref(static_cast<std::size_t>(nc));
                const T* q_r = in.state.q.data() + static_cast<std::size_t>(robot) * model.nq();
                const T* v_r = in.state.v.data() + static_cast<std::size_t>(robot) * model.nv();
                const T* tau_r = in.state.tau.data() + static_cast<std::size_t>(robot) * model.nv();
                articulus::constrained_aba(
                    rm, sw, rc, q_r, v_r, tau_r, settings, a_ref.data(), lam_ref.data());
                const T ctol = std::is_same_v<T, float> ? T(5e-3) : T(1e-7);
                for (int i = 0; i < model.nv(); ++i) {
                    expect_near(a_c[static_cast<std::size_t>(robot) * model.nv() + i],
                        a_ref[static_cast<std::size_t>(i)], ctol,
                        "simd placement constrained_aba a");
                }
                for (int i = 0; i < nc; ++i) {
                    expect_near(lam_c[static_cast<std::size_t>(robot) * nc + i],
                        lam_ref[static_cast<std::size_t>(i)], ctol,
                        "simd placement constrained_aba lam");
                }
            }
        }
    }

    template <class T, int Width> void test_placements_partial_translations_and_clear()
    {
        namespace simd = articulus::simd;
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch = 2 * Width + 1;
        const int bodies = model.num_bodies();
        const PlacementParameters<T> parameters = make_placement_parameters(model, batch, true);
        const Inputs<T> in(model, batch);

        // Verify upload order invariance (inertias then placements vs placements then inertias).
        simd::Workspace<T, Width> ws_ip(model, batch);
        ws_ip.upload_inertias(parameters.inertias);
        ws_ip.upload_placements(parameters.placements);
        ws_ip.upload_gravity(parameters.gravity);
        expect_results_near(batch_results(model, ws_ip, in), scalar_results(parameters.models, in));

        // Partial upload_placements + upload_translations preserving rotations.
        simd::Workspace<T, Width> ws(model, batch);
        const std::vector<int> robots { 0, Width, batch - 1 };
        std::vector<articulus::SE3<T>> some_placements;
        std::vector<articulus::Model<T>> expected(static_cast<std::size_t>(batch), model);
        for (const int robot : robots) {
            std::vector<articulus::SE3<T>> own(static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                own[static_cast<std::size_t>(body)]
                    = parameters.placements[static_cast<std::size_t>(robot) * bodies + body];
                some_placements.push_back(own[static_cast<std::size_t>(body)]);
            }
            expected[static_cast<std::size_t>(robot)] = model.with_placements(own);
        }
        ws.upload_placements(robots, some_placements);
        expect_results_near(batch_results(model, ws, in), scalar_results(expected, in));

        // Now upload_translations on one robot, preserving its custom rotations.
        std::vector<articulus::Vec3<T>> shifted(static_cast<std::size_t>(bodies));
        std::vector<articulus::SE3<T>> updated_pose
            = expected[static_cast<std::size_t>(Width)].placements();
        for (int body = 0; body < bodies; ++body) {
            shifted[static_cast<std::size_t>(body)]
                = updated_pose[static_cast<std::size_t>(body)].translation
                + articulus::Vec3<T> { T(0.05) * T(body), T(-0.02), T(0.03) };
            updated_pose[static_cast<std::size_t>(body)].translation
                = shifted[static_cast<std::size_t>(body)];
        }
        ws.upload_translations({ Width }, shifted);
        expected[static_cast<std::size_t>(Width)] = model.with_placements(updated_pose);
        expect_results_near(batch_results(model, ws, in), scalar_results(expected, in));

        // Clearing restores nominal model and frees bytes.
        ws.clear_parameter_overrides();
        expect(ws.parameter_override_bytes() == 0, "clearing placements frees bytes");
        const std::vector<articulus::Model<T>> nominal(static_cast<std::size_t>(batch), model);
        expect_results_near(batch_results(model, ws, in), scalar_results(nominal, in));
    }

    template <class T> void test_placements_invalid()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::simd::Workspace<T> workspace(model, 3);
        const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_placements(std::vector<articulus::SE3<T>>(1)); },
            "wrong placement count");
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_translations(std::vector<articulus::Vec3<T>>(1)); },
            "wrong translation count");
        std::vector<articulus::SE3<T>> placements(bodies * 3);
        for (int r = 0; r < 3; ++r) {
            for (std::size_t b = 0; b < bodies; ++b) {
                placements[static_cast<std::size_t>(r) * bodies + b]
                    = model.placement(static_cast<int>(b));
            }
        }
        placements[1].rotation = articulus::SO3<T>(articulus::Mat3<T>::identity() * T(2));
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_placements(placements); }, "non-orthonormal placement");
        placements[1] = model.placement(1);
        placements[1].translation.y = std::numeric_limits<T>::quiet_NaN();
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_placements(placements); }, "non-finite placement");
        std::vector<articulus::Vec3<T>> translations(bodies * 3);
        translations[1].z = std::numeric_limits<T>::infinity();
        expect_throws_as<std::invalid_argument>(
            [&] { workspace.upload_translations(translations); }, "non-finite translation");
        expect(workspace.parameter_override_bytes() == 0, "a rejected upload holds no memory");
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
        };
    }

} // namespace articulus_test::simd_parameters
