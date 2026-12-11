#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/parameter_regressor.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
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
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
#include <articulus/simd.hpp>

#include <limits>
#include <random>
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

    template <class T, int Width>
    void test_parameter_derivatives_and_regressors(
        const articulus::Model<T>& base_model, bool with_constrained)
    {
        namespace simd = articulus::simd;
        using namespace articulus;
        const int B = 7; // non-multiple of AVX2 Width (4/8) to exercise tail lanes
        const int nq = base_model.nq();
        const int nv = base_model.nv();
        const int nb = base_model.num_bodies();

        // Build per-robot overrides (inertias, placements, gravity, armature, damping, friction).
        std::mt19937 rng(4242);
        std::uniform_real_distribution<double> u(-0.4, 0.4);

        std::vector<Model<T>> per_robot_models;
        per_robot_models.reserve(B);
        std::vector<SpatialInertia<T>> all_inertias(static_cast<std::size_t>(B) * nb);
        std::vector<SE3<T>> all_placements(static_cast<std::size_t>(B) * nb);
        std::vector<Vec3<T>> all_gravity(B);
        std::vector<T> all_arm(static_cast<std::size_t>(B) * nv);
        std::vector<T> all_damp(static_cast<std::size_t>(B) * nv);
        std::vector<T> all_fric(static_cast<std::size_t>(B) * nv);
        std::vector<T> all_fvel(static_cast<std::size_t>(B) * nv);

        for (int r = 0; r < B; ++r) {
            std::vector<SpatialInertia<T>> in_r = base_model.inertia();
            std::vector<SE3<T>> pl_r = base_model.placements();
            for (int b = 0; b < nb; ++b) {
                if (in_r[b].mass > T(0)) {
                    const T m = in_r[b].mass * T(1.0 + 0.15 * u(rng));
                    const Vec3<T> c = in_r[b].center
                        + Vec3<T> { T(0.02 * u(rng)), T(0.02 * u(rng)), T(0.02 * u(rng)) };
                    Mat3<T> Ic = in_r[b].inertia_com;
                    const T s = T(1.0 + 0.1 * u(rng));
                    for (int k = 0; k < 9; ++k) {
                        Ic.v[k] *= s;
                    }
                    in_r[b] = SpatialInertia<T>::from_com(m, c, Ic);
                }
                if (b > 0) {
                    pl_r[b] = SE3<T> { pl_r[b].rotation
                            * SO3<T>::exp({ T(0.06 * u(rng)), T(0.06 * u(rng)), T(0.06 * u(rng)) }),
                        pl_r[b].translation
                            + Vec3<T> { T(0.03 * u(rng)), T(0.03 * u(rng)), T(0.03 * u(rng)) } };
                }
                all_inertias[static_cast<std::size_t>(r) * nb + b] = in_r[b];
                all_placements[static_cast<std::size_t>(r) * nb + b] = pl_r[b];
            }
            all_gravity[r] = { T(0.3 * u(rng)), T(-0.2 * u(rng)), T(-9.81 + 0.4 * u(rng)) };
            std::vector<T> arm_r(nv), damp_r(nv), fric_r(nv), fvel_r(nv);
            for (int k = 0; k < nv; ++k) {
                arm_r[k] = T(0.04 + 0.02 * (r % 3) + 0.01 * k);
                damp_r[k] = T(0.12 + 0.03 * (r % 4) + 0.01 * k);
                fric_r[k] = T(0.08 + 0.02 * (r % 3));
                fvel_r[k] = T(0.15 + 0.04 * (r % 2));
                all_arm[static_cast<std::size_t>(r) * nv + k] = arm_r[k];
                all_damp[static_cast<std::size_t>(r) * nv + k] = damp_r[k];
                all_fric[static_cast<std::size_t>(r) * nv + k] = fric_r[k];
                all_fvel[static_cast<std::size_t>(r) * nv + k] = fvel_r[k];
            }
            Model<T> mr = base_model.with_inertias(in_r)
                              .with_placements(pl_r)
                              .with_gravity(all_gravity[r])
                              .with_armature(arm_r)
                              .with_damping(damp_r)
                              .with_friction(fric_r, fvel_r);
            per_robot_models.push_back(std::move(mr));
        }

        // Attach 2 threads to verify thread-safe cotangent accumulation/negation.
        simd::Workspace<T, Width> ws(base_model, B, 2);
        ws.upload_inertias(all_inertias);
        ws.upload_placements(all_placements);
        ws.upload_gravity(all_gravity);
        ws.upload_armature(all_arm);
        ws.upload_damping(all_damp);
        ws.upload_friction(all_fric, all_fvel);

        // Random batch states and tangents/cotangents.
        std::vector<T> q(static_cast<std::size_t>(B) * nq), v(static_cast<std::size_t>(B) * nv),
            a(static_cast<std::size_t>(B) * nv), tau(static_cast<std::size_t>(B) * nv);
        std::vector<T> dq(static_cast<std::size_t>(B) * nv), dv(static_cast<std::size_t>(B) * nv),
            da(static_cast<std::size_t>(B) * nv), dtau(static_cast<std::size_t>(B) * nv);
        std::vector<T> tau_bar(static_cast<std::size_t>(B) * nv),
            a_bar(static_cast<std::size_t>(B) * nv), qn_bar(static_cast<std::size_t>(B) * nv),
            vn_bar(static_cast<std::size_t>(B) * nv);
        for (int r = 0; r < B; ++r) {
            random_configuration(base_model, rng, q.data() + static_cast<std::size_t>(r) * nq);
        }
        auto fill_rand = [&](std::vector<T>& buf, double scale = 0.7) {
            for (T& x : buf) {
                x = T(scale * u(rng));
            }
        };
        fill_rand(v);
        fill_rand(a);
        fill_rand(tau);
        fill_rand(dq);
        fill_rand(dv);
        fill_rand(da);
        fill_rand(dtau);
        fill_rand(tau_bar);
        fill_rand(a_bar);
        fill_rand(qn_bar);
        fill_rand(vn_bar);

        std::vector<T> dm(static_cast<std::size_t>(B) * nb),
            dc(static_cast<std::size_t>(B) * nb * 3), dic(static_cast<std::size_t>(B) * nb * 6),
            dpi(static_cast<std::size_t>(B) * nb * 10), dpl(static_cast<std::size_t>(B) * nb * 6),
            dtr(static_cast<std::size_t>(B) * nb * 3), dg(static_cast<std::size_t>(B) * 3),
            darm(static_cast<std::size_t>(B) * nv), ddamp(static_cast<std::size_t>(B) * nv),
            dfric(static_cast<std::size_t>(B) * nv);
        fill_rand(dm, 0.1);
        fill_rand(dc, 0.05);
        fill_rand(dic, 0.02);
        fill_rand(dpi, 0.05);
        fill_rand(dpl, 0.08);
        fill_rand(dtr, 0.06);
        fill_rand(dg, 0.5);
        fill_rand(darm, 0.02);
        fill_rand(ddamp, 0.04);
        fill_rand(dfric, 0.03);

        const T tol = std::is_same_v<T, double> ? T(1e-10) : T(5e-4);
        const T c_tol = std::is_same_v<T, double> ? T(1e-7) : T(5e-3);

        auto expect_vec_near = [&](const std::vector<T>& actual, const std::vector<T>& expected,
                                   T t, const char* m) {
            for (std::size_t i = 0; i < actual.size(); ++i) {
                expect_near(actual[i], expected[i], t, m);
            }
        };

        // 1. RNEA & ABA JVP/VJP (physical + 6D placement, and standard + 3D translation)
        for (int mode = 0; mode < 2; ++mode) {
            ParameterTangents<T> pt;
            if (mode == 0) {
                pt.mass = dm.data();
                pt.com = dc.data();
                pt.inertia_com = dic.data();
                pt.placements = dpl.data();
            } else {
                pt.inertial_params = dpi.data();
                pt.translations = dtr.data();
            }
            pt.gravity = dg.data();
            pt.armature = darm.data();
            pt.damping = ddamp.data();
            pt.friction = dfric.data();

            std::vector<T> tau_out(B * nv), dtau_out(B * nv), a_out(B * nv), da_out(B * nv);
            simd::rnea_jvp(base_model, ws, q.data(), v.data(), a.data(), dq.data(), dv.data(),
                da.data(), pt, tau_out.data(), dtau_out.data());
            simd::aba_jvp(base_model, ws, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                dtau.data(), pt, a_out.data(), da_out.data());

            std::vector<T> r_qb(B * nv), r_vb(B * nv), r_ab(B * nv), r_tau(B * nv);
            std::vector<T> mb(B * nb, T(9)), cb(B * nb * 3, T(9)), icb(B * nb * 6, T(9)),
                pib(B * nb * 10, T(9)), plb(B * nb * 6, T(9)), trb(B * nb * 3, T(9)),
                gb(B * 3, T(9)), armb(B * nv, T(9)), dampb(B * nv, T(9)), fricb(B * nv, T(9));
            ParameterCotangents<T> pc { mb.data(), cb.data(), icb.data(), pib.data(), plb.data(),
                trb.data(), gb.data(), armb.data(), dampb.data(), fricb.data() };
            simd::rnea_vjp(base_model, ws, q.data(), v.data(), a.data(), tau_bar.data(),
                r_tau.data(), r_qb.data(), r_vb.data(), r_ab.data(), pc);

            std::vector<T> a_v(B * nv), a_tb(B * nv), a_qb(B * nv), a_vb(B * nv);
            std::vector<T> amb(B * nb, T(9)), acb(B * nb * 3, T(9)), aicb(B * nb * 6, T(9)),
                apib(B * nb * 10, T(9)), aplb(B * nb * 6, T(9)), atrb(B * nb * 3, T(9)),
                agb(B * 3, T(9)), aarmb(B * nv, T(9)), adampb(B * nv, T(9)), africb(B * nv, T(9));
            ParameterCotangents<T> apc { amb.data(), acb.data(), aicb.data(), apib.data(),
                aplb.data(), atrb.data(), agb.data(), aarmb.data(), adampb.data(), africb.data() };
            simd::aba_vjp(base_model, ws, q.data(), v.data(), tau.data(), a_bar.data(), a_v.data(),
                a_tb.data(), a_qb.data(), a_vb.data(), apc);

            for (int r = 0; r < B; ++r) {
                Workspace<T> sws(per_robot_models[r]);
                JvpWorkspace<T> sjvp(per_robot_models[r]);
                VjpWorkspace<T> svjp(per_robot_models[r]);
                ParameterTangents<T> spt = pt.at(r, nb, nv);
                std::vector<T> stau(nv), sdtau(nv), sa(nv), sda(nv);
                rnea_jvp(per_robot_models[r], sws, sjvp, q.data() + r * nq, v.data() + r * nv,
                    a.data() + r * nv, dq.data() + r * nv, dv.data() + r * nv, da.data() + r * nv,
                    spt, stau.data(), sdtau.data());
                aba_jvp(per_robot_models[r], sws, sjvp, q.data() + r * nq, v.data() + r * nv,
                    tau.data() + r * nv, dq.data() + r * nv, dv.data() + r * nv,
                    dtau.data() + r * nv, spt, sa.data(), sda.data());
                for (int k = 0; k < nv; ++k) {
                    expect_near(dtau_out[r * nv + k], sdtau[k], tol, "SIMD rnea_jvp param");
                    expect_near(da_out[r * nv + k], sda[k], tol, "SIMD aba_jvp param");
                }
                std::vector<T> sqb(nv), svb(nv), sab(nv), stb(nv);
                std::vector<T> smb(nb), scb(nb * 3), sicb(nb * 6), spib(nb * 10), splb(nb * 6),
                    strb(nb * 3), sgb(3), sarmb(nv), sdampb(nv), sfricb(nv);
                ParameterCotangents<T> spc { smb.data(), scb.data(), sicb.data(), spib.data(),
                    splb.data(), strb.data(), sgb.data(), sarmb.data(), sdampb.data(),
                    sfricb.data() };
                rnea_vjp(per_robot_models[r], sws, svjp, q.data() + r * nq, v.data() + r * nv,
                    a.data() + r * nv, tau_bar.data() + r * nv, stau.data(), sqb.data(), svb.data(),
                    sab.data(), spc);
                for (int b = 0; b < nb; ++b) {
                    expect_near(mb[r * nb + b], smb[b], tol, "SIMD rnea_vjp mass");
                    for (int c = 0; c < 6; ++c) {
                        expect_near(plb[(r * nb + b) * 6 + c], splb[b * 6 + c], tol,
                            "SIMD rnea_vjp placements");
                    }
                    for (int c = 0; c < 10; ++c) {
                        expect_near(pib[(r * nb + b) * 10 + c], spib[b * 10 + c], tol,
                            "SIMD rnea_vjp inertial_params");
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    expect_near(gb[r * 3 + c], sgb[c], tol, "SIMD rnea_vjp gravity");
                }
                for (int k = 0; k < nv; ++k) {
                    expect_near(armb[r * nv + k], sarmb[k], tol, "SIMD rnea_vjp armature");
                    expect_near(dampb[r * nv + k], sdampb[k], tol, "SIMD rnea_vjp damping");
                    expect_near(fricb[r * nv + k], sfricb[k], tol, "SIMD rnea_vjp friction");
                }

                aba_vjp(per_robot_models[r], sws, svjp, q.data() + r * nq, v.data() + r * nv,
                    tau.data() + r * nv, a_bar.data() + r * nv, sa.data(), stb.data(), sqb.data(),
                    svb.data(), spc);
                for (int b = 0; b < nb; ++b) {
                    expect_near(amb[r * nb + b], smb[b], tol, "SIMD aba_vjp mass");
                    for (int c = 0; c < 6; ++c) {
                        expect_near(aplb[(r * nb + b) * 6 + c], splb[b * 6 + c], tol,
                            "SIMD aba_vjp placements");
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    expect_near(agb[r * 3 + c], sgb[c], tol, "SIMD aba_vjp gravity");
                }
            }
        }

        // 2. Multi-tangent TangentGroup parity (K=3) for rnea, aba, step
        {
            constexpr int K = 3;
            std::vector<T> dq_g(B * K * nv), dv_g(B * K * nv), da_g(B * K * nv), dtau_g(B * K * nv),
                dm_g(B * K * nb), dpl_g(B * K * nb * 6), dg_g(B * K * 3), darm_g(B * K * nv);
            fill_rand(dq_g);
            fill_rand(dv_g);
            fill_rand(da_g);
            fill_rand(dtau_g);
            fill_rand(dm_g, 0.1);
            fill_rand(dpl_g, 0.08);
            fill_rand(dg_g, 0.5);
            fill_rand(darm_g, 0.02);
            ParameterTangents<T> pt_g;
            pt_g.mass = dm_g.data();
            pt_g.placements = dpl_g.data();
            pt_g.gravity = dg_g.data();
            pt_g.armature = darm_g.data();
            TangentGroup<T> tg(K);
            tg.with_dq(dq_g.data())
                .with_dv(dv_g.data())
                .with_da(da_g.data())
                .with_dtau(dtau_g.data())
                .with_parameters(pt_g);
            std::vector<T> tau_g(B * nv), dtau_out_g(B * K * nv), a_g(B * nv), da_out_g(B * K * nv);
            std::vector<T> qn_g(B * nq), vn_g(B * nv), dqn_g(B * K * nv), dvn_g(B * K * nv);
            const T dt = T(0.02);
            simd::rnea_jvp(
                base_model, ws, q.data(), v.data(), a.data(), tg, tau_g.data(), dtau_out_g.data());
            simd::aba_jvp(
                base_model, ws, q.data(), v.data(), tau.data(), tg, a_g.data(), da_out_g.data());
            simd::step_jvp(base_model, ws, q.data(), v.data(), tau.data(), tg, dt, qn_g.data(),
                vn_g.data(), dqn_g.data(), dvn_g.data());
            for (int r = 0; r < B; ++r) {
                Workspace<T> sws(per_robot_models[r]);
                JvpWorkspace<T> sjvp(per_robot_models[r]);
                for (int j = 0; j < K; ++j) {
                    const int row = r * K + j;
                    ParameterTangents<T> spt = pt_g.at(row, nb, nv);
                    std::vector<T> st(nv), sdt(nv), sa(nv), sda(nv), sqn(nq), svn(nv), sdqn(nv),
                        sdvn(nv);
                    rnea_jvp(per_robot_models[r], sws, sjvp, q.data() + r * nq, v.data() + r * nv,
                        a.data() + r * nv, dq_g.data() + row * nv, dv_g.data() + row * nv,
                        da_g.data() + row * nv, spt, st.data(), sdt.data());
                    aba_jvp(per_robot_models[r], sws, sjvp, q.data() + r * nq, v.data() + r * nv,
                        tau.data() + r * nv, dq_g.data() + row * nv, dv_g.data() + row * nv,
                        dtau_g.data() + row * nv, spt, sa.data(), sda.data());
                    step_jvp(per_robot_models[r], sws, sjvp, q.data() + r * nq, v.data() + r * nv,
                        tau.data() + r * nv, dq_g.data() + row * nv, dv_g.data() + row * nv,
                        dtau_g.data() + row * nv, spt, dt, sqn.data(), svn.data(), sdqn.data(),
                        sdvn.data());
                    for (int k = 0; k < nv; ++k) {
                        expect_near(dtau_out_g[row * nv + k], sdt[k], tol, "SIMD rnea TG param");
                        expect_near(da_out_g[row * nv + k], sda[k], tol, "SIMD aba TG param");
                        expect_near(dqn_g[row * nv + k], sdqn[k], tol, "SIMD step TG dq_next");
                        expect_near(dvn_g[row * nv + k], sdvn[k], tol, "SIMD step TG dv_next");
                    }
                }
            }
        }

        // 3. step_vjp parity
        {
            const T dt = T(0.02);
            std::vector<T> qn(B * nq), vn(B * nv), qb(B * nv), vb(B * nv), tb(B * nv);
            simd::step(base_model, ws, q.data(), v.data(), tau.data(), dt, qn.data(), vn.data());
            std::vector<T> mb(B * nb, T(5)), plb(B * nb * 6, T(5)), gb(B * 3, T(5)),
                armb(B * nv, T(5));
            ParameterCotangents<T> pc;
            pc.mass = mb.data();
            pc.placements = plb.data();
            pc.gravity = gb.data();
            pc.armature = armb.data();
            simd::step_vjp(base_model, ws, q.data(), v.data(), tau.data(), dt, vn.data(),
                qn_bar.data(), vn_bar.data(), qb.data(), vb.data(), tb.data(), pc);
            for (int r = 0; r < B; ++r) {
                Workspace<T> sws(per_robot_models[r]);
                VjpWorkspace<T> svjp(per_robot_models[r]);
                std::vector<T> sqb(nv), svb(nv), stb(nv), smb(nb), splb(nb * 6), sgb(3), sarmb(nv);
                ParameterCotangents<T> spc;
                spc.mass = smb.data();
                spc.placements = splb.data();
                spc.gravity = sgb.data();
                spc.armature = sarmb.data();
                step_vjp(per_robot_models[r], sws, svjp, q.data() + r * nq, v.data() + r * nv,
                    tau.data() + r * nv, dt, vn.data() + r * nv, qn_bar.data() + r * nv,
                    vn_bar.data() + r * nv, sqb.data(), svb.data(), stb.data(), spc);
                for (int b = 0; b < nb; ++b) {
                    expect_near(mb[r * nb + b], smb[b], tol, "SIMD step_vjp mass");
                    for (int c = 0; c < 6; ++c) {
                        expect_near(plb[(r * nb + b) * 6 + c], splb[b * 6 + c], tol,
                            "SIMD step_vjp placements");
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    expect_near(gb[r * 3 + c], sgb[c], tol, "SIMD step_vjp gravity");
                }
                for (int k = 0; k < nv; ++k) {
                    expect_near(armb[r * nv + k], sarmb[k], tol, "SIMD step_vjp armature");
                }
            }
        }

        // 4. Constrained ABA, impulse dynamics, and constrained_step (Direct & Recursive, incl.
        //    redundant contacts and applied contact forces!)
        if (with_constrained && base_model.num_frames() >= 2) {
            std::vector<Contact> specs = {
                { 0, ContactKind::Point, ReferenceFrame::World },
                { 0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
            };
            ContactSet<T> set(base_model, specs);
            const int m = set.force_dimension();
            std::vector<Contact> app_specs
                = { { 1, ContactKind::Point, ReferenceFrame::LocalWorldAligned } };
            ContactSet<T> app_set(base_model, app_specs);
            const int ma = app_set.force_dimension();
            std::vector<T> lam_bar(B * m), app_f(B * ma), app_df(B * ma), app_fbar(B * ma);
            fill_rand(lam_bar);
            fill_rand(app_f);
            fill_rand(app_df);
            ContactForces<T> applied { &app_set, app_f.data(), app_df.data(), app_fbar.data() };

            ParameterTangents<T> pt;
            pt.mass = dm.data();
            pt.placements = dpl.data();
            pt.gravity = dg.data();
            pt.armature = darm.data();
            pt.damping = ddamp.data();
            pt.friction = dfric.data();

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
                simd::constrained_aba_jvp(base_model, ws, set, q.data(), v.data(), tau.data(),
                    dq.data(), dv.data(), dtau.data(), pt, settings, ca.data(), clam.data(),
                    cda.data(), cdlam.data());

                std::vector<T> cqb(B * nv), cvb(B * nv), ctb(B * nv);
                std::vector<T> cmb(B * nb, T(3)), cplb(B * nb * 6, T(3)), cgb(B * 3, T(3)),
                    carmb(B * nv, T(3));
                ParameterCotangents<T> cpc;
                cpc.mass = cmb.data();
                cpc.placements = cplb.data();
                cpc.gravity = cgb.data();
                cpc.armature = carmb.data();
                simd::constrained_aba_vjp(base_model, ws, set, q.data(), v.data(), tau.data(),
                    a_bar.data(), lam_bar.data(), settings, ca.data(), clam.data(), cqb.data(),
                    cvb.data(), ctb.data(), cpc);

                std::vector<T> vp(B * nv), imp(B * m), dvp(B * nv), dimp(B * m);
                simd::impulse_dynamics_jvp(base_model, ws, set, q.data(), v.data(), restitution,
                    dq.data(), dv.data(), pt, settings, vp.data(), imp.data(), dvp.data(),
                    dimp.data());
                std::vector<T> iqb(B * nv), ivb(B * nv), imb(B * nb, T(3)), iplb(B * nb * 6, T(3)),
                    igb(B * 3, T(3)), iarmb(B * nv, T(3));
                ParameterCotangents<T> ipc;
                ipc.mass = imb.data();
                ipc.placements = iplb.data();
                ipc.gravity = igb.data();
                ipc.armature = iarmb.data();
                simd::impulse_dynamics_vjp(base_model, ws, set, q.data(), v.data(), restitution,
                    a_bar.data(), lam_bar.data(), settings, vp.data(), imp.data(), iqb.data(),
                    ivb.data(), ipc);

                std::vector<T> csqn(B * nq), csvn(B * nv), cslam(B * m), csdqn(B * nv),
                    csdvn(B * nv), csdlam(B * m);
                simd::constrained_step_jvp(base_model, ws, set, q.data(), v.data(), tau.data(),
                    dq.data(), dv.data(), dtau.data(), pt, dt, settings, csqn.data(), csvn.data(),
                    cslam.data(), csdqn.data(), csdvn.data(), csdlam.data(),
                    static_cast<const T*>(nullptr), &applied);
                std::vector<T> csmb(B * nb, T(3)), csplb(B * nb * 6, T(3));
                ParameterCotangents<T> cspc;
                cspc.mass = csmb.data();
                cspc.placements = csplb.data();
                simd::constrained_step_vjp(base_model, ws, set, q.data(), v.data(), tau.data(), dt,
                    csvn.data(), qn_bar.data(), vn_bar.data(), lam_bar.data(), settings,
                    cslam.data(), cqb.data(), cvb.data(), ctb.data(), cspc,
                    static_cast<const T*>(nullptr), &applied);

                for (int r = 0; r < B; ++r) {
                    Workspace<T> sws(per_robot_models[r]);
                    JvpWorkspace<T> sjvp(per_robot_models[r]);
                    VjpWorkspace<T> svjp(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], specs);
                    ContactSet<T> sapp_set(per_robot_models[r], app_specs);
                    std::vector<T> sfbar(ma);
                    ContactForces<T> s_app { &sapp_set, app_f.data() + r * ma,
                        app_df.data() + r * ma, sfbar.data() };
                    ParameterTangents<T> spt = pt.at(r, nb, nv);

                    std::vector<T> sa(nv), slam(m), sda(nv), sdlam(m);
                    constrained_aba_jvp(per_robot_models[r], sws, sjvp, sset, q.data() + r * nq,
                        v.data() + r * nv, tau.data() + r * nv, dq.data() + r * nv,
                        dv.data() + r * nv, dtau.data() + r * nv, spt, settings, sa.data(),
                        slam.data(), sda.data(), sdlam.data());
                    for (int k = 0; k < nv; ++k) {
                        expect_near(cda[r * nv + k], sda[k], c_tol, "SIMD constrained_aba da");
                    }
                    for (int c = 0; c < m; ++c) {
                        expect_near(cdlam[r * m + c], sdlam[c], c_tol, "SIMD constrained_aba dlam");
                    }

                    std::vector<T> sqb(nv), svb(nv), stb(nv), smb(nb), splb(nb * 6), sgb(3),
                        sarmb(nv);
                    ParameterCotangents<T> spc;
                    spc.mass = smb.data();
                    spc.placements = splb.data();
                    spc.gravity = sgb.data();
                    spc.armature = sarmb.data();
                    constrained_aba_vjp(per_robot_models[r], sws, svjp, sset, q.data() + r * nq,
                        v.data() + r * nv, tau.data() + r * nv, a_bar.data() + r * nv,
                        lam_bar.data() + r * m, settings, sa.data(), slam.data(), sqb.data(),
                        svb.data(), stb.data(), spc);
                    for (int b = 0; b < nb; ++b) {
                        expect_near(cmb[r * nb + b], smb[b], c_tol, "SIMD constrained_aba_vjp m");
                        for (int c = 0; c < 6; ++c) {
                            expect_near(cplb[(r * nb + b) * 6 + c], splb[b * 6 + c], c_tol,
                                "SIMD constrained_aba_vjp pl");
                        }
                    }

                    std::vector<T> svp(nv), simp(m), sdvp(nv), sdimp(m);
                    impulse_dynamics_jvp(per_robot_models[r], sws, sjvp, sset, q.data() + r * nq,
                        v.data() + r * nv, restitution, dq.data() + r * nv, dv.data() + r * nv, spt,
                        settings, svp.data(), simp.data(), sdvp.data(), sdimp.data());
                    for (int k = 0; k < nv; ++k) {
                        expect_near(dvp[r * nv + k], sdvp[k], c_tol, "SIMD impulse dv_plus");
                    }
                    impulse_dynamics_vjp(per_robot_models[r], sws, svjp, sset, q.data() + r * nq,
                        v.data() + r * nv, restitution, a_bar.data() + r * nv,
                        lam_bar.data() + r * m, settings, svp.data(), simp.data(), sqb.data(),
                        svb.data(), spc);
                    for (int b = 0; b < nb; ++b) {
                        expect_near(imb[r * nb + b], smb[b], c_tol, "SIMD impulse_vjp m");
                        for (int c = 0; c < 6; ++c) {
                            expect_near(iplb[(r * nb + b) * 6 + c], splb[b * 6 + c], c_tol,
                                "SIMD impulse_vjp pl");
                        }
                    }

                    std::vector<T> sqn(nq), svn(nv), sdqn(nv), sdvn(nv);
                    constrained_step_jvp(per_robot_models[r], sws, sjvp, sset, q.data() + r * nq,
                        v.data() + r * nv, tau.data() + r * nv, dq.data() + r * nv,
                        dv.data() + r * nv, dtau.data() + r * nv, spt, dt, settings, sqn.data(),
                        svn.data(), slam.data(), sdqn.data(), sdvn.data(), sdlam.data(),
                        static_cast<const T*>(nullptr), &s_app);
                    for (int k = 0; k < nv; ++k) {
                        expect_near(
                            csdqn[r * nv + k], sdqn[k], c_tol, "SIMD constrained_step dq_next");
                        expect_near(
                            csdvn[r * nv + k], sdvn[k], c_tol, "SIMD constrained_step dv_next");
                    }
                    constrained_step_vjp(per_robot_models[r], sws, svjp, sset, q.data() + r * nq,
                        v.data() + r * nv, tau.data() + r * nv, dt, svn.data(),
                        qn_bar.data() + r * nv, vn_bar.data() + r * nv, lam_bar.data() + r * m,
                        settings, slam.data(), sqb.data(), svb.data(), stb.data(), spc,
                        static_cast<const T*>(nullptr), &s_app);
                    for (int b = 0; b < nb; ++b) {
                        expect_near(csmb[r * nb + b], smb[b], c_tol, "SIMD constrained_step_vjp m");
                        for (int c = 0; c < 6; ++c) {
                            expect_near(csplb[(r * nb + b) * 6 + c], splb[b * 6 + c], c_tol,
                                "SIMD constrained_step_vjp pl");
                        }
                    }
                }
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
            simd::joint_torque_regressor(base_model, ws, q.data(), v.data(), a.data(), outs);

            std::vector<T> dg_standalone(static_cast<std::size_t>(B) * nv * 3, T(-888));
            simd::rnea_gravity_jacobian(base_model, ws, q.data(), dg_standalone.data());
            expect_vec_near(dg_standalone, dg_out, tol, "SIMD standalone gravity Jacobian");

            std::vector<T> da2(B * nv), dd2(B * nv), df2(B * nv);
            simd::rnea_joint_dynamics_jacobian(
                base_model, ws, v.data(), a.data(), da2.data(), dd2.data(), df2.data());
            expect_vec_near(da2, da_out, tol, "SIMD standalone armature Jacobian");
            expect_vec_near(dd2, dd_out, tol, "SIMD standalone damping Jacobian");
            expect_vec_near(df2, df_out, tol, "SIMD standalone friction Jacobian");

            for (int r = 0; r < B; ++r) {
                Workspace<T> sws(per_robot_models[r]);
                DerivativeWorkspace<T> sdws(per_robot_models[r]);
                std::vector<T> sY(nv * nb * 10), sPl(nv * nb * 6), sG(nv * 3), sArm(nv), sDamp(nv),
                    sFric(nv);
                ParameterRegressorOutputs<T> souts { sY.data(), sPl.data(), sG.data(), sArm.data(),
                    sDamp.data(), sFric.data() };
                joint_torque_regressor(per_robot_models[r], sws, sdws, q.data() + r * nq,
                    v.data() + r * nv, a.data() + r * nv, souts);
                for (int i = 0; i < nv * nb * 10; ++i) {
                    expect_near(Y[static_cast<std::size_t>(r) * nv * nb * 10 + i], sY[i], tol,
                        "SIMD joint_torque_regressor Y");
                }
                for (int i = 0; i < nv * nb * 6; ++i) {
                    expect_near(dpl_out[static_cast<std::size_t>(r) * nv * nb * 6 + i], sPl[i], tol,
                        "SIMD joint_torque_regressor placements");
                }
                for (int i = 0; i < nv * 3; ++i) {
                    expect_near(dg_out[static_cast<std::size_t>(r) * nv * 3 + i], sG[i], tol,
                        "SIMD joint_torque_regressor gravity");
                }
                for (int k = 0; k < nv; ++k) {
                    expect_near(da_out[r * nv + k], sArm[k], tol, "SIMD regressor armature");
                    expect_near(dd_out[r * nv + k], sDamp[k], tol, "SIMD regressor damping");
                    expect_near(df_out[r * nv + k], sFric[k], tol, "SIMD regressor friction");
                }
            }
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
