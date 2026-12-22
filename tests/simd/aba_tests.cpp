#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_aba
{

    template <class T, int Width> void test_free_floating_base_batch()
    {
        const articulus::Model<T> model = models::floating_hinge<T>();
        constexpr int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::BatchState<T> state(model, batch_size);
        std::vector<T> expected_tau(state.tau.size());
        std::vector<T> expected_a(state.a.size());
        std::vector<articulus::SE3<T>> expected_poses(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        articulus::Workspace<T> scalar_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q(static_cast<std::size_t>(nq));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> scalar_a(static_cast<std::size_t>(nv));
            articulus::zero(model, q.data());
            const T scale = T(environment + 1);
            const auto rotation = articulus::Quaternion<T>::exp(
                { T(0.03) * scale, T(-0.02) * scale, T(0.01) * scale });
            q[0] = rotation.w;
            q[1] = rotation.x;
            q[2] = rotation.y;
            q[3] = rotation.z;
            q[4] = T(0.1) * scale;
            q[5] = T(-0.05) * scale;
            q[6] = T(0.6) + T(0.02) * scale;
            q[7] = T(0.15) * scale;
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[coordinate] = T(0.02) * (T(coordinate) - T(2)) + T(0.003) * scale;
                a[coordinate] = T(-0.015) * (T(coordinate) - T(1)) + T(0.002) * scale;
                tau[coordinate] = T(0.06) * (T(coordinate) - T(3)) + T(0.01) * scale;
                state.v_of(environment)[coordinate] = v[coordinate];
                state.a_of(environment)[coordinate] = a[coordinate];
                state.tau_of(environment)[coordinate] = tau[coordinate];
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                state.q_of(environment)[coordinate] = q[coordinate];
            }

            const std::vector<T> input_tau = tau;
            std::vector<articulus::SE3<T>> poses(static_cast<std::size_t>(model.num_bodies()));
            articulus::forward_kinematics(model, scalar_workspace, q.data(), poses.data());
            articulus::rnea(model, scalar_workspace, q.data(), v.data(), a.data(), tau.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_tau[static_cast<std::size_t>(environment) * nv + coordinate]
                    = tau[coordinate];
            }
            articulus::aba(
                model, scalar_workspace, q.data(), v.data(), input_tau.data(), scalar_a.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_a[static_cast<std::size_t>(environment) * nv + coordinate]
                    = scalar_a[coordinate];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_poses[static_cast<std::size_t>(environment) * model.num_bodies() + body]
                    = poses[body];
            }
        }

        // Rebuild the independently prescribed torque input after the scalar
        // RNEA reference, since the SIMD RNEA output overwrites state.tau.
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                state.tau_of(environment)[coordinate]
                    = T(0.06) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SE3<T>> actual_body_poses(expected_poses.size());
        articulus::simd::forward_kinematics(
            model, workspace, state.q.data(), actual_body_poses.data());
        const T tolerance = std::is_same_v<T, float> ? T(7e-4) : T(7e-11);
        for (std::size_t index = 0; index < expected_poses.size(); ++index) {
            expect_pose_near(actual_body_poses[index], expected_poses[index], tolerance,
                "SIMD free-floating FK mismatch");
        }

        articulus::simd::rnea(
            model, workspace, state.q.data(), state.v.data(), state.a.data(), state.tau.data());
        for (std::size_t index = 0; index < state.tau.size(); ++index) {
            expect_near(state.tau[index], expected_tau[index], tolerance,
                "SIMD free-floating RNEA mismatch");
        }

        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                state.tau_of(environment)[coordinate]
                    = T(0.06) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
        }
        articulus::simd::aba(
            model, workspace, state.q.data(), state.v.data(), state.tau.data(), state.a.data());
        for (std::size_t index = 0; index < state.a.size(); ++index) {
            expect_near(
                state.a[index], expected_a[index], tolerance, "SIMD free-floating ABA mismatch");
        }
    }

    template <class T, int Width> void test_aba_positive_definite_edge_cases()
    {
        auto make_model = [](T mass) {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    mass, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            return model;
        };

        const int batch_size = Width + 1;
        {
            const T small_mass = articulus::math::constants<T>::epsilon * T(1024);
            const auto model = make_model(small_mass);
            articulus::BatchState<T> state(model, batch_size);
            articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
            articulus::simd::aba(
                model, workspace, state.q.data(), state.v.data(), state.tau.data(), state.a.data());
            for (const T value : state.a) {
                expect(
                    std::isfinite(value), "SIMD small positive-definite ABA returned non-finite");
            }
        }

        expect_throws_as<std::invalid_argument>(
            [&] { (void)make_model(T(-1)); }, "SIMD: negative mass accepted by add_body");
        {
            // An indefinite rotational inertia (positive mass) reaches the multi-DoF block.
            articulus::Model<T> model;
            model.add_root();
            model.add_body("indefinite_rotation", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(T(1), { T(0), T(0), T(0) },
                    articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))),
                articulus::JointInfo<T> { }, false);
            articulus::BatchState<T> state(model, batch_size);
            articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
            for (T& value : state.a) {
                value = T(555);
            }
            // A batched ABA does not throw for a numerical failure: every
            // robot of this (uniformly indefinite) batch is poisoned instead.
            articulus::simd::aba(
                model, workspace, state.q.data(), state.v.data(), state.tau.data(), state.a.data());
            for (const T value : state.a) {
                expect(std::isnan(value), "SIMD indefinite rotational inertia was accepted");
            }
        }
    }

    // Model builders for the scale-aware tolerance tests.
    template <class T> articulus::Model<T> make_light_link_model(T inertia_zz)
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("light", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(T(0.05), { T(0), T(0), T(0) },
                articulus::Mat3<T>(
                    inertia_zz, T(0), T(0), T(0), inertia_zz, T(0), T(0), T(0), inertia_zz)));
        return model;
    }

    template <class T> articulus::Model<T> make_singular_collinear_model()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("massless", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
        model.add_body("tip", 1, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T> {
                articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.3))), { T(0), T(0), T(0.3) } },
            articulus::SpatialInertia<T>::from_com(T(1), { T(0.1), T(0), T(0) },
                articulus::Mat3<T>(T(0.01), T(0), T(0), T(0), T(0.02), T(0), T(0), T(0), T(0.03))));
        return model;
    }

    // Light links must stay valid in float (the old absolute floor rejected
    // joint-space inertias below about 1.5e-5), including in the padded tail
    // lanes of a batch that is not a multiple of the lane width.
    template <class T, int Width> void test_aba_light_links()
    {
        const int batch_size = Width + 1;
        for (const double inertia_zz : { 1e-3, 1e-5, 1e-6, 1e-7 }) {
            const T izz = static_cast<T>(inertia_zz);
            const auto model = make_light_link_model<T>(izz);
            articulus::BatchState<T> state(model, batch_size);
            for (int robot = 0; robot < batch_size; ++robot) {
                state.tau_of(robot)[0] = T(1e-3);
            }
            articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
            articulus::simd::aba(
                model, workspace, state.q.data(), state.v.data(), state.tau.data(), state.a.data());
            const T expected = T(1e-3) / izz;
            for (int robot = 0; robot < batch_size; ++robot) {
                expect_near(state.a_of(robot)[0], expected, std::abs(expected) * T(1e-4),
                    "SIMD light-link ABA acceleration mismatch");
            }
        }
    }

    template <class T, int Width> void test_aba_singular_collinear_joints()
    {
        const int batch_size = Width + 1;
        const auto model = make_singular_collinear_model<T>();
        articulus::BatchState<T> state(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        for (T& value : state.a) {
            value = T(555);
        }
        articulus::simd::aba(
            model, workspace, state.q.data(), state.v.data(), state.tau.data(), state.a.data());
        // Every robot fails, and each robot's whole acceleration vector is NaN:
        // no joint keeps a stale (or plausible-looking) value.
        for (const T value : state.a) {
            expect(std::isnan(value), "SIMD singular collinear-joint model was accepted");
        }
    }

    template <class T> articulus::Model<T> make_three_link_chain()
    {
        articulus::Model<T> model;
        model.add_root();
        const articulus::Vec3<T> axes[3]
            = { { T(0), T(0), T(1) }, { T(0), T(1), T(0) }, { T(1), T(0), T(0) } };
        int parent = 0;
        for (int i = 0; i < 3; ++i) {
            parent = model.add_body("link" + std::to_string(i), parent,
                articulus::JointModel<T>::revolute(axes[i]),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0) } },
                articulus::SpatialInertia<T>::from_com(T(1), { T(0.15), T(0), T(0) },
                    articulus::Mat3<T>(
                        T(0.02), T(0), T(0), T(0), T(0.03), T(0), T(0), T(0), T(0.04))));
        }
        return model;
    }

    // One robot with a non-finite state must not disturb any other robot: the
    // healthy robots match scalar ABA, the failed ones are entirely NaN, no
    // call throws, and the outcome does not depend on the number of threads or
    // on where the bad robots sit relative to the packed lanes (first lane,
    // middle of a pack, and the padded tail).
    template <class T, int Width> void test_aba_failure_is_per_robot()
    {
        const auto model = make_three_link_chain<T>();
        const int batch = 2 * Width + 3;
        const std::vector<int> bad = { 0, Width + 1, batch - 1 };
        const auto is_bad
            = [&](int robot) { return std::find(bad.begin(), bad.end(), robot) != bad.end(); };

        articulus::BatchState<T> state(model, batch);
        for (int robot = 0; robot < batch; ++robot) {
            for (int c = 0; c < model.nq(); ++c) {
                state.q_of(robot)[c] = T(0.1) * T(c + 1) + T(0.01) * T(robot);
            }
            for (int c = 0; c < model.nv(); ++c) {
                state.v_of(robot)[c] = T(0.05) * T(c + 1);
                state.tau_of(robot)[c] = T(0.5) - T(0.02) * T(robot);
                state.a_of(robot)[c] = T(555);
            }
        }
        for (const int robot : bad) {
            // A NaN in the last joint reaches that robot's joint-space inertia.
            state.q_of(robot)[2] = std::numeric_limits<T>::quiet_NaN();
        }

        std::vector<std::vector<T>> reference(static_cast<std::size_t>(batch));
        articulus::Workspace<T> scalar_workspace(model);
        for (int robot = 0; robot < batch; ++robot) {
            if (is_bad(robot)) {
                continue;
            }
            std::vector<T> q(3), v(3), tau(3), a(3);
            for (int c = 0; c < 3; ++c) {
                q[c] = state.q_of(robot)[c];
                v[c] = state.v_of(robot)[c];
                tau[c] = state.tau_of(robot)[c];
            }
            articulus::aba(model, scalar_workspace, q.data(), v.data(), tau.data(), a.data());
            reference[static_cast<std::size_t>(robot)] = a;
        }

        const T relative = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);
        std::vector<T> first_run;
        for (const int threads : { 1, 2, 3 }) {
            articulus::BatchState<T> run = state;
            articulus::simd::Workspace<T, Width> workspace(model, batch, threads);
            articulus::simd::aba(
                model, workspace, run.q.data(), run.v.data(), run.tau.data(), run.a.data());
            for (int robot = 0; robot < batch; ++robot) {
                for (int c = 0; c < 3; ++c) {
                    const T value = run.a_of(robot)[c];
                    if (is_bad(robot)) {
                        expect(std::isnan(value), "failed robot has a non-NaN acceleration");
                    } else {
                        const T expected = reference[static_cast<std::size_t>(robot)][c];
                        expect_near(value, expected, relative * (T(1) + std::abs(expected)),
                            "healthy robot disturbed by a failed robot in the batch");
                    }
                }
            }
            if (first_run.empty()) {
                first_run = run.a;
            }
            for (std::size_t i = 0; i < run.a.size(); ++i) {
                expect(std::isnan(run.a[i]) == std::isnan(first_run[i])
                        && (std::isnan(run.a[i]) || run.a[i] == first_run[i]),
                    "SIMD ABA result depends on the thread count");
            }
        }
    }

    // Mixed failing + healthy lanes in the same SIMD pack via per-robot inertia overrides:
    // failing robots receive a singular (massless) leaf inertia, while neighboring lanes inside
    // the same SIMD pack keep varied valid inertias and must match scalar ABA cleanly.
    template <class T, int Width> void test_aba_mixed_pack_singular_inertia()
    {
        const auto model = make_three_link_chain<T>();
        const int bodies = model.num_bodies();
        const int batch = 2 * Width + 3;
        std::vector<int> bad = { 0, Width + 1, batch - 1 };
        if (Width > 1) {
            bad.push_back(1);
        }
        const auto is_bad
            = [&](int robot) { return std::find(bad.begin(), bad.end(), robot) != bad.end(); };

        articulus::BatchState<T> state(model, batch);
        std::vector<articulus::SpatialInertia<T>> inertias(
            static_cast<std::size_t>(bodies) * batch);
        std::vector<std::vector<T>> reference(static_cast<std::size_t>(batch));
        for (int robot = 0; robot < batch; ++robot) {
            for (int c = 0; c < 3; ++c) {
                state.q_of(robot)[c] = T(0.15) * T(c + 1) + T(0.02) * T(robot);
                state.v_of(robot)[c] = T(0.2) * T(c + 1) - T(0.03) * T(robot);
                state.tau_of(robot)[c] = T(0.6) - T(0.04) * T(robot) + T(0.1) * T(c);
                state.a_of(robot)[c] = T(555);
            }
            std::vector<articulus::SpatialInertia<T>> own(static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                own[static_cast<std::size_t>(body)]
                    = per_robot::varied_inertia(model.inertia()[body], body, robot);
                if (is_bad(robot) && body == bodies - 1) {
                    own[static_cast<std::size_t>(body)] = articulus::SpatialInertia<T> { };
                }
                inertias[static_cast<std::size_t>(robot) * bodies + body]
                    = own[static_cast<std::size_t>(body)];
            }
            if (!is_bad(robot)) {
                const articulus::Model<T> robot_model = model.with_inertias(own);
                articulus::Workspace<T> scalar_ws(robot_model);
                std::vector<T> a(3);
                articulus::aba(robot_model, scalar_ws, state.q_of(robot), state.v_of(robot),
                    state.tau_of(robot), a.data());
                reference[static_cast<std::size_t>(robot)] = a;
            }
        }

        const T relative = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);
        std::vector<T> first_run;
        for (const int threads : { 1, 2, 3 }) {
            articulus::BatchState<T> run = state;
            articulus::simd::Workspace<T, Width> workspace(model, batch, threads);
            workspace.upload_inertias(inertias);
            articulus::simd::aba(
                model, workspace, run.q.data(), run.v.data(), run.tau.data(), run.a.data());
            for (int robot = 0; robot < batch; ++robot) {
                for (int c = 0; c < 3; ++c) {
                    const T value = run.a_of(robot)[c];
                    if (is_bad(robot)) {
                        expect(std::isnan(value),
                            "SIMD singular-inertia robot has a non-NaN acceleration");
                    } else {
                        const T expected = reference[static_cast<std::size_t>(robot)][c];
                        expect_near(value, expected, relative * (T(1) + std::abs(expected)),
                            "SIMD healthy neighbor corrupted by singular-inertia lane");
                    }
                }
            }
            if (first_run.empty()) {
                first_run = run.a;
            }
            for (std::size_t i = 0; i < run.a.size(); ++i) {
                expect(std::isnan(run.a[i]) == std::isnan(first_run[i])
                        && (std::isnan(run.a[i]) || run.a[i] == first_run[i]),
                    "SIMD mixed-pack singular ABA result depends on thread count");
            }
        }
    }

    // High mass-ratio (1e4:1) chain with eccentric off-diagonal inertias at non-zero velocity.
    template <class T, int Width> void test_aba_high_mass_ratio_nonzero_velocity()
    {
        const auto model = models::high_mass_ratio_chain<T>();
        const int batch = Width + 3;
        articulus::BatchState<T> state(model, batch);
        for (int robot = 0; robot < batch; ++robot) {
            const T s = T(robot + 1);
            state.q_of(robot)[0] = T(0.35) + T(0.08) * s;
            state.q_of(robot)[1] = T(-0.45) + T(0.06) * s;
            state.q_of(robot)[2] = T(0.25) - T(0.05) * s;
            state.v_of(robot)[0] = T(1.2) - T(0.15) * s;
            state.v_of(robot)[1] = T(-1.8) + T(0.2) * s;
            state.v_of(robot)[2] = T(2.4) - T(0.25) * s;
            state.tau_of(robot)[0] = T(15) + T(1.5) * s;
            state.tau_of(robot)[1] = T(-2.5) + T(0.3) * s;
            state.tau_of(robot)[2] = T(0.02) * s;
        }
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        articulus::simd::aba(
            model, workspace, state.q.data(), state.v.data(), state.tau.data(), state.a.data());

        articulus::Workspace<T> scalar_ws(model);
        const T rel_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);
        for (int robot = 0; robot < batch; ++robot) {
            T expected_a[3] { };
            articulus::aba(model, scalar_ws, state.q_of(robot), state.v_of(robot),
                state.tau_of(robot), expected_a);
            T roundtrip_tau[3] { };
            articulus::rnea(model, scalar_ws, state.q_of(robot), state.v_of(robot),
                state.a_of(robot), roundtrip_tau);
            for (int c = 0; c < 3; ++c) {
                expect(std::isfinite(state.a_of(robot)[c]),
                    "SIMD 1e4:1 high mass-ratio ABA returned non-finite");
                expect_near(state.a_of(robot)[c], expected_a[c],
                    rel_tol * std::max(T(1), std::abs(expected_a[c])),
                    "SIMD 1e4:1 high mass-ratio ABA mismatch");
                expect_near(roundtrip_tau[c], state.tau_of(robot)[c],
                    rel_tol * std::max(T(1), std::abs(state.tau_of(robot)[c])),
                    "SIMD 1e4:1 high mass-ratio RNEA(ABA) roundtrip mismatch");
            }
        }
    }

    // Mimic model: ABA with an external force on the last body.
    template <class T, int Width> void test_mimic_aba(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int batch_size = Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<T> aba(static_cast<std::size_t>(nv) * batch_size);
        articulus::simd::aba(model, workspace, in.q.data(), in.v.data(), in.tau.data(),
            in.external.data(), aba.data());

        articulus::Workspace<T> scalar_workspace(model);
        std::vector<T> expected(aba.size());
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> lane(static_cast<std::size_t>(nv));
            articulus::aba(model, scalar_workspace, in.q_env[environment].data(),
                in.v_env[environment].data(), in.tau_env[environment].data(),
                in.external_env[environment].data(), lane.data());
            simd_mimic::scatter(expected, lane, batch_size, environment);
        }
        simd_mimic::expect_batched_near(aba, expected, "SIMD mimic ABA");
    }

    TestCases cases()
    {
        return {
            { "free_floating_base_batch<float, native>",
                [] {
                    test_free_floating_base_batch<float, articulus::simd::native_width_v<float>>();
                } },
            { "free_floating_base_batch<float, 1>",
                [] { test_free_floating_base_batch<float, 1>(); } },
            { "aba_positive_definite_edge_cases<float, native>",
                [] {
                    test_aba_positive_definite_edge_cases<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "aba_positive_definite_edge_cases<float, 1>",
                [] { test_aba_positive_definite_edge_cases<float, 1>(); } },
            { "free_floating_base_batch<double, native>",
                [] {
                    test_free_floating_base_batch<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "aba_positive_definite_edge_cases<double, native>",
                [] {
                    test_aba_positive_definite_edge_cases<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "aba_light_links<float, native>",
                [] { test_aba_light_links<float, articulus::simd::native_width_v<float>>(); } },
            { "aba_light_links<float, 1>", [] { test_aba_light_links<float, 1>(); } },
            { "aba_light_links<double, native>",
                [] { test_aba_light_links<double, articulus::simd::native_width_v<double>>(); } },
            { "aba_singular_collinear_joints<float, native>",
                [] {
                    test_aba_singular_collinear_joints<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "aba_singular_collinear_joints<float, 1>",
                [] { test_aba_singular_collinear_joints<float, 1>(); } },
            { "aba_singular_collinear_joints<double, native>",
                [] {
                    test_aba_singular_collinear_joints<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "aba_failure_is_per_robot<float, native>",
                [] {
                    test_aba_failure_is_per_robot<float, articulus::simd::native_width_v<float>>();
                } },
            { "aba_failure_is_per_robot<float, 1>",
                [] { test_aba_failure_is_per_robot<float, 1>(); } },
            { "aba_failure_is_per_robot<double, native>",
                [] {
                    test_aba_failure_is_per_robot<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "aba_failure_is_per_robot<double, 1>",
                [] { test_aba_failure_is_per_robot<double, 1>(); } },
            { "aba_mixed_pack_singular_inertia<float, native>",
                [] {
                    test_aba_mixed_pack_singular_inertia<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "aba_mixed_pack_singular_inertia<float, 1>",
                [] { test_aba_mixed_pack_singular_inertia<float, 1>(); } },
            { "aba_mixed_pack_singular_inertia<double, native>",
                [] {
                    test_aba_mixed_pack_singular_inertia<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "aba_high_mass_ratio_nonzero_velocity<float, native>",
                [] {
                    test_aba_high_mass_ratio_nonzero_velocity<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "aba_high_mass_ratio_nonzero_velocity<double, native>",
                [] {
                    test_aba_high_mass_ratio_nonzero_velocity<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "mimic<float, native>(1)",
                [] { test_mimic_aba<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] { test_mimic_aba<double, articulus::simd::native_width_v<double>>(1); } },
            { "mimic<double, native>(2)",
                [] { test_mimic_aba<double, articulus::simd::native_width_v<double>>(2); } },
            { "mimic<double, 1>(1)", [] { test_mimic_aba<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] { test_mimic_aba<float, articulus::simd::native_width_v<float>>(1, true); } },
            { "mimic<double, native>(2, true)",
                [] { test_mimic_aba<double, articulus::simd::native_width_v<double>>(2, true); } },
        };
    }

} // namespace articulus_test::simd_aba
