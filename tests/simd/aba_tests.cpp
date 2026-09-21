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

namespace articulus_test::simd_aba
{

    template <class T> articulus::Model<T> make_test_model()
    {
        articulus::Model<T> model;
        model.add_root();
        articulus::JointInfo<T> bounded_revolute;
        bounded_revolute.limits.has_position_limits = true;
        bounded_revolute.limits.position_lower = T(-0.5);
        bounded_revolute.limits.position_upper = T(0.75);
        int parent = 0;
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T> { }, bounded_revolute);
        parent = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ T(1), T(0), T(0) }),
            articulus::SE3<T>::identity());
        parent = model.add_body("continuous", parent,
            articulus::JointModel<T>::continuous_rotation({ T(0), T(1), T(0) }),
            articulus::SE3<T>::identity());
        parent = model.add_body(
            "so2", parent, articulus::JointModel<T>::so2(), articulus::SE3<T>::identity());
        parent = model.add_body(
            "so3", parent, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        parent = model.add_body(
            "se2", parent, articulus::JointModel<T>::se2(), articulus::SE3<T>::identity());
        const int se3 = model.add_body(
            "se3", parent, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        model.add_frame("root_marker", 0,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
                { T(0.2), T(-0.1), T(0.3) } });
        model.add_frame("tool", se3,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.35))),
                { T(-0.15), T(0.25), T(0.1) } });
        return model;
    }

    template <class T> articulus::SpatialInertia<T> make_test_inertia(T scale)
    {
        return { T(1) * scale, { T(0.03), T(-0.02), T(0.04) },
            { T(0.2) * scale, T(0), T(0), T(0), T(0.25) * scale, T(0), T(0), T(0),
                T(0.3) * scale } };
    }

    template <class T> articulus::Model<T> make_free_floating_model()
    {
        articulus::Model<T> model;
        const auto base_inertia
            = articulus::SpatialInertia<T>::from_com(T(4.0), { T(0.08), T(-0.04), T(0.12) },
                { T(0.7), T(0.01), T(0.02), T(0.01), T(0.8), T(0.03), T(0.02), T(0.03), T(0.9) });
        const int base = model.add_free_floating_base("base", base_inertia);
        model.add_body("hinge", base, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>::identity(), { T(0.35), T(0), T(0.15) } },
            make_test_inertia<T>(T(1.2)));
        model.set_gravity({ T(0.4), T(-0.7), T(-9.6) });
        return model;
    }

    template <class T> articulus::Model<T> make_dynamics_model()
    {
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.1))),
                { T(0.2), T(0.1), T(-0.05) } },
            make_test_inertia<T>(T(1)));
        parent = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ T(1), T(1), T(0) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.15))),
                { T(0.4), T(-0.1), T(0.2) } },
            make_test_inertia<T>(T(1.2)));
        parent = model.add_body("so3", parent, articulus::JointModel<T>::so3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.2))),
                { T(-0.1), T(0.3), T(0.15) } },
            make_test_inertia<T>(T(0.8)));
        model.add_body("se3", parent, articulus::JointModel<T>::se3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(-0.25))),
                { T(0.15), T(0.05), T(0.25) } },
            make_test_inertia<T>(T(1.5)));
        model.set_gravity({ T(0.4), T(-0.2), T(-9.7) });
        return model;
    }

    template <class T, int Width> void test_free_floating_base_batch()
    {
        const articulus::Model<T> model = make_free_floating_model<T>();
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
                state.v_at(coordinate)[environment] = v[coordinate];
                state.a_at(coordinate)[environment] = a[coordinate];
                state.tau_at(coordinate)[environment] = tau[coordinate];
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                state.q_at(coordinate)[environment] = q[coordinate];
            }

            const std::vector<T> input_tau = tau;
            std::vector<articulus::SE3<T>> poses(static_cast<std::size_t>(model.num_bodies()));
            articulus::forward_kinematics(model, scalar_workspace, q.data(), poses.data());
            articulus::rnea(model, scalar_workspace, q.data(), v.data(), a.data(), tau.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = tau[coordinate];
            }
            articulus::aba(
                model, scalar_workspace, q.data(), v.data(), input_tau.data(), scalar_a.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_a[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = scalar_a[coordinate];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_poses[static_cast<std::size_t>(body) * batch_size + environment]
                    = poses[body];
            }
        }

        // Rebuild the independently prescribed torque input after the scalar
        // RNEA reference, since the SIMD RNEA output overwrites state.tau.
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                state.tau_at(coordinate)[environment]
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
                state.tau_at(coordinate)[environment]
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

        {
            const auto model = make_model(T(-1));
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
                expect(std::isnan(value), "SIMD indefinite translation inertia was accepted");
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
                state.tau_at(0)[robot] = T(1e-3);
            }
            articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
            articulus::simd::aba(
                model, workspace, state.q.data(), state.v.data(), state.tau.data(), state.a.data());
            const T expected = T(1e-3) / izz;
            for (int robot = 0; robot < batch_size; ++robot) {
                expect_near(state.a_at(0)[robot], expected, std::abs(expected) * T(1e-4),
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
                state.q_at(c)[robot] = T(0.1) * T(c + 1) + T(0.01) * T(robot);
            }
            for (int c = 0; c < model.nv(); ++c) {
                state.v_at(c)[robot] = T(0.05) * T(c + 1);
                state.tau_at(c)[robot] = T(0.5) - T(0.02) * T(robot);
                state.a_at(c)[robot] = T(555);
            }
        }
        for (const int robot : bad) {
            // A NaN in the last joint reaches that robot's joint-space inertia.
            state.q_at(2)[robot] = std::numeric_limits<T>::quiet_NaN();
        }

        std::vector<std::vector<T>> reference(static_cast<std::size_t>(batch));
        articulus::Workspace<T> scalar_workspace(model);
        for (int robot = 0; robot < batch; ++robot) {
            if (is_bad(robot)) {
                continue;
            }
            std::vector<T> q(3), v(3), tau(3), a(3);
            for (int c = 0; c < 3; ++c) {
                q[c] = state.q_at(c)[robot];
                v[c] = state.v_at(c)[robot];
                tau[c] = state.tau_at(c)[robot];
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
                    const T value = run.a_at(c)[robot];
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

    void run()
    {
        test_free_floating_base_batch<float, articulus::simd::native_width_v<float>>();
        test_free_floating_base_batch<float, 1>();
        test_aba_positive_definite_edge_cases<float, articulus::simd::native_width_v<float>>();
        test_aba_positive_definite_edge_cases<float, 1>();
        test_free_floating_base_batch<double, articulus::simd::native_width_v<double>>();
        test_aba_positive_definite_edge_cases<double, articulus::simd::native_width_v<double>>();
        test_aba_light_links<float, articulus::simd::native_width_v<float>>();
        test_aba_light_links<float, 1>();
        test_aba_light_links<double, articulus::simd::native_width_v<double>>();
        test_aba_singular_collinear_joints<float, articulus::simd::native_width_v<float>>();
        test_aba_singular_collinear_joints<float, 1>();
        test_aba_singular_collinear_joints<double, articulus::simd::native_width_v<double>>();
        test_aba_failure_is_per_robot<float, articulus::simd::native_width_v<float>>();
        test_aba_failure_is_per_robot<float, 1>();
        test_aba_failure_is_per_robot<double, articulus::simd::native_width_v<double>>();
        test_aba_failure_is_per_robot<double, 1>();
    }

} // namespace articulus_test::simd_aba
