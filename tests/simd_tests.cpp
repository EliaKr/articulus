#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{

    template <class T> void expect_near(T actual, T expected, T tolerance, const char* message)
    {
        if (std::abs(actual - expected) > tolerance) {
            throw std::runtime_error(message);
        }
    }

    void expect(bool condition, const char* message)
    {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    template <class Function> void expect_throws(Function&& function, const char* message)
    {
        bool threw = false;
        try {
            function();
        } catch (const std::exception&) {
            threw = true;
        }
        expect(threw, message);
    }

    template <class T>
    void expect_pose_near(const articulus::SE3<T>& actual, const articulus::SE3<T>& expected,
        T tolerance, const char* message)
    {
        for (int entry = 0; entry < 9; ++entry) {
            expect_near(actual.rotation.matrix().v[entry], expected.rotation.matrix().v[entry],
                tolerance, message);
        }
        expect_near(actual.translation.x, expected.translation.x, tolerance, message);
        expect_near(actual.translation.y, expected.translation.y, tolerance, message);
        expect_near(actual.translation.z, expected.translation.z, tolerance, message);
    }

    template <class T>
    void expect_motion_near(const articulus::SpatialMotion<T>& actual,
        const articulus::SpatialMotion<T>& expected, T tolerance, const char* message)
    {
        expect_near(actual.angular.x, expected.angular.x, tolerance, message);
        expect_near(actual.angular.y, expected.angular.y, tolerance, message);
        expect_near(actual.angular.z, expected.angular.z, tolerance, message);
        expect_near(actual.linear.x, expected.linear.x, tolerance, message);
        expect_near(actual.linear.y, expected.linear.y, tolerance, message);
        expect_near(actual.linear.z, expected.linear.z, tolerance, message);
    }

    template <class T, int Width> void test_pack_arithmetic()
    {
        std::vector<T> input(static_cast<std::size_t>(Width));
        std::vector<T> output(static_cast<std::size_t>(Width));
        for (int lane = 0; lane < Width; ++lane) {
            input[static_cast<std::size_t>(lane)] = T(lane) + T(0.25);
        }
        const auto value = articulus::simd::Pack<T, Width>::load(input.data());
        const auto result = value * T(2) + T(1);
        result.store(output.data());
        for (int lane = 0; lane < Width; ++lane) {
            expect_near(output[static_cast<std::size_t>(lane)],
                input[static_cast<std::size_t>(lane)] * T(2) + T(1),
                T(10) * std::numeric_limits<T>::epsilon(), "SIMD pack arithmetic mismatch");
        }
    }

    template <class T, int Width> void test_pack_transcendental_math()
    {
        const T pi = articulus::math::constants<T>::pi;
        const T angles[8] = { T(0), T(0.125), T(-0.75), pi / T(2), -pi / T(2), pi - T(1e-4),
            -pi + T(1e-4), T(1000.25) };
        const T y_values[8] = { T(0), T(1), T(-1), T(1), T(-1), T(0.25), T(-0.25), T(3) };
        const T x_values[8] = { T(1), T(1), T(1), T(-1), T(-1), T(-0.5), T(-0.5), T(-7) };
        std::vector<T> input(static_cast<std::size_t>(Width));
        std::vector<T> y_input(static_cast<std::size_t>(Width));
        std::vector<T> x_input(static_cast<std::size_t>(Width));
        std::vector<T> sine(static_cast<std::size_t>(Width));
        std::vector<T> cosine(static_cast<std::size_t>(Width));
        std::vector<T> sincos_sine(static_cast<std::size_t>(Width));
        std::vector<T> sincos_cosine(static_cast<std::size_t>(Width));
        std::vector<T> tangent(static_cast<std::size_t>(Width));
        for (int lane = 0; lane < Width; ++lane) {
            input[static_cast<std::size_t>(lane)] = angles[lane % 8];
            y_input[static_cast<std::size_t>(lane)] = y_values[lane % 8];
            x_input[static_cast<std::size_t>(lane)] = x_values[lane % 8];
        }

        const auto packed_input = articulus::simd::Pack<T, Width>::load(input.data());
        articulus::math::sin(packed_input).store(sine.data());
        articulus::math::cos(packed_input).store(cosine.data());
        articulus::simd::Pack<T, Width> packed_sine;
        articulus::simd::Pack<T, Width> packed_cosine;
        articulus::math::sincos(packed_input, packed_sine, packed_cosine);
        packed_sine.store(sincos_sine.data());
        packed_cosine.store(sincos_cosine.data());
        articulus::math::atan2(articulus::simd::Pack<T, Width>::load(y_input.data()),
            articulus::simd::Pack<T, Width>::load(x_input.data()))
            .store(tangent.data());

        const T tolerance = std::is_same_v<T, float> ? T(3e-6) : T(3e-13);
        for (int lane = 0; lane < Width; ++lane) {
            using std::atan2;
            using std::cos;
            using std::sin;
            expect_near(sine[static_cast<std::size_t>(lane)],
                sin(input[static_cast<std::size_t>(lane)]), tolerance, "SIMD sine mismatch");
            expect_near(cosine[static_cast<std::size_t>(lane)],
                cos(input[static_cast<std::size_t>(lane)]), tolerance, "SIMD cosine mismatch");
            expect_near(sincos_sine[static_cast<std::size_t>(lane)],
                sin(input[static_cast<std::size_t>(lane)]), tolerance, "SIMD sincos sine mismatch");
            expect_near(sincos_cosine[static_cast<std::size_t>(lane)],
                cos(input[static_cast<std::size_t>(lane)]), tolerance,
                "SIMD sincos cosine mismatch");
            expect_near(tangent[static_cast<std::size_t>(lane)],
                atan2(y_input[static_cast<std::size_t>(lane)],
                    x_input[static_cast<std::size_t>(lane)]),
                tolerance, "SIMD atan2 mismatch");
        }
    }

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

    template <class T, int Width> void test_dynamics_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const int so3 = model.q_index()[3];
        const int se3 = model.q_index()[4];
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> accelerations(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> tau(static_cast<std::size_t>(nv) * batch_size);
        std::vector<articulus::SpatialForce<T>> external(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        std::vector<T> expected_tau(tau.size());
        std::vector<T> expected_accelerations(accelerations.size());
        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[model.q_index()[1]] = T(0.15) * scale;
            q_lane[model.q_index()[2]] = T(-0.04) * scale;
            const auto so3_rotation = articulus::Quaternion<T>::exp(rotation_axis * T(0.2) * scale);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            const auto se3_rotation
                = articulus::Quaternion<T>::exp(rotation_axis * T(-0.12) * scale);
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.08) * scale;
            q_lane[se3 + 5] = T(-0.06) * scale;
            q_lane[se3 + 6] = T(0.05) * scale;
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = T(0.03) * (T(coordinate) - T(4)) + T(0.002) * scale;
                a_lane[coordinate] = T(-0.02) * (T(coordinate) - T(2)) + T(0.001) * scale;
                tau_lane[coordinate] = T(0.07) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body]
                    = { { T(0.01) * scale * T(body + 1), T(-0.015) * T(body + 1), T(0.02) },
                          { T(-0.012) * scale, T(0.009) * T(body + 1), T(0.006) } };
                external[static_cast<std::size_t>(body) * batch_size + environment]
                    = external_lane[body];
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = v_lane[coordinate];
                accelerations[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = a_lane[coordinate];
                tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = tau_lane[coordinate];
            }

            std::vector<T> rnea_tau(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q_lane.data(), v_lane.data(), a_lane.data(),
                external_lane.data(), rnea_tau.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = rnea_tau[coordinate];
            }

            std::vector<T> aba_accelerations(static_cast<std::size_t>(nv));
            articulus::aba(model, reference_workspace, q_lane.data(), v_lane.data(),
                tau_lane.data(), external_lane.data(), aba_accelerations.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_accelerations[static_cast<std::size_t>(coordinate) * batch_size
                    + environment] = aba_accelerations[coordinate];
            }
        }

        // Rebuild the generalized-force input after generating the inverse-
        // dynamics reference, since ABA uses an independently prescribed tau.
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = T(0.07) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual_tau(tau.size());
        articulus::simd::rnea(model, workspace, q.data(), v.data(), accelerations.data(),
            external.data(), actual_tau.data());
        const T tolerance = std::is_same_v<T, float> ? T(5e-4) : T(5e-11);
        for (std::size_t index = 0; index < actual_tau.size(); ++index) {
            expect_near(actual_tau[index], expected_tau[index], tolerance, "SIMD RNEA mismatch");
        }

        std::vector<T> actual_accelerations(accelerations.size());
        articulus::simd::aba(model, workspace, q.data(), v.data(), tau.data(), external.data(),
            actual_accelerations.data());
        for (std::size_t index = 0; index < actual_accelerations.size(); ++index) {
            expect_near(actual_accelerations[index], expected_accelerations[index], tolerance,
                "SIMD ABA mismatch");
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
            expect_throws(
                [&] {
                    articulus::simd::aba(model, workspace, state.q.data(), state.v.data(),
                        state.tau.data(), state.a.data());
                },
                "SIMD indefinite translation inertia accepted");
        }
    }

    template <class T, int Width> void test_batch_facade(const articulus::Model<T>& model)
    {
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::BatchState<T> input(model, batch_size);
        std::vector<articulus::SpatialForce<T>> external(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                input.q_at(coordinate)[environment] = T(0.01) * scale * T(coordinate + 1);
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                input.v_at(coordinate)[environment] = T(0.02) * scale * T(coordinate - 2);
                input.a_at(coordinate)[environment] = T(-0.01) * scale * T(coordinate + 1);
                input.tau_at(coordinate)[environment] = T(0.03) * scale * T(coordinate - 1);
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external[static_cast<std::size_t>(body) * batch_size + environment]
                    = { { T(0.01) * scale, T(-0.02) * T(body + 1), T(0.03) },
                          { T(-0.015) * scale, T(0.01), T(0.02) * T(body + 1) } };
            }
        }

        articulus::simd::Batch<T, Width> batch(model, batch_size, 0);
        batch.upload_state(input);
        batch.upload_external_forces(external);
        articulus::simd::rnea(model, batch);

        articulus::BatchState<T> rnea_output(model, batch_size);
        batch.download_tau(rnea_output);
        articulus::Workspace<T> reference_workspace(model);
        const T tolerance = std::is_same_v<T, float> ? T(7e-4) : T(7e-11);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            std::vector<T> expected_tau(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = input.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = input.v_at(coordinate)[environment];
                a_lane[coordinate] = input.a_at(coordinate)[environment];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body]
                    = external[static_cast<std::size_t>(body) * batch_size + environment];
            }
            articulus::rnea(model, reference_workspace, q_lane.data(), v_lane.data(), a_lane.data(),
                external_lane.data(), expected_tau.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expect_near(rnea_output.tau_at(coordinate)[environment], expected_tau[coordinate],
                    tolerance, "SIMD Batch RNEA mismatch");
            }
        }

        batch.upload_tau(input);
        articulus::simd::aba(model, batch);
        articulus::BatchState<T> aba_output(model, batch_size);
        batch.download_accelerations(aba_output);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            std::vector<T> expected_a(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = input.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = input.v_at(coordinate)[environment];
                tau_lane[coordinate] = input.tau_at(coordinate)[environment];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body]
                    = external[static_cast<std::size_t>(body) * batch_size + environment];
            }
            articulus::aba(model, reference_workspace, q_lane.data(), v_lane.data(),
                tau_lane.data(), external_lane.data(), expected_a.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expect_near(aba_output.a_at(coordinate)[environment], expected_a[coordinate],
                    tolerance, "SIMD Batch ABA mismatch");
            }
        }

        articulus::simd::forward_kinematics(model, batch);
        std::vector<articulus::SE3<T>> actual_poses(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        batch.download_body_poses(actual_poses);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<articulus::SE3<T>> expected_poses(
                static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = input.q_at(coordinate)[environment];
            }
            articulus::forward_kinematics(
                model, reference_workspace, q_lane.data(), expected_poses.data());
            for (int body = 0; body < model.num_bodies(); ++body) {
                expect_pose_near(
                    actual_poses[static_cast<std::size_t>(body) * batch_size + environment],
                    expected_poses[body], tolerance, "SIMD Batch FK mismatch");
            }
        }
    }

    template <class T, int Width> void test_batch_view(const articulus::Model<T>& model)
    {
        constexpr int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                state.q_at(coordinate)[environment] = T(0.01) * scale * T(coordinate + 1);
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                state.v_at(coordinate)[environment] = T(0.02) * scale * T(coordinate - 2);
                state.a_at(coordinate)[environment] = T(-0.01) * scale * T(coordinate + 1);
                state.tau_at(coordinate)[environment] = T(0.03) * scale * T(coordinate - 1);
            }
        }

        const std::vector<T> input_tau = state.tau;
        std::vector<T> expected_tau(state.tau.size());
        std::vector<T> expected_accelerations(state.a.size());
        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = state.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = state.v_at(coordinate)[environment];
                a_lane[coordinate] = state.a_at(coordinate)[environment];
                tau_lane[coordinate]
                    = input_tau[static_cast<std::size_t>(coordinate) * batch_size + environment];
            }
            std::vector<T> scalar_tau(static_cast<std::size_t>(nv));
            std::vector<T> scalar_accelerations(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q_lane.data(), v_lane.data(), a_lane.data(),
                scalar_tau.data());
            articulus::aba(model, reference_workspace, q_lane.data(), v_lane.data(),
                tau_lane.data(), scalar_accelerations.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = scalar_tau[coordinate];
                expected_accelerations[static_cast<std::size_t>(coordinate) * batch_size
                    + environment] = scalar_accelerations[coordinate];
            }
        }

        articulus::simd::BatchView<T, Width> owning_batch(model, state, 2);
        if (owning_batch.q_data() != state.q.data() || owning_batch.v_data() != state.v.data()
            || owning_batch.a_data() != state.a.data()
            || owning_batch.tau_data() != state.tau.data()) {
            throw std::runtime_error("SIMD owning BatchView copied state storage");
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        articulus::simd::BatchView<T, Width> batch(model, workspace, state);
        articulus::simd::BatchView<T, Width> raw_batch(model, workspace, batch_size, state.q.data(),
            state.v.data(), state.a.data(), state.tau.data());
        if (batch.q_data() != state.q.data() || batch.v_data() != state.v.data()
            || batch.a_data() != state.a.data() || batch.tau_data() != state.tau.data()) {
            throw std::runtime_error("SIMD BatchView copied state storage");
        }
        if (&batch.workspace() != &workspace) {
            throw std::runtime_error("SIMD BatchView copied workspace storage");
        }

        articulus::simd::forward_kinematics(model, batch);
        articulus::simd::rnea(model, batch);
        const T tolerance = std::is_same_v<T, float> ? T(7e-4) : T(7e-11);
        for (std::size_t index = 0; index < state.tau.size(); ++index) {
            expect_near(
                state.tau[index], expected_tau[index], tolerance, "SIMD BatchView RNEA mismatch");
        }

        state.tau = input_tau;
        articulus::simd::aba(model, batch);
        for (std::size_t index = 0; index < state.a.size(); ++index) {
            expect_near(state.a[index], expected_accelerations[index], tolerance,
                "SIMD BatchView ABA mismatch");
        }

        articulus::simd::integrate(model, batch, T(0.01));
        std::vector<T> expected_zero(static_cast<std::size_t>(nq));
        articulus::zero(model, expected_zero.data());
        articulus::simd::zero(model, batch);
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                if (state.q_at(coordinate)[environment] != expected_zero[coordinate]) {
                    throw std::runtime_error("SIMD BatchView configuration output mismatch");
                }
            }
        }
    }

    template <class T, int Width> void test_fk_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();
        const int so3 = model.q_index()[5];
        const int se2 = model.q_index()[6];
        const int se3 = model.q_index()[7];
        const T pi = articulus::math::constants<T>::pi;
        const T edge_delta = T(4) * articulus::math::constants<T>::sqrt_epsilon;
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        articulus::Workspace<T> reference_workspace(model);
        std::vector<articulus::SE3<T>> expected_bodies(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        std::vector<articulus::SE3<T>> expected_frames(
            static_cast<std::size_t>(model.num_frames()) * batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[model.q_index()[1]] = T(0.1) * scale;
            q_lane[model.q_index()[2]] = T(-0.05) * scale;
            const T group_angle = environment == 0
                ? pi - edge_delta
                : (environment == 1 ? edge_delta : T(0.2) * scale);
            q_lane[model.q_index()[3]] = environment == 0 ? -group_angle : group_angle;
            q_lane[model.q_index()[4]] = environment == 0 ? group_angle : -group_angle;
            const auto so3_rotation = articulus::Quaternion<T>::exp(rotation_axis * group_angle);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            q_lane[se2] = T(0.03) * scale;
            q_lane[se2 + 1] = T(-0.02) * scale;
            q_lane[se2 + 2] = group_angle;
            const auto se3_rotation = articulus::Quaternion<T>::exp(
                rotation_axis * (environment == 0 ? -group_angle : group_angle));
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.05) * scale;
            q_lane[se3 + 5] = T(-0.03) * scale;
            q_lane[se3 + 6] = T(0.02) * scale;
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }

            std::vector<articulus::SE3<T>> body_poses(static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SE3<T>> frame_poses(
                static_cast<std::size_t>(model.num_frames()));
            articulus::forward_frame_kinematics(
                model, reference_workspace, q_lane.data(), body_poses.data(), frame_poses.data());
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_bodies[static_cast<std::size_t>(body) * batch_size + environment]
                    = body_poses[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frames[static_cast<std::size_t>(frame) * batch_size + environment]
                    = frame_poses[frame];
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SE3<T>> actual_bodies(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        std::vector<articulus::SE3<T>> actual_frames(
            static_cast<std::size_t>(model.num_frames()) * batch_size);
        articulus::simd::forward_kinematics(model, workspace, q.data(), actual_bodies.data());
        articulus::simd::update_frames(model, workspace, actual_frames.data());

        const T tolerance = std::is_same_v<T, float> ? T(5e-5) : T(2e-12);
        for (std::size_t index = 0; index < actual_bodies.size(); ++index) {
            expect_pose_near(actual_bodies[index], expected_bodies[index], tolerance,
                "SIMD FK body pose mismatch");
        }
        for (std::size_t index = 0; index < actual_frames.size(); ++index) {
            expect_pose_near(actual_frames[index], expected_frames[index], tolerance,
                "SIMD FK frame pose mismatch");
        }

        std::vector<articulus::SE3<T>> combined_bodies(actual_bodies.size());
        std::vector<articulus::SE3<T>> combined_frames(actual_frames.size());
        articulus::simd::forward_frame_kinematics(
            model, workspace, q.data(), combined_bodies.data(), combined_frames.data());
        for (std::size_t index = 0; index < combined_bodies.size(); ++index) {
            expect_pose_near(combined_bodies[index], expected_bodies[index], tolerance,
                "SIMD combined FK body pose mismatch");
        }
        for (std::size_t index = 0; index < combined_frames.size(); ++index) {
            expect_pose_near(combined_frames[index], expected_frames[index], tolerance,
                "SIMD combined FK frame pose mismatch");
        }
    }

    template <class T, int Width> void test_kinematics_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const int so3 = model.q_index()[5];
        const int se2 = model.q_index()[6];
        const int se3 = model.q_index()[7];
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();
        const std::size_t body_count = static_cast<std::size_t>(model.num_bodies()) * batch_size;
        const std::size_t frame_count = static_cast<std::size_t>(model.num_frames()) * batch_size;

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> a(static_cast<std::size_t>(nv) * batch_size);
        std::vector<articulus::SpatialMotion<T>> expected_body_velocities_local(body_count);
        std::vector<articulus::SpatialMotion<T>> expected_body_velocities_world(body_count);
        std::vector<articulus::SpatialMotion<T>> expected_frame_velocities_local(frame_count);
        std::vector<articulus::SpatialMotion<T>> expected_frame_velocities_world(frame_count);
        std::vector<articulus::SpatialMotion<T>> expected_body_accelerations_local(body_count);
        std::vector<articulus::SpatialMotion<T>> expected_body_accelerations_world(body_count);
        std::vector<articulus::SpatialMotion<T>> expected_frame_accelerations_local(frame_count);
        std::vector<articulus::SpatialMotion<T>> expected_frame_accelerations_world(frame_count);
        articulus::Workspace<T> reference_workspace(model);

        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[model.q_index()[1]] = T(0.04) * scale;
            q_lane[model.q_index()[2]] = T(-0.03) * scale;
            q_lane[model.q_index()[3]] = T(0.05) * scale;
            q_lane[model.q_index()[4]] = T(-0.06) * scale;
            const auto so3_rotation
                = articulus::Quaternion<T>::exp(rotation_axis * T(0.08) * scale);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            q_lane[se2] = T(0.02) * scale;
            q_lane[se2 + 1] = T(-0.01) * scale;
            q_lane[se2 + 2] = T(0.07) * scale;
            const auto se3_rotation
                = articulus::Quaternion<T>::exp(rotation_axis * T(-0.05) * scale);
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.03) * scale;
            q_lane[se3 + 5] = T(-0.02) * scale;
            q_lane[se3 + 6] = T(0.01) * scale;
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = T(0.015) * (T(coordinate) - T(3)) + T(0.002) * scale;
                a_lane[coordinate] = T(-0.011) * (T(coordinate) - T(2)) + T(0.001) * scale;
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = v_lane[coordinate];
                a[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = a_lane[coordinate];
            }

            std::vector<articulus::SpatialMotion<T>> body_velocities(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SpatialMotion<T>> frame_velocities(
                static_cast<std::size_t>(model.num_frames()));
            std::vector<articulus::SpatialMotion<T>> body_accelerations(
                static_cast<std::size_t>(model.num_bodies()));
            std::vector<articulus::SpatialMotion<T>> frame_accelerations(
                static_cast<std::size_t>(model.num_frames()));
            articulus::forward_frame_velocities(model, reference_workspace, q_lane.data(),
                v_lane.data(), body_velocities.data(), frame_velocities.data(),
                articulus::ReferenceFrame::Local);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_velocities_local[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_velocities[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_velocities_local[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_velocities[frame];
            }
            articulus::update_frame_velocities(model, reference_workspace, frame_velocities.data(),
                articulus::ReferenceFrame::World);
            articulus::forward_velocities(model, reference_workspace, q_lane.data(), v_lane.data(),
                body_velocities.data(), articulus::ReferenceFrame::World);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_velocities_world[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_velocities[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_velocities_world[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_velocities[frame];
            }
            articulus::forward_frame_accelerations(model, reference_workspace, q_lane.data(),
                v_lane.data(), a_lane.data(), body_accelerations.data(), frame_accelerations.data(),
                articulus::ReferenceFrame::Local);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_accelerations_local[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_accelerations[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_accelerations_local[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_accelerations[frame];
            }
            articulus::forward_frame_accelerations(model, reference_workspace, q_lane.data(),
                v_lane.data(), a_lane.data(), body_accelerations.data(), frame_accelerations.data(),
                articulus::ReferenceFrame::World);
            for (int body = 0; body < model.num_bodies(); ++body) {
                expected_body_accelerations_world[static_cast<std::size_t>(body) * batch_size
                    + environment] = body_accelerations[body];
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                expected_frame_accelerations_world[static_cast<std::size_t>(frame) * batch_size
                    + environment] = frame_accelerations[frame];
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<articulus::SpatialMotion<T>> actual_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> actual_frames(frame_count);
        articulus::simd::forward_frame_velocities(model, workspace, q.data(), v.data(),
            actual_bodies.data(), actual_frames.data(), articulus::ReferenceFrame::Local);
        const T tolerance = std::is_same_v<T, float> ? T(8e-5) : T(3e-12);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_velocities_local[index],
                tolerance, "SIMD body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_velocities_local[index],
                tolerance, "SIMD frame velocity mismatch");
        }

        articulus::simd::forward_frame_velocities(model, workspace, q.data(), v.data(),
            actual_bodies.data(), actual_frames.data(), articulus::ReferenceFrame::World);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_velocities_world[index],
                tolerance, "SIMD world body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_velocities_world[index],
                tolerance, "SIMD world frame velocity mismatch");
        }

        articulus::simd::forward_frame_accelerations(model, workspace, q.data(), v.data(), a.data(),
            actual_bodies.data(), actual_frames.data(), articulus::ReferenceFrame::Local);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(actual_bodies[index], expected_body_accelerations_local[index],
                tolerance, "SIMD body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(actual_frames[index], expected_frame_accelerations_local[index],
                tolerance, "SIMD frame acceleration mismatch");
        }

        articulus::BatchState<T> input(model, batch_size);
        input.q = q;
        input.v = v;
        input.a = a;
        articulus::simd::Batch<T, Width> batch(model, batch_size, 2);
        batch.upload_state(input);
        articulus::simd::forward_frame_velocities(model, batch);
        std::vector<articulus::SpatialMotion<T>> downloaded_bodies(body_count);
        std::vector<articulus::SpatialMotion<T>> downloaded_frames(frame_count);
        batch.download_body_velocities(downloaded_bodies);
        batch.download_frame_velocities(downloaded_frames);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(downloaded_bodies[index], expected_body_velocities_local[index],
                tolerance, "SIMD Batch body velocity mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(downloaded_frames[index], expected_frame_velocities_local[index],
                tolerance, "SIMD Batch frame velocity mismatch");
        }

        articulus::simd::forward_frame_accelerations(model, batch);
        batch.download_body_accelerations(downloaded_bodies, articulus::ReferenceFrame::World);
        batch.download_frame_accelerations(downloaded_frames, articulus::ReferenceFrame::World);
        for (std::size_t index = 0; index < body_count; ++index) {
            expect_motion_near(downloaded_bodies[index], expected_body_accelerations_world[index],
                tolerance, "SIMD Batch world body acceleration mismatch");
        }
        for (std::size_t index = 0; index < frame_count; ++index) {
            expect_motion_near(downloaded_frames[index], expected_frame_accelerations_world[index],
                tolerance, "SIMD Batch world frame acceleration mismatch");
        }
    }

    template <class T, int Width> void test_configuration_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t q_count = static_cast<std::size_t>(nq) * batch_size;
        const std::size_t v_count = static_cast<std::size_t>(nv) * batch_size;
        std::vector<T> q(q_count);
        std::vector<T> v(v_count);
        std::vector<T> expected_next(q_count);
        std::vector<T> expected_difference(v_count);
        std::vector<T> expected_interpolation(q_count);
        std::vector<T> expected_distance(batch_size);
        const int revolute = model.q_index()[1];
        const int prismatic = model.q_index()[2];
        const int continuous = model.q_index()[3];
        const int so2 = model.q_index()[4];
        const int so3 = model.q_index()[5];
        const int se2 = model.q_index()[6];
        const int se3 = model.q_index()[7];
        const T pi = articulus::math::constants<T>::pi;
        const T edge_delta = T(4) * articulus::math::constants<T>::sqrt_epsilon;
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();

        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[revolute] = T(0.1) * scale;
            q_lane[prismatic] = T(-0.05) * scale;
            const T group_angle = environment == 0
                ? pi - edge_delta
                : (environment == 1 ? edge_delta : T(0.2) * scale);
            q_lane[continuous] = environment == 0 ? -group_angle : group_angle;
            q_lane[so2] = environment == 0 ? group_angle : -group_angle;
            const auto so3_rotation = articulus::Quaternion<T>::exp(rotation_axis * group_angle);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            q_lane[se2] = T(0.03) * scale;
            q_lane[se2 + 1] = T(-0.02) * scale;
            q_lane[se2 + 2] = group_angle;
            const auto se3_rotation = articulus::Quaternion<T>::exp(
                rotation_axis * (environment == 0 ? -group_angle : group_angle));
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.05) * scale;
            q_lane[se3 + 5] = T(-0.03) * scale;
            q_lane[se3 + 6] = T(0.02) * scale;
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = T(0.01) * (T(coordinate) - T(5)) + T(0.001) * scale;
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = v_lane[coordinate];
            }

            std::vector<T> next_lane(static_cast<std::size_t>(nq));
            articulus::integrate(model, q_lane.data(), v_lane.data(), T(0.025), next_lane.data());
            std::vector<T> difference_lane(static_cast<std::size_t>(nv));
            articulus::difference(model, q_lane.data(), next_lane.data(), difference_lane.data());
            std::vector<T> interpolation_lane(static_cast<std::size_t>(nq));
            articulus::interpolate(
                model, q_lane.data(), next_lane.data(), T(0.5), interpolation_lane.data());
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expected_next[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = next_lane[coordinate];
                expected_interpolation[static_cast<std::size_t>(coordinate) * batch_size
                    + environment] = interpolation_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_difference[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = difference_lane[coordinate];
            }
            expected_distance[environment]
                = articulus::distance(model, q_lane.data(), next_lane.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual(q_count);
        articulus::simd::integrate(model, workspace, q.data(), v.data(), T(0.025), actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            T so3_dot { };
            T se3_dot { };
            for (int coordinate = 0; coordinate < 4; ++coordinate) {
                so3_dot
                    += actual[static_cast<std::size_t>(so3 + coordinate) * batch_size + environment]
                    * expected_next[static_cast<std::size_t>(so3 + coordinate) * batch_size
                        + environment];
                se3_dot
                    += actual[static_cast<std::size_t>(se3 + coordinate) * batch_size + environment]
                    * expected_next[static_cast<std::size_t>(se3 + coordinate) * batch_size
                        + environment];
            }
            const T so3_sign = so3_dot < T(0) ? T(-1) : T(1);
            const T se3_sign = se3_dot < T(0) ? T(-1) : T(1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                const T sign = coordinate >= so3 && coordinate < so3 + 4
                    ? so3_sign
                    : (coordinate >= se3 && coordinate < se3 + 4 ? se3_sign : T(1));
                expect_near(actual[static_cast<std::size_t>(coordinate) * batch_size + environment],
                    sign
                        * expected_next[static_cast<std::size_t>(coordinate) * batch_size
                            + environment],
                    T(3e-5), "SIMD configuration integrate mismatch");
            }
        }

        articulus::simd::interpolate(
            model, workspace, q.data(), expected_next.data(), T(0.5), actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            T so3_dot { };
            T se3_dot { };
            for (int coordinate = 0; coordinate < 4; ++coordinate) {
                so3_dot
                    += actual[static_cast<std::size_t>(so3 + coordinate) * batch_size + environment]
                    * expected_interpolation[static_cast<std::size_t>(so3 + coordinate) * batch_size
                        + environment];
                se3_dot
                    += actual[static_cast<std::size_t>(se3 + coordinate) * batch_size + environment]
                    * expected_interpolation[static_cast<std::size_t>(se3 + coordinate) * batch_size
                        + environment];
            }
            const T so3_sign = so3_dot < T(0) ? T(-1) : T(1);
            const T se3_sign = se3_dot < T(0) ? T(-1) : T(1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                const T sign = coordinate >= so3 && coordinate < so3 + 4
                    ? so3_sign
                    : (coordinate >= se3 && coordinate < se3 + 4 ? se3_sign : T(1));
                expect_near(actual[static_cast<std::size_t>(coordinate) * batch_size + environment],
                    sign
                        * expected_interpolation[static_cast<std::size_t>(coordinate) * batch_size
                            + environment],
                    T(3e-5), "SIMD configuration interpolate mismatch");
            }
        }

        std::vector<T> actual_difference(v_count);
        articulus::simd::difference(
            model, workspace, q.data(), expected_next.data(), actual_difference.data());
        for (std::size_t index = 0; index < v_count; ++index) {
            expect_near(actual_difference[index], expected_difference[index], T(3e-5),
                "SIMD configuration difference mismatch");
        }

        std::vector<T> actual_distance(static_cast<std::size_t>(batch_size));
        articulus::simd::distance(
            model, workspace, q.data(), expected_next.data(), actual_distance.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            expect_near(actual_distance[static_cast<std::size_t>(environment)],
                expected_distance[static_cast<std::size_t>(environment)], T(3e-5),
                "SIMD configuration distance mismatch");
        }

        std::vector<T> expected_zero(static_cast<std::size_t>(nq));
        std::vector<T> expected_neutral(static_cast<std::size_t>(nq));
        articulus::zero(model, expected_zero.data());
        articulus::neutral(model, expected_neutral.data());
        articulus::simd::zero(model, workspace, actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expect_near(actual[static_cast<std::size_t>(coordinate) * batch_size + environment],
                    expected_zero[coordinate], T(3e-6), "SIMD zero configuration mismatch");
            }
        }
        articulus::simd::neutral(model, workspace, actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expect_near(actual[static_cast<std::size_t>(coordinate) * batch_size + environment],
                    expected_neutral[coordinate], T(3e-6), "SIMD neutral configuration mismatch");
            }
        }

        std::mt19937_64 generator(0x4d53494dULL);
        articulus::simd::random_configuration(model, workspace, generator, actual.data(), T(1));
        std::vector<std::uint8_t> valid(static_cast<std::size_t>(batch_size));
        articulus::simd::is_configuration_valid(model, workspace, actual.data(), valid.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            if (valid[static_cast<std::size_t>(environment)] != 1) {
                throw std::runtime_error("SIMD random configuration is invalid");
            }
        }
        actual[static_cast<std::size_t>(so3) * batch_size] = T(2);
        articulus::simd::is_configuration_valid(model, workspace, actual.data(), valid.data());
        if (valid[0] != 0) {
            throw std::runtime_error("SIMD validity accepted an invalid quaternion");
        }
    }

} // namespace

int main()
{
    try {
        test_pack_arithmetic<float, articulus::simd::native_width_v<float>>();
        test_pack_arithmetic<double, articulus::simd::native_width_v<double>>();
        test_pack_transcendental_math<float, articulus::simd::native_width_v<float>>();
        test_pack_transcendental_math<double, articulus::simd::native_width_v<double>>();
        test_pack_transcendental_math<float, 1>();
        test_pack_transcendental_math<double, 1>();
        const articulus::Model<float> float_model = make_test_model<float>();
        test_configuration_batch<float, articulus::simd::native_width_v<float>>(float_model);
        test_configuration_batch<float, 1>(float_model);
        test_fk_batch<float, articulus::simd::native_width_v<float>>(float_model);
        test_fk_batch<float, 1>(float_model);
        test_kinematics_batch<float, articulus::simd::native_width_v<float>>(float_model);
        test_kinematics_batch<float, 1>(float_model);
        const articulus::Model<float> float_dynamics_model = make_dynamics_model<float>();
        test_dynamics_batch<float, articulus::simd::native_width_v<float>>(float_dynamics_model);
        test_dynamics_batch<float, 1>(float_dynamics_model);
        test_free_floating_base_batch<float, articulus::simd::native_width_v<float>>();
        test_free_floating_base_batch<float, 1>();
        test_aba_positive_definite_edge_cases<float, articulus::simd::native_width_v<float>>();
        test_aba_positive_definite_edge_cases<float, 1>();
        test_batch_facade<float, articulus::simd::native_width_v<float>>(float_dynamics_model);
        test_batch_view<float, articulus::simd::native_width_v<float>>(float_dynamics_model);
        const articulus::Model<double> double_model = make_test_model<double>();
        test_configuration_batch<double, articulus::simd::native_width_v<double>>(double_model);
        test_fk_batch<double, articulus::simd::native_width_v<double>>(double_model);
        test_kinematics_batch<double, articulus::simd::native_width_v<double>>(double_model);
        const articulus::Model<double> double_dynamics_model = make_dynamics_model<double>();
        test_dynamics_batch<double, articulus::simd::native_width_v<double>>(double_dynamics_model);
        test_free_floating_base_batch<double, articulus::simd::native_width_v<double>>();
        test_aba_positive_definite_edge_cases<double, articulus::simd::native_width_v<double>>();
        test_batch_facade<double, articulus::simd::native_width_v<double>>(double_dynamics_model);
        test_batch_view<double, articulus::simd::native_width_v<double>>(double_dynamics_model);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "articulus SIMD tests passed\n";
    return 0;
}
