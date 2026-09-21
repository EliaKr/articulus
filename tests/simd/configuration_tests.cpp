#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/small_rotation_case.hpp"

namespace articulus_test::simd_configuration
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
            q_lane[se2] = group_angle;
            q_lane[se2 + 1] = T(0.03) * scale;
            q_lane[se2 + 2] = T(-0.02) * scale;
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

    // The packed SE(3)/SE(2) logarithms must be as accurate as the scalar ones
    // (a few eps against a long-double reference), including for a batch that
    // is not a multiple of the lane width. The packed code once evaluated
    // 1 - cos(theta), which loses about 200 float eps near 1.7 degrees.
    template <class T, int Width> void test_small_rotation_difference_accuracy()
    {
        const int batch = 2 * Width + 3;
        const auto model = make_small_rotation_model<T>();
        const auto reference = make_small_rotation_case<T>(batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch, 1);
        std::vector<T> difference(static_cast<std::size_t>(reference.nv) * batch);
        articulus::simd::difference(
            model, workspace, reference.q_from.data(), reference.q_to.data(), difference.data());
        expect_small_rotation_result(difference, reference, "SIMD difference()");
    }

    // The packed quaternion exponential must be accurate at every angle. Its
    // small-angle branch once normalized (1, w/2), which is only right to
    // O(theta^2): up to ~300 double eps just below the cutoff. The reference is an
    // independent long-double sin/cos evaluation.
    template <class T, int Width> void test_packed_quaternion_exp_accuracy()
    {
        using LD = long double;
        using P = articulus::simd::Pack<T, Width>;
        const LD eps = std::numeric_limits<T>::epsilon();
        std::mt19937_64 generator(41);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        for (const double angle : { 1e-6, 1e-5, 3e-5, 6e-5, 1e-4, 1.2e-4, 2e-4, 1e-3, 1e-2, 0.0186,
                 0.03, 0.05, 0.1, 1.0, 3.0 }) {
            for (int trial = 0; trial < 50; ++trial) {
                std::array<T, Width> x { };
                std::array<T, Width> y { };
                std::array<T, Width> z { };
                for (int lane = 0; lane < Width; ++lane) {
                    articulus::Vec3<double> axis { uniform(generator), uniform(generator),
                        uniform(generator) };
                    axis = axis.normalized();
                    x[static_cast<std::size_t>(lane)] = static_cast<T>(axis.x * angle);
                    y[static_cast<std::size_t>(lane)] = static_cast<T>(axis.y * angle);
                    z[static_cast<std::size_t>(lane)] = static_cast<T>(axis.z * angle);
                }
                const auto q = articulus::simd::detail::packed_quaternion_exp<T, Width>(
                    { P::load(x.data()), P::load(y.data()), P::load(z.data()) });
                std::array<T, Width> w_out { };
                std::array<T, Width> x_out { };
                std::array<T, Width> y_out { };
                std::array<T, Width> z_out { };
                q.w.store(w_out.data());
                q.x.store(x_out.data());
                q.y.store(y_out.data());
                q.z.store(z_out.data());
                for (int lane = 0; lane < Width; ++lane) {
                    const std::size_t i = static_cast<std::size_t>(lane);
                    const LD wx = x[i];
                    const LD wy = y[i];
                    const LD wz = z[i];
                    const LD theta = std::sqrt(wx * wx + wy * wy + wz * wz);
                    const LD half = theta / 2;
                    const LD expected[4] = { std::cos(half), wx * std::sin(half) / theta,
                        wy * std::sin(half) / theta, wz * std::sin(half) / theta };
                    const T actual[4] = { w_out[i], x_out[i], y_out[i], z_out[i] };
                    for (int k = 0; k < 4; ++k) {
                        expect(std::fabs(static_cast<LD>(actual[k]) - expected[k]) <= LD(8) * eps,
                            "packed quaternion exp inaccurate (angle " + std::to_string(angle)
                                + ")");
                    }
                }
            }
        }
    }

    // The packed integration must give the same quaternion coefficients as the
    // long-double scalar reference for both representatives of each rotation and
    // steps up to 5 rad. The scalar free-joint integrate once disagreed with the
    // packed one on the sign in about 40% of states.
    template <class T, int Width> void test_integrate_matches_reference()
    {
        const int batch = 2 * Width + 3;
        const auto model = make_small_rotation_model<T>();
        const auto reference = make_integrate_case<T>(batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch, 1);
        std::vector<T> next(static_cast<std::size_t>(reference.nq) * batch);
        articulus::simd::integrate(
            model, workspace, reference.q.data(), reference.v.data(), reference.dt, next.data());
        expect_integrate_result(next, reference, "SIMD integrate()");
    }

    // The batched sampler draws robot by robot, joint by joint, so a given seed
    // must reproduce the scalar sampler's configurations exactly, including in a
    // trailing partial pack, and the validity check must agree with the scalar one.
    template <class T, int Width> void test_random_configuration_matches_scalar_sequence()
    {
        const articulus::Model<T> model = make_test_model<T>();
        const int nq = model.nq();
        for (const int batch_size : { 1, Width, Width + 1, 3 * Width + 2 }) {
            articulus::simd::Workspace<T, Width> workspace(model, batch_size, 1);
            std::vector<T> batched(static_cast<std::size_t>(nq) * batch_size);
            std::mt19937_64 batched_generator(0xC0FFEEULL + batch_size);
            articulus::simd::random_configuration(
                model, workspace, batched_generator, batched.data(), T(2));

            std::mt19937_64 scalar_generator(0xC0FFEEULL + batch_size);
            std::vector<T> scalar(static_cast<std::size_t>(nq));
            std::vector<std::uint8_t> valid(static_cast<std::size_t>(batch_size));
            articulus::simd::is_configuration_valid(model, workspace, batched.data(), valid.data());
            for (int environment = 0; environment < batch_size; ++environment) {
                articulus::random_configuration(model, scalar_generator, scalar.data(), T(2));
                for (int coordinate = 0; coordinate < nq; ++coordinate) {
                    if (batched[static_cast<std::size_t>(coordinate) * batch_size + environment]
                        != scalar[static_cast<std::size_t>(coordinate)]) {
                        throw std::runtime_error(
                            "SIMD random configuration differs from the scalar sequence");
                    }
                }
                const std::uint8_t expected
                    = articulus::is_configuration_valid(model, scalar.data()) ? 1 : 0;
                if (valid[static_cast<std::size_t>(environment)] != expected) {
                    throw std::runtime_error("SIMD validity differs from the scalar check");
                }
            }
        }
    }

    void run()
    {
        const articulus::Model<float> model = make_test_model<float>();
        test_configuration_batch<float, articulus::simd::native_width_v<float>>(model);
        test_configuration_batch<float, 1>(model);
        const articulus::Model<double> double_model = make_test_model<double>();
        test_configuration_batch<double, articulus::simd::native_width_v<double>>(double_model);
        test_small_rotation_difference_accuracy<float, articulus::simd::native_width_v<float>>();
        test_small_rotation_difference_accuracy<float, 1>();
        test_small_rotation_difference_accuracy<double, articulus::simd::native_width_v<double>>();
        test_small_rotation_difference_accuracy<double, 1>();
        test_packed_quaternion_exp_accuracy<float, articulus::simd::native_width_v<float>>();
        test_packed_quaternion_exp_accuracy<double, articulus::simd::native_width_v<double>>();
        test_packed_quaternion_exp_accuracy<float, 1>();
        test_packed_quaternion_exp_accuracy<double, 1>();
        test_integrate_matches_reference<float, articulus::simd::native_width_v<float>>();
        test_integrate_matches_reference<float, 1>();
        test_integrate_matches_reference<double, articulus::simd::native_width_v<double>>();
        test_integrate_matches_reference<double, 1>();
        test_random_configuration_matches_scalar_sequence<float,
            articulus::simd::native_width_v<float>>();
        test_random_configuration_matches_scalar_sequence<float, 1>();
        test_random_configuration_matches_scalar_sequence<double,
            articulus::simd::native_width_v<double>>();
        test_random_configuration_matches_scalar_sequence<double, 1>();
    }

} // namespace articulus_test::simd_configuration
