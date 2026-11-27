#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/simd/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration_jvp.hpp>
#include <articulus/algorithm/simd/configuration_vjp.hpp>
#include <articulus/simd.hpp>

#include <array>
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
#include "../support/configuration_derivative_cases.hpp"
#include "../support/models.hpp"
#include "../support/small_rotation_case.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_configuration
{

    // A batch of 2 * Width + 1 lanes (the first two at the edges of the rotation branch cut), with
    // the scalar integrate/difference/interpolate/distance results each SIMD lane must match.
    template <class T, int Width> struct ConfigurationStates
    {
        static constexpr int batch_size = 2 * Width + 1;
        std::vector<T> q;
        std::vector<T> v;
        std::vector<T> expected_next;
        std::vector<T> expected_difference;
        std::vector<T> expected_interpolation;
        std::vector<T> expected_distance;
    };

    template <class T, int Width>
    ConfigurationStates<T, Width> make_configuration_states(const articulus::Model<T>& model)
    {
        ConfigurationStates<T, Width> states;
        constexpr int batch_size = ConfigurationStates<T, Width>::batch_size;
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t q_count = static_cast<std::size_t>(nq) * batch_size;
        const std::size_t v_count = static_cast<std::size_t>(nv) * batch_size;
        auto& q = states.q;
        q.resize(q_count);
        auto& v = states.v;
        v.resize(v_count);
        auto& expected_next = states.expected_next;
        expected_next.resize(q_count);
        auto& expected_difference = states.expected_difference;
        expected_difference.resize(v_count);
        auto& expected_interpolation = states.expected_interpolation;
        expected_interpolation.resize(q_count);
        auto& expected_distance = states.expected_distance;
        expected_distance.resize(batch_size);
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
                q[static_cast<std::size_t>(environment) * nq + coordinate] = q_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(environment) * nv + coordinate] = v_lane[coordinate];
            }

            std::vector<T> next_lane(static_cast<std::size_t>(nq));
            articulus::integrate(model, q_lane.data(), v_lane.data(), T(0.025), next_lane.data());
            std::vector<T> difference_lane(static_cast<std::size_t>(nv));
            articulus::difference(model, q_lane.data(), next_lane.data(), difference_lane.data());
            std::vector<T> interpolation_lane(static_cast<std::size_t>(nq));
            articulus::interpolate(
                model, q_lane.data(), next_lane.data(), T(0.5), interpolation_lane.data());
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expected_next[static_cast<std::size_t>(environment) * nq + coordinate]
                    = next_lane[coordinate];
                expected_interpolation[static_cast<std::size_t>(environment) * nq + coordinate]
                    = interpolation_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_difference[static_cast<std::size_t>(environment) * nv + coordinate]
                    = difference_lane[coordinate];
            }
            expected_distance[environment]
                = articulus::distance(model, q_lane.data(), next_lane.data());
        }
        return states;
    }

    // Batched integrate and interpolate against the scalar lanes, up to the quaternion sign.
    template <class T, int Width>
    void test_integrate_and_interpolate(const articulus::Model<T>& model)
    {
        constexpr int batch_size = ConfigurationStates<T, Width>::batch_size;
        const auto states = make_configuration_states<T, Width>(model);
        const auto& q = states.q;
        const auto& v = states.v;
        const auto& expected_next = states.expected_next;
        const auto& expected_interpolation = states.expected_interpolation;
        const int nq = model.nq();
        const std::size_t q_count = static_cast<std::size_t>(model.nq()) * batch_size;
        const int so3 = model.q_index()[5];
        const int se3 = model.q_index()[7];
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual(q_count);
        articulus::simd::integrate(model, workspace, q.data(), v.data(), T(0.025), actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            T so3_dot { };
            T se3_dot { };
            for (int coordinate = 0; coordinate < 4; ++coordinate) {
                so3_dot += actual[static_cast<std::size_t>(environment) * nq + so3 + coordinate]
                    * expected_next[static_cast<std::size_t>(environment) * nq + so3 + coordinate];
                se3_dot += actual[static_cast<std::size_t>(environment) * nq + se3 + coordinate]
                    * expected_next[static_cast<std::size_t>(environment) * nq + se3 + coordinate];
            }
            const T so3_sign = so3_dot < T(0) ? T(-1) : T(1);
            const T se3_sign = se3_dot < T(0) ? T(-1) : T(1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                const T sign = coordinate >= so3 && coordinate < so3 + 4
                    ? so3_sign
                    : (coordinate >= se3 && coordinate < se3 + 4 ? se3_sign : T(1));
                expect_near(actual[static_cast<std::size_t>(environment) * nq + coordinate],
                    sign * expected_next[static_cast<std::size_t>(environment) * nq + coordinate],
                    T(3e-5), "SIMD configuration integrate mismatch");
            }
        }

        articulus::simd::interpolate(
            model, workspace, q.data(), expected_next.data(), T(0.5), actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            T so3_dot { };
            T se3_dot { };
            for (int coordinate = 0; coordinate < 4; ++coordinate) {
                so3_dot += actual[static_cast<std::size_t>(environment) * nq + so3 + coordinate]
                    * expected_interpolation[static_cast<std::size_t>(environment) * nq + so3
                        + coordinate];
                se3_dot += actual[static_cast<std::size_t>(environment) * nq + se3 + coordinate]
                    * expected_interpolation[static_cast<std::size_t>(environment) * nq + se3
                        + coordinate];
            }
            const T so3_sign = so3_dot < T(0) ? T(-1) : T(1);
            const T se3_sign = se3_dot < T(0) ? T(-1) : T(1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                const T sign = coordinate >= so3 && coordinate < so3 + 4
                    ? so3_sign
                    : (coordinate >= se3 && coordinate < se3 + 4 ? se3_sign : T(1));
                expect_near(actual[static_cast<std::size_t>(environment) * nq + coordinate],
                    sign
                        * expected_interpolation[static_cast<std::size_t>(environment) * nq
                            + coordinate],
                    T(3e-5), "SIMD configuration interpolate mismatch");
            }
        }
    }

    // Batched difference and distance against the scalar lanes.
    template <class T, int Width>
    void test_difference_and_distance(const articulus::Model<T>& model)
    {
        constexpr int batch_size = ConfigurationStates<T, Width>::batch_size;
        const auto states = make_configuration_states<T, Width>(model);
        const auto& q = states.q;
        const auto& expected_next = states.expected_next;
        const auto& expected_difference = states.expected_difference;
        const auto& expected_distance = states.expected_distance;
        const std::size_t v_count = static_cast<std::size_t>(model.nv()) * batch_size;
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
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
    }

    // Every lane of the batched zero and neutral configurations.
    template <class T, int Width> void test_zero_and_neutral(const articulus::Model<T>& model)
    {
        constexpr int batch_size = ConfigurationStates<T, Width>::batch_size;
        const int nq = model.nq();
        const std::size_t q_count = static_cast<std::size_t>(model.nq()) * batch_size;
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual(q_count);
        std::vector<T> expected_zero(static_cast<std::size_t>(nq));
        std::vector<T> expected_neutral(static_cast<std::size_t>(nq));
        articulus::zero(model, expected_zero.data());
        articulus::neutral(model, expected_neutral.data());
        articulus::simd::zero(model, workspace, actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expect_near(actual[static_cast<std::size_t>(environment) * nq + coordinate],
                    expected_zero[coordinate], T(3e-6), "SIMD zero configuration mismatch");
            }
        }
        articulus::simd::neutral(model, workspace, actual.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                expect_near(actual[static_cast<std::size_t>(environment) * nq + coordinate],
                    expected_neutral[coordinate], T(3e-6), "SIMD neutral configuration mismatch");
            }
        }
    }

    // Batched random configurations are valid, and validity rejects a non-unit quaternion.
    template <class T, int Width> void test_random_and_validity(const articulus::Model<T>& model)
    {
        constexpr int batch_size = ConfigurationStates<T, Width>::batch_size;
        const std::size_t q_count = static_cast<std::size_t>(model.nq()) * batch_size;
        const int so3 = model.q_index()[5];
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual(q_count);
        std::mt19937_64 generator(0x4d53494dULL);
        articulus::simd::random_configuration(model, workspace, generator, actual.data(), T(1));
        std::vector<std::uint8_t> valid(static_cast<std::size_t>(batch_size));
        articulus::simd::is_configuration_valid(model, workspace, actual.data(), valid.data());
        for (int environment = 0; environment < batch_size; ++environment) {
            if (valid[static_cast<std::size_t>(environment)] != 1) {
                throw std::runtime_error("SIMD random configuration is invalid");
            }
        }
        actual[static_cast<std::size_t>(so3)] = T(2);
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

    // Relative rotations at and just below pi take the packed SO(3) logarithm's near-pi branch,
    // which once returned the unit axis instead of axis * theta. Checked as a round trip
    // (integrate(q_from, difference(q_from, q_to)) == q_to), which does not depend on the sign
    // of the axis the logarithm picks at pi.
    template <class T, int Width> void test_near_pi_difference_round_trip()
    {
        const int batch = 2 * Width + 1;
        const auto model = make_small_rotation_model<T>();
        const int nq = model.nq();
        const int nv = model.nv();
        const T pi = articulus::math::constants<T>::pi;
        const T step = articulus::math::constants<T>::sqrt_epsilon;
        const auto axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();
        std::vector<T> q_from(static_cast<std::size_t>(nq) * batch);
        std::vector<T> q_to(q_from.size());
        for (int robot = 0; robot < batch; ++robot) {
            T* from = q_from.data() + static_cast<std::size_t>(robot) * nq;
            T* to = q_to.data() + static_cast<std::size_t>(robot) * nq;
            articulus::neutral(model, from);
            articulus::neutral(model, to);
            from[4] = T(0.1);
            from[5] = T(-0.2);
            from[6] = T(0.3);
            const auto rotation = articulus::Quaternion<T>::exp(axis * (pi - T(robot % 4) * step));
            to[0] = rotation.w;
            to[1] = rotation.x;
            to[2] = rotation.y;
            to[3] = rotation.z;
            to[4] = T(0.4);
            to[5] = T(0.5);
            to[6] = T(-0.6);
        }
        articulus::simd::Workspace<T, Width> workspace(model, batch, 1);
        std::vector<T> difference(static_cast<std::size_t>(nv) * batch);
        articulus::simd::difference(
            model, workspace, q_from.data(), q_to.data(), difference.data());
        const T tolerance = T(64) * step;
        for (int robot = 0; robot < batch; ++robot) {
            const T* from = q_from.data() + static_cast<std::size_t>(robot) * nq;
            const T* to = q_to.data() + static_cast<std::size_t>(robot) * nq;
            std::vector<T> back(static_cast<std::size_t>(nq));
            articulus::integrate(model, from,
                difference.data() + static_cast<std::size_t>(robot) * nv, T(1), back.data());
            const T dot = back[0] * to[0] + back[1] * to[1] + back[2] * to[2] + back[3] * to[3];
            expect_near(std::abs(dot), T(1), tolerance, "SIMD near-pi difference rotation");
            for (int coordinate = 4; coordinate < 7; ++coordinate) {
                expect_near(back[static_cast<std::size_t>(coordinate)], to[coordinate], tolerance,
                    "SIMD near-pi difference translation");
            }
        }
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
        const articulus::Model<T> model = models::joint_family_chain<T>();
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
                    if (batched[static_cast<std::size_t>(environment) * nq + coordinate]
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

    // The batched JVPs, VJPs and dense Jacobians of integrate, difference and interpolate match the
    // scalar ones robot by robot, on a batch with a partial trailing pack and a model with every
    // joint type, a fixed and a mimic joint.
    template <class T, int Width> void test_derivatives_match_scalar()
    {
        namespace cd = articulus_test::configuration_derivatives;
        const articulus::Model<T> model = cd::make_model<T>();
        const int robots = 2 * Width + 1;
        const auto states = cd::make_states<T>(robots, 0xba7c4U);
        const auto r = cd::scalar_results(model, states);
        const int nq = model.nq();
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-5) : T(1e-12);
        articulus::simd::Workspace<T, Width> workspace(model, robots, 2);
        const auto expect_rows = [&](const std::vector<T>& actual, const std::vector<T>& expected,
                                     const std::string& message) {
            expect(actual.size() == expected.size(), message + " size");
            for (std::size_t i = 0; i < actual.size(); ++i) {
                expect_near(
                    actual[i], expected[i], tolerance * (T(1) + std::abs(expected[i])), message);
            }
        };
        const auto vectors
            = [&](int dims) { return std::vector<T>(static_cast<std::size_t>(dims) * robots); };

        // The states' own arrays, robot-major, with the dense Jacobians.
        {
            auto q_next = vectors(nq), dq_next = vectors(nv), q_bar = vectors(nv),
                 v_bar = vectors(nv), value = vectors(nv), tangent = vectors(nv),
                 from_bar = vectors(nv), to_bar = vectors(nv), q = vectors(nq), dq = vectors(nv),
                 first = vectors(nv * nv), second = vectors(nv * nv), third = vectors(nv);
            std::vector<T> alpha_bar(static_cast<std::size_t>(robots));
            namespace simd = articulus::simd;
            simd::integrate_jvp(model, workspace, states.q_from.data(), states.v.data(), T(cd::dt),
                states.dq_from.data(), states.dv.data(), q_next.data(), dq_next.data());
            expect_rows(q_next, r.q_next, "integrate_jvp value");
            expect_rows(dq_next, r.dq_next, "integrate_jvp");
            simd::integrate(
                model, workspace, states.q_from.data(), states.v.data(), T(cd::dt), q_next.data());
            expect_rows(q_next, r.q_next, "integrate");
            simd::integrate_vjp(model, workspace, states.q_from.data(), states.v.data(), T(cd::dt),
                states.bar.data(), q_bar.data(), v_bar.data());
            expect_rows(q_bar, r.integrate_q_bar, "integrate_vjp q_bar");
            expect_rows(v_bar, r.integrate_v_bar, "integrate_vjp v_bar");
            simd::difference_jvp(model, workspace, states.q_from.data(), states.q_to.data(),
                states.dq_from.data(), states.dq_to.data(), value.data(), tangent.data());
            expect_rows(value, r.difference, "difference_jvp value");
            expect_rows(tangent, r.ddifference, "difference_jvp");
            simd::difference(
                model, workspace, states.q_from.data(), states.q_to.data(), value.data());
            expect_rows(value, r.difference, "difference");
            simd::difference_vjp(model, workspace, states.q_from.data(), states.q_to.data(),
                states.bar.data(), from_bar.data(), to_bar.data());
            expect_rows(from_bar, r.difference_from_bar, "difference_vjp q_from_bar");
            expect_rows(to_bar, r.difference_to_bar, "difference_vjp q_to_bar");
            simd::interpolate_jvp(model, workspace, states.q_from.data(), states.q_to.data(),
                T(cd::alpha), states.dq_from.data(), states.dq_to.data(), T(cd::dalpha), q.data(),
                dq.data());
            expect_rows(q, r.interpolated, "interpolate_jvp value");
            expect_rows(dq, r.dinterpolated, "interpolate_jvp");
            simd::interpolate(
                model, workspace, states.q_from.data(), states.q_to.data(), T(cd::alpha), q.data());
            expect_rows(q, r.interpolated, "interpolate");
            simd::interpolate_vjp(model, workspace, states.q_from.data(), states.q_to.data(),
                T(cd::alpha), states.bar.data(), from_bar.data(), to_bar.data(), alpha_bar.data());
            expect_rows(from_bar, r.interpolate_from_bar, "interpolate_vjp q_from_bar");
            expect_rows(to_bar, r.interpolate_to_bar, "interpolate_vjp q_to_bar");
            expect_rows(alpha_bar, r.alpha_bar, "interpolate_vjp alpha_bar");
            simd::integrate_derivatives(model, workspace, states.q_from.data(), states.v.data(),
                T(cd::dt), first.data(), second.data());
            expect_rows(first, r.dq_next_dq, "integrate_derivatives d/dq");
            expect_rows(second, r.dq_next_dv, "integrate_derivatives d/dv");
            simd::difference_derivatives(model, workspace, states.q_from.data(), states.q_to.data(),
                first.data(), second.data());
            expect_rows(first, r.dv_dq_from, "difference_derivatives d/dq_from");
            expect_rows(second, r.dv_dq_to, "difference_derivatives d/dq_to");
            simd::interpolate_derivatives(model, workspace, states.q_from.data(),
                states.q_to.data(), T(cd::alpha), first.data(), second.data(), third.data());
            expect_rows(first, r.dq_dq_from, "interpolate_derivatives d/dq_from");
            expect_rows(second, r.dq_dq_to, "interpolate_derivatives d/dq_to");
            expect_rows(third, r.dq_dalpha, "interpolate_derivatives d/dalpha");
        }
    }

    TestCases cases()
    {
        return {
            { "integrate_and_interpolate<float, native>",
                [] {
                    test_integrate_and_interpolate<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "integrate_and_interpolate<float, 1>",
                [] {
                    test_integrate_and_interpolate<float, 1>(models::joint_family_chain<float>());
                } },
            { "integrate_and_interpolate<double, native>",
                [] {
                    test_integrate_and_interpolate<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "difference_and_distance<float, native>",
                [] {
                    test_difference_and_distance<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "difference_and_distance<float, 1>",
                [] {
                    test_difference_and_distance<float, 1>(models::joint_family_chain<float>());
                } },
            { "difference_and_distance<double, native>",
                [] {
                    test_difference_and_distance<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "zero_and_neutral<float, native>",
                [] {
                    test_zero_and_neutral<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "zero_and_neutral<float, 1>",
                [] { test_zero_and_neutral<float, 1>(models::joint_family_chain<float>()); } },
            { "zero_and_neutral<double, native>",
                [] {
                    test_zero_and_neutral<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "random_and_validity<float, native>",
                [] {
                    test_random_and_validity<float, articulus::simd::native_width_v<float>>(
                        models::joint_family_chain<float>());
                } },
            { "random_and_validity<float, 1>",
                [] { test_random_and_validity<float, 1>(models::joint_family_chain<float>()); } },
            { "random_and_validity<double, native>",
                [] {
                    test_random_and_validity<double, articulus::simd::native_width_v<double>>(
                        models::joint_family_chain<double>());
                } },
            { "small_rotation_difference_accuracy<float, native>",
                [] {
                    test_small_rotation_difference_accuracy<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "small_rotation_difference_accuracy<float, 1>",
                [] { test_small_rotation_difference_accuracy<float, 1>(); } },
            { "small_rotation_difference_accuracy<double, native>",
                [] {
                    test_small_rotation_difference_accuracy<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "small_rotation_difference_accuracy<double, 1>",
                [] { test_small_rotation_difference_accuracy<double, 1>(); } },
            { "near_pi_difference_round_trip<float, native>",
                [] {
                    test_near_pi_difference_round_trip<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "near_pi_difference_round_trip<float, 1>",
                [] { test_near_pi_difference_round_trip<float, 1>(); } },
            { "near_pi_difference_round_trip<double, native>",
                [] {
                    test_near_pi_difference_round_trip<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "near_pi_difference_round_trip<double, 1>",
                [] { test_near_pi_difference_round_trip<double, 1>(); } },
            { "packed_quaternion_exp_accuracy<float, native>",
                [] {
                    test_packed_quaternion_exp_accuracy<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "packed_quaternion_exp_accuracy<float, 1>",
                [] { test_packed_quaternion_exp_accuracy<float, 1>(); } },
            { "packed_quaternion_exp_accuracy<double, native>",
                [] {
                    test_packed_quaternion_exp_accuracy<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "packed_quaternion_exp_accuracy<double, 1>",
                [] { test_packed_quaternion_exp_accuracy<double, 1>(); } },
            { "integrate_matches_reference<float, native>",
                [] {
                    test_integrate_matches_reference<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "integrate_matches_reference<float, 1>",
                [] { test_integrate_matches_reference<float, 1>(); } },
            { "integrate_matches_reference<double, native>",
                [] {
                    test_integrate_matches_reference<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "integrate_matches_reference<double, 1>",
                [] { test_integrate_matches_reference<double, 1>(); } },
            { "random_configuration_matches_scalar_sequence<float, native>",
                [] {
                    test_random_configuration_matches_scalar_sequence<float,
                        articulus::simd::native_width_v<float>>();
                } },
            { "random_configuration_matches_scalar_sequence<float, 1>",
                [] { test_random_configuration_matches_scalar_sequence<float, 1>(); } },
            { "random_configuration_matches_scalar_sequence<double, native>",
                [] {
                    test_random_configuration_matches_scalar_sequence<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "random_configuration_matches_scalar_sequence<double, 1>",
                [] { test_random_configuration_matches_scalar_sequence<double, 1>(); } },
            { "derivatives_match_scalar<float, native>",
                [] {
                    test_derivatives_match_scalar<float, articulus::simd::native_width_v<float>>();
                } },
            { "derivatives_match_scalar<float, 1>",
                [] { test_derivatives_match_scalar<float, 1>(); } },
            { "derivatives_match_scalar<double, native>",
                [] {
                    test_derivatives_match_scalar<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "derivatives_match_scalar<double, 1>",
                [] { test_derivatives_match_scalar<double, 1>(); } },
        };
    }

} // namespace articulus_test::simd_configuration
