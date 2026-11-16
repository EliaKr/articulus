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

    // The batched JVPs, VJPs and dense Jacobians of integrate, difference and interpolate match the
    // scalar ones robot by robot, coordinate-major and robot-major, on a batch with a partial
    // trailing pack and a model with every joint type, a fixed and a mimic joint.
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

        // Robot-major: the states' own layout.
        {
            auto q_next = vectors(nq), dq_next = vectors(nv), q_bar = vectors(nv),
                 v_bar = vectors(nv), value = vectors(nv), tangent = vectors(nv),
                 from_bar = vectors(nv), to_bar = vectors(nv), q = vectors(nq), dq = vectors(nv);
            std::vector<T> alpha_bar(static_cast<std::size_t>(robots));
            namespace rm = articulus::simd::robot_major;
            rm::integrate_jvp(model, workspace, states.q_from.data(), states.v.data(), T(cd::dt),
                states.dq_from.data(), states.dv.data(), q_next.data(), dq_next.data());
            expect_rows(q_next, r.q_next, "robot-major integrate_jvp value");
            expect_rows(dq_next, r.dq_next, "robot-major integrate_jvp");
            rm::integrate(
                model, workspace, states.q_from.data(), states.v.data(), T(cd::dt), q_next.data());
            expect_rows(q_next, r.q_next, "robot-major integrate");
            rm::integrate_vjp(model, workspace, states.q_from.data(), states.v.data(), T(cd::dt),
                states.bar.data(), q_bar.data(), v_bar.data());
            expect_rows(q_bar, r.integrate_q_bar, "robot-major integrate_vjp q_bar");
            expect_rows(v_bar, r.integrate_v_bar, "robot-major integrate_vjp v_bar");
            rm::difference_jvp(model, workspace, states.q_from.data(), states.q_to.data(),
                states.dq_from.data(), states.dq_to.data(), value.data(), tangent.data());
            expect_rows(value, r.difference, "robot-major difference_jvp value");
            expect_rows(tangent, r.ddifference, "robot-major difference_jvp");
            rm::difference(
                model, workspace, states.q_from.data(), states.q_to.data(), value.data());
            expect_rows(value, r.difference, "robot-major difference");
            rm::difference_vjp(model, workspace, states.q_from.data(), states.q_to.data(),
                states.bar.data(), from_bar.data(), to_bar.data());
            expect_rows(from_bar, r.difference_from_bar, "robot-major difference_vjp q_from_bar");
            expect_rows(to_bar, r.difference_to_bar, "robot-major difference_vjp q_to_bar");
            rm::interpolate_jvp(model, workspace, states.q_from.data(), states.q_to.data(),
                T(cd::alpha), states.dq_from.data(), states.dq_to.data(), T(cd::dalpha), q.data(),
                dq.data());
            expect_rows(q, r.interpolated, "robot-major interpolate_jvp value");
            expect_rows(dq, r.dinterpolated, "robot-major interpolate_jvp");
            rm::interpolate(
                model, workspace, states.q_from.data(), states.q_to.data(), T(cd::alpha), q.data());
            expect_rows(q, r.interpolated, "robot-major interpolate");
            rm::interpolate_vjp(model, workspace, states.q_from.data(), states.q_to.data(),
                T(cd::alpha), states.bar.data(), from_bar.data(), to_bar.data(), alpha_bar.data());
            expect_rows(from_bar, r.interpolate_from_bar, "robot-major interpolate_vjp q_from_bar");
            expect_rows(to_bar, r.interpolate_to_bar, "robot-major interpolate_vjp q_to_bar");
            expect_rows(alpha_bar, r.alpha_bar, "robot-major interpolate_vjp alpha_bar");
        }

        // Coordinate-major, the batch's own layout, with the dense Jacobians.
        {
            const auto columns = [&](const std::vector<T>& rows, int dims) {
                return cd::coordinate_major(rows, robots, dims);
            };
            const auto q_from = columns(states.q_from, nq), q_to = columns(states.q_to, nq),
                       v = columns(states.v, nv), dq_from = columns(states.dq_from, nv),
                       dq_to = columns(states.dq_to, nv), dv = columns(states.dv, nv),
                       bar = columns(states.bar, nv);
            auto q_next = vectors(nq), dq_next = vectors(nv), q_bar = vectors(nv),
                 v_bar = vectors(nv), value = vectors(nv), tangent = vectors(nv),
                 from_bar = vectors(nv), to_bar = vectors(nv), q = vectors(nq), dq = vectors(nv),
                 first = vectors(nv * nv), second = vectors(nv * nv), third = vectors(nv);
            std::vector<T> alpha_bar(static_cast<std::size_t>(robots));
            const auto expect_columns
                = [&](const std::vector<T>& actual, const std::vector<T>& expected, int dims,
                      const std::string& message) {
                      expect_rows(cd::robot_major(actual, robots, dims), expected, message);
                  };
            articulus::simd::integrate_jvp(model, workspace, q_from.data(), v.data(), T(cd::dt),
                dq_from.data(), dv.data(), q_next.data(), dq_next.data());
            expect_columns(q_next, r.q_next, nq, "integrate_jvp value");
            expect_columns(dq_next, r.dq_next, nv, "integrate_jvp");
            articulus::simd::integrate_vjp(model, workspace, q_from.data(), v.data(), T(cd::dt),
                bar.data(), q_bar.data(), v_bar.data());
            expect_columns(q_bar, r.integrate_q_bar, nv, "integrate_vjp q_bar");
            expect_columns(v_bar, r.integrate_v_bar, nv, "integrate_vjp v_bar");
            articulus::simd::integrate_derivatives(
                model, workspace, q_from.data(), v.data(), T(cd::dt), first.data(), second.data());
            expect_columns(first, r.dq_next_dq, nv * nv, "integrate_derivatives d/dq");
            expect_columns(second, r.dq_next_dv, nv * nv, "integrate_derivatives d/dv");
            articulus::simd::difference_jvp(model, workspace, q_from.data(), q_to.data(),
                dq_from.data(), dq_to.data(), value.data(), tangent.data());
            expect_columns(value, r.difference, nv, "difference_jvp value");
            expect_columns(tangent, r.ddifference, nv, "difference_jvp");
            articulus::simd::difference_vjp(model, workspace, q_from.data(), q_to.data(),
                bar.data(), from_bar.data(), to_bar.data());
            expect_columns(from_bar, r.difference_from_bar, nv, "difference_vjp q_from_bar");
            expect_columns(to_bar, r.difference_to_bar, nv, "difference_vjp q_to_bar");
            articulus::simd::difference_derivatives(
                model, workspace, q_from.data(), q_to.data(), first.data(), second.data());
            expect_columns(first, r.dv_dq_from, nv * nv, "difference_derivatives d/dq_from");
            expect_columns(second, r.dv_dq_to, nv * nv, "difference_derivatives d/dq_to");
            articulus::simd::interpolate_jvp(model, workspace, q_from.data(), q_to.data(),
                T(cd::alpha), dq_from.data(), dq_to.data(), T(cd::dalpha), q.data(), dq.data());
            expect_columns(q, r.interpolated, nq, "interpolate_jvp value");
            expect_columns(dq, r.dinterpolated, nv, "interpolate_jvp");
            articulus::simd::interpolate_vjp(model, workspace, q_from.data(), q_to.data(),
                T(cd::alpha), bar.data(), from_bar.data(), to_bar.data(), alpha_bar.data());
            expect_columns(from_bar, r.interpolate_from_bar, nv, "interpolate_vjp q_from_bar");
            expect_columns(to_bar, r.interpolate_to_bar, nv, "interpolate_vjp q_to_bar");
            expect_rows(alpha_bar, r.alpha_bar, "interpolate_vjp alpha_bar");
            articulus::simd::interpolate_derivatives(model, workspace, q_from.data(), q_to.data(),
                T(cd::alpha), first.data(), second.data(), third.data());
            expect_columns(first, r.dq_dq_from, nv * nv, "interpolate_derivatives d/dq_from");
            expect_columns(second, r.dq_dq_to, nv * nv, "interpolate_derivatives d/dq_to");
            expect_columns(third, r.dq_dalpha, nv, "interpolate_derivatives d/dalpha");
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
