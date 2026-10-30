#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_configuration
{

    void test_configuration_algorithms()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();

        articulus::JointInfo<T> bounded_revolute;
        bounded_revolute.limits.has_position_limits = true;
        bounded_revolute.limits.position_lower = -0.5;
        bounded_revolute.limits.position_upper = 0.75;
        int parent = 0;
        const int revolute = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T> { }, bounded_revolute);
        parent = revolute;
        const int prismatic = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ 1.0, 0.0, 0.0 }), articulus::SE3<T>::identity());
        parent = prismatic;
        const int continuous = model.add_body("continuous", parent,
            articulus::JointModel<T>::continuous_rotation({ 0.0, 1.0, 0.0 }),
            articulus::SE3<T>::identity());
        parent = continuous;
        const int so2 = model.add_body(
            "so2", parent, articulus::JointModel<T>::so2(), articulus::SE3<T>::identity());
        parent = so2;
        const int so3 = model.add_body(
            "so3", parent, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        parent = so3;
        const int se2 = model.add_body(
            "se2", parent, articulus::JointModel<T>::se2(), articulus::SE3<T>::identity());
        parent = se2;
        const int se3 = model.add_body(
            "se3", parent, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        (void)se3;

        std::mt19937_64 generator(0x5a17c9e3ULL);
        std::vector<T> q(model.nq());
        std::vector<T> next(model.nq());
        std::vector<T> midpoint(model.nq());
        std::vector<T> delta(model.nv());
        std::vector<T> half_delta(model.nv());
        std::vector<T> v(model.nv());

        articulus::neutral(model, q.data());
        expect(
            articulus::is_configuration_valid(model, q.data()), "neutral configuration is invalid");
        expect_near(q[model.q_index()[revolute]], 0.125, 1e-14, "neutral revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "neutral SO(3) configuration");

        articulus::zero(model, q.data());
        expect_near(q[model.q_index()[revolute]], 0.0, 1e-14, "zero revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "zero SO(3) configuration");
        expect(articulus::is_configuration_valid(model, q.data()),
            "zero configuration is invalid as a manifold value");

        model.zero_configuration(q.data());
        expect_near(q[model.q_index()[revolute]], 0.0, 1e-14, "Model zero revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "Model zero SO(3) configuration");

        model.neutral_configuration(q.data());
        expect(articulus::is_configuration_valid(model, q.data()),
            "Model neutral configuration is invalid");
        expect_near(
            q[model.q_index()[revolute]], 0.125, 1e-14, "Model neutral revolute configuration");

        const auto check_one_sided_neutral
            = [](T bound, bool lower_bound, T expected, const char* message) {
                  articulus::Model<T> one_sided_model;
                  one_sided_model.add_root();
                  articulus::JointInfo<T> limit;
                  limit.limits.has_position_limits = true;
                  const T unbounded = std::numeric_limits<T>::max();
                  if (lower_bound) {
                      limit.limits.position_lower = bound;
                      limit.limits.position_upper = unbounded;
                  } else {
                      limit.limits.position_lower = -unbounded;
                      limit.limits.position_upper = bound;
                  }
                  one_sided_model.add_body("one_sided", 0,
                      articulus::JointModel<T>::prismatic({ 1.0, 0.0, 0.0 }),
                      articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { }, limit);
                  T one_sided_q[1] { };
                  articulus::neutral(one_sided_model, one_sided_q);
                  expect_near(one_sided_q[0], expected, 1e-14, message);
              };
        check_one_sided_neutral(0.4, true, 0.4, "one-sided lower neutral endpoint");
        check_one_sided_neutral(-0.4, false, -0.4, "one-sided upper neutral endpoint");
        check_one_sided_neutral(-0.4, true, 0.0, "one-sided lower neutral zero");
        check_one_sided_neutral(0.4, false, 0.0, "one-sided upper neutral zero");

        for (int iteration = 0; iteration < 128; ++iteration) {
            articulus::random_configuration(model, generator, q.data(), 2.0);
            expect(articulus::is_configuration_valid(model, q.data()),
                "random configuration is invalid");
            expect(q[model.q_index()[revolute]] >= -0.5 && q[model.q_index()[revolute]] <= 0.75,
                "random configuration violates scalar position limits");
            expect(std::abs(q[model.q_index()[continuous]]) <= articulus::math::constants<T>::pi,
                "random continuous configuration is not principal");
            expect(std::abs(q[model.q_index()[so2]]) <= articulus::math::constants<T>::pi,
                "random SO(2) configuration is not principal");

            // Integration is geometric and does not clamp informational joint
            // limits. Start the bounded joint in its interior for this round-trip.
            q[model.q_index()[revolute]] = 0.0;
            for (T& value : v) {
                value = std::uniform_real_distribution<T>(-0.2, 0.2)(generator);
            }
            const T dt = 0.03;
            articulus::integrate(model, q.data(), v.data(), dt, next.data());
            expect(articulus::is_configuration_valid(model, next.data()),
                "integrated configuration is invalid");
            articulus::difference(model, q.data(), next.data(), delta.data());
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(delta[coordinate], dt * v[coordinate], 3e-10,
                    "configuration integrate/difference mismatch");
            }
            expect_near(articulus::distance(model, q.data(), next.data()),
                std::sqrt(std::inner_product(delta.begin(), delta.end(), delta.begin(), T(0))),
                3e-12, "configuration distance mismatch");

            articulus::interpolate(model, q.data(), next.data(), T(0.5), midpoint.data());
            articulus::difference(model, q.data(), midpoint.data(), half_delta.data());
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(half_delta[coordinate], T(0.5) * delta[coordinate], 3e-10,
                    "configuration interpolate mismatch");
            }
            expect_near(articulus::distance(model, q.data(), q.data()), 0.0, 1e-14,
                "configuration self-distance");
        }

        const int so3_q = model.q_index()[so3];
        q[so3_q] = 0.0;
        q[so3_q + 1] = 0.0;
        q[so3_q + 2] = 0.0;
        q[so3_q + 3] = 0.0;
        expect(!articulus::is_configuration_valid(model, q.data()),
            "zero quaternion accepted as a configuration");

        expect_throws([&] { articulus::random_configuration(model, generator, q.data(), T(0)); },
            "non-positive unbounded random range accepted");

        articulus::Model<T> empty;
        std::mt19937_64 empty_generator(7);
        articulus::random_configuration(empty, empty_generator, static_cast<T*>(nullptr));
        articulus::neutral(empty, static_cast<T*>(nullptr));
        expect(articulus::is_configuration_valid(empty, static_cast<const T*>(nullptr)),
            "empty configuration is invalid");
        expect_near(articulus::distance(
                        empty, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr)),
            0.0, 0.0, "empty configuration distance");
    }

    TestCases cases()
    {
        return {
            { "configuration_algorithms", [] { test_configuration_algorithms(); } },
        };
    }

} // namespace articulus_test::scalar_configuration
