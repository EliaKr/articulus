#pragma once

// Helpers for the Coriolis and centroidal tests: seeded states and directional checks of a JVP
// against central differences on the manifold, and of a VJP against that JVP.

#include <articulus/articulus.hpp>

#include <cstddef>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "assertions.hpp"

namespace articulus_test::dynamics_products
{

    using Vector = std::vector<double>;

    inline Vector random_vector(std::size_t size, unsigned seed)
    {
        std::mt19937 generator(seed);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Vector values(size);
        for (double& value : values) {
            value = uniform(generator);
        }
        return values;
    }

    inline Vector random_configuration(const articulus::Model<double>& model, unsigned seed)
    {
        Vector neutral(static_cast<std::size_t>(model.nq())), q(neutral.size());
        articulus::neutral(model, neutral.data());
        const Vector tangent = random_vector(static_cast<std::size_t>(model.nv()), seed);
        articulus::integrate(model, neutral.data(), tangent.data(), 1.0, q.data());
        return q;
    }

    inline double dot(const Vector& a, const Vector& b)
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    inline void expect_vectors_near(
        const Vector& actual, const Vector& expected, double tolerance, const std::string& message)
    {
        expect(actual.size() == expected.size(), message + ": sizes differ");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            expect_near(
                actual[i], expected[i], tolerance, message + " [" + std::to_string(i) + "]");
        }
    }

    // A function of a configuration and of vector inputs, each with a direction: `tangent` holds
    // the analytical tangent, checked against central differences. `q_direction` is on the
    // manifold.
    inline void expect_tangent_matches_differences(const articulus::Model<double>& model,
        const std::function<Vector(const Vector& q, const std::vector<Vector>& inputs)>& function,
        const Vector& q, const Vector& q_direction, const std::vector<Vector>& inputs,
        const std::vector<Vector>& directions, const Vector& tangent, const std::string& message,
        double step = 1e-6, double tolerance = 2e-6)
    {
        const auto evaluate = [&](double signed_step) {
            Vector moved(q.size()), direction(q_direction.size());
            for (std::size_t i = 0; i < direction.size(); ++i) {
                direction[i] = signed_step * q_direction[i];
            }
            articulus::integrate(model, q.data(), direction.data(), 1.0, moved.data());
            std::vector<Vector> shifted = inputs;
            for (std::size_t input = 0; input < shifted.size(); ++input) {
                for (std::size_t i = 0; i < shifted[input].size(); ++i) {
                    shifted[input][i] += signed_step * directions[input][i];
                }
            }
            return function(moved, shifted);
        };
        const Vector plus = evaluate(step);
        const Vector minus = evaluate(-step);
        Vector difference(plus.size());
        for (std::size_t i = 0; i < difference.size(); ++i) {
            difference[i] = (plus[i] - minus[i]) / (2.0 * step);
        }
        expect_vectors_near(tangent, difference, tolerance, message);
    }

} // namespace articulus_test::dynamics_products
