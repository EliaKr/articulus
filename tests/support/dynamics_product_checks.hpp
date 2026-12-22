#pragma once

// Helpers for the Coriolis and centroidal tests: seeded states and directional checks of a JVP
// against central differences on the manifold, and of a VJP against that JVP.

#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "assertions.hpp"

namespace articulus_test::dynamics_products
{

    template <class T = double> using VectorT = std::vector<T>;
    using Vector = std::vector<double>;

    template <class T = double> inline std::vector<T> random_vector(std::size_t size, unsigned seed)
    {
        std::mt19937 generator(seed);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> values(size);
        for (T& value : values) {
            value = static_cast<T>(uniform(generator));
        }
        return values;
    }

    template <class T>
    inline std::vector<T> random_configuration(const articulus::Model<T>& model, unsigned seed)
    {
        std::vector<T> neutral(static_cast<std::size_t>(model.nq())), q(neutral.size());
        articulus::neutral(model, neutral.data());
        const std::vector<T> tangent = random_vector<T>(static_cast<std::size_t>(model.nv()), seed);
        articulus::integrate(model, neutral.data(), tangent.data(), T(1), q.data());
        return q;
    }

    template <class T> inline T dot(const std::vector<T>& a, const std::vector<T>& b)
    {
        T sum { };
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    template <class T> struct NonDeduced
    {
        using type = T;
    };

    template <class T> using NonDeducedT = typename NonDeduced<T>::type;

    template <class T> constexpr T tight_tol()
    {
        return std::is_same_v<T, float> ? T(5e-4) : T(1e-10);
    }

    template <class T> inline T scaled_tol(T expected, T base = tight_tol<T>())
    {
        return std::is_same_v<T, float> ? base * std::max(T(1), std::abs(expected)) : base;
    }

    template <class T>
    inline void expect_vectors_near(const NonDeducedT<std::vector<T>>& actual,
        const NonDeducedT<std::vector<T>>& expected, T tolerance, const std::string& message)
    {
        expect(actual.size() == expected.size(), message + ": sizes differ");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const T limit = std::is_same_v<T, float>
                ? tolerance * std::max(T(1), std::abs(expected[i]))
                : tolerance;
            expect_near(actual[i], expected[i], limit, message + " [" + std::to_string(i) + "]");
        }
    }

    // A function of a configuration and of vector inputs, each with a direction: `tangent` holds
    // the analytical tangent, checked against central differences. `q_direction` is on the
    // manifold.
    template <class T, class Function>
    inline void expect_tangent_matches_differences(const articulus::Model<T>& model,
        Function&& function, const std::vector<T>& q, const std::vector<T>& q_direction,
        const NonDeducedT<std::vector<std::vector<T>>>& inputs,
        const NonDeducedT<std::vector<std::vector<T>>>& directions, const std::vector<T>& tangent,
        const std::string& message, T step = std::is_same_v<T, float> ? T(2e-3) : T(1e-6),
        T tolerance = std::is_same_v<T, float> ? T(5e-2) : T(2e-6))
    {
        const auto evaluate = [&](T signed_step) {
            std::vector<T> moved(q.size()), direction(q_direction.size());
            for (std::size_t i = 0; i < direction.size(); ++i) {
                direction[i] = signed_step * q_direction[i];
            }
            articulus::integrate(model, q.data(), direction.data(), T(1), moved.data());
            std::vector<std::vector<T>> shifted = inputs;
            for (std::size_t input = 0; input < shifted.size(); ++input) {
                for (std::size_t i = 0; i < shifted[input].size(); ++i) {
                    shifted[input][i] += signed_step * directions[input][i];
                }
            }
            return function(moved, shifted);
        };
        const std::vector<T> plus = evaluate(step);
        const std::vector<T> minus = evaluate(-step);
        std::vector<T> difference(plus.size());
        for (std::size_t i = 0; i < difference.size(); ++i) {
            difference[i] = (plus[i] - minus[i]) / (T(2) * step);
        }
        expect_vectors_near(tangent, difference, tolerance, message);
    }

} // namespace articulus_test::dynamics_products
