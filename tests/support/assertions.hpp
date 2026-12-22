#pragma once

#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace articulus_test
{

    inline void expect(bool condition, const std::string& message)
    {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    template <class Actual, class Expected, class Tolerance>
    void expect_near(
        Actual actual, Expected expected, Tolerance tolerance, const std::string& message)
    {
        using Value = std::common_type_t<Actual, Expected, Tolerance>;
        const Value difference = static_cast<Value>(actual) - static_cast<Value>(expected);
        if (!std::isfinite(static_cast<double>(difference))
            || std::abs(difference) > static_cast<Value>(tolerance)) {
            throw std::runtime_error(message
                + " (actual=" + std::to_string(static_cast<double>(actual))
                + ", expected=" + std::to_string(static_cast<double>(expected)) + ")");
        }
    }

    template <class Function> void expect_throws(Function&& function, const std::string& message)
    {
        bool threw = false;
        try {
            function();
        } catch (const std::exception&) {
            threw = true;
        }
        expect(threw, message);
    }

    template <class Exception, class Function>
    void expect_throws_as(Function&& function, const std::string& message)
    {
        bool correct_exception = false;
        try {
            function();
        } catch (const Exception&) {
            correct_exception = true;
        } catch (...) {
        }
        expect(correct_exception, message);
    }

    template <class Exception, class Function>
    void expect_throws_with(
        Function&& function, const std::string& expected_substring, const std::string& message)
    {
        bool matched = false;
        std::string actual_what;
        bool threw = false;
        try {
            function();
        } catch (const Exception& ex) {
            threw = true;
            actual_what = ex.what();
            matched = actual_what.find(expected_substring) != std::string::npos;
        } catch (...) {
            threw = true;
            actual_what = "<unexpected exception type>";
        }
        if (!matched) {
            throw std::runtime_error(message + " (expected substring \"" + expected_substring
                + "\", got " + (threw ? ("\"" + actual_what + "\"") : "no exception") + ")");
        }
    }

    template <class Function>
    void expect_parse_failure(Function&& function, const std::string& message)
    {
        expect_throws(function, message);
    }

    template <class T>
    void expect_vec_near(const articulus::Vec3<T>& actual, const articulus::Vec3<T>& expected,
        T tolerance, const std::string& message)
    {
        expect_near(actual.x, expected.x, tolerance, message);
        expect_near(actual.y, expected.y, tolerance, message);
        expect_near(actual.z, expected.z, tolerance, message);
    }

    template <class T>
    void expect_vec2_near(const articulus::Vec2<T>& actual, const articulus::Vec2<T>& expected,
        T tolerance, const std::string& message)
    {
        expect_near(actual.x, expected.x, tolerance, message);
        expect_near(actual.y, expected.y, tolerance, message);
    }

    template <class T>
    T max_matrix_error(const articulus::Mat3<T>& actual, const articulus::Mat3<T>& expected)
    {
        T result { };
        for (int entry = 0; entry < 9; ++entry) {
            const T error = std::abs(actual.v[entry] - expected.v[entry]);
            if (std::isnan(error)) {
                return error;
            }
            if (error > result) {
                result = error;
            }
        }
        return result;
    }

    template <class T>
    void expect_matrix_near(const articulus::Mat3<T>& actual, const articulus::Mat3<T>& expected,
        T tolerance, const std::string& message)
    {
        if (!(max_matrix_error(actual, expected) <= tolerance)) {
            throw std::runtime_error(message);
        }
    }

    template <class T> void expect_identity(const articulus::Mat3<T>& matrix, T tolerance)
    {
        expect_matrix_near(
            matrix, articulus::Mat3<T>::identity(), tolerance, "matrix is not identity");
    }

    template <class T>
    void expect_motion_near(const articulus::SpatialMotion<T>& actual,
        const articulus::SpatialMotion<T>& expected, T tolerance, const std::string& message)
    {
        expect_vec_near(actual.angular, expected.angular, tolerance, message);
        expect_vec_near(actual.linear, expected.linear, tolerance, message);
    }

    template <class T>
    T motion_force_dot(
        const articulus::SpatialMotion<T>& motion, const articulus::SpatialForce<T>& force)
    {
        return motion.angular.dot(force.torque) + motion.linear.dot(force.force);
    }

    template <class T>
    void expect_pose_near(const articulus::SE3<T>& actual, const articulus::SE3<T>& expected,
        T tolerance, const std::string& message)
    {
        expect_matrix_near(
            actual.rotation.matrix(), expected.rotation.matrix(), tolerance, message);
        expect_vec_near(actual.translation, expected.translation, tolerance, message);
    }

    template <class T>
    void expect_se2_near(const articulus::SE2<T>& actual, const articulus::SE2<T>& expected,
        T tolerance, const std::string& message)
    {
        expect_near(
            (actual.rotation.inverse() * expected.rotation).log(), T(0), tolerance, message);
        expect_vec2_near(actual.translation, expected.translation, tolerance, message);
    }

    template <class T>
    void expect_twist_near(const articulus::Twist6<T>& actual, const articulus::Twist6<T>& expected,
        T tolerance, const std::string& message)
    {
        expect_vec_near(actual.angular, expected.angular, tolerance, message);
        expect_vec_near(actual.linear, expected.linear, tolerance, message);
    }

    template <class T> void expect_finite(const std::vector<T>& values, const std::string& message)
    {
        for (const T value : values) {
            expect(std::isfinite(value), message);
        }
    }

    // NaN-propagating maximum elementwise absolute difference.
    template <class Actual, class Expected>
    double max_abs_error(const Actual& actual, const Expected& expected)
    {
        expect(actual.size() == expected.size(), "max_abs_error: sizes differ");
        double result = 0.0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const double diff
                = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
            if (std::isnan(diff)) {
                return diff;
            }
            if (diff > result) {
                result = diff;
            }
        }
        return result;
    }

    // NaN-propagating maximum over a non-empty list of values (unlike std::max, never swallows
    // NaN).
    inline double nan_propagating_max(std::initializer_list<double> values)
    {
        expect(values.size() > 0, "nan_propagating_max: empty list");
        auto it = values.begin();
        double result = *it++;
        if (std::isnan(result)) {
            return result;
        }
        for (; it != values.end(); ++it) {
            if (std::isnan(*it)) {
                return *it;
            }
            if (*it > result) {
                result = *it;
            }
        }
        return result;
    }

    // Elementwise |actual[i] - expected[i]| <= tolerance; fails on size mismatch or any NaN/Inf.
    template <class T>
    void verify_vector_near(const std::vector<T>& actual, const std::vector<T>& expected,
        T tolerance, const std::string& label)
    {
        expect(actual.size() == expected.size(), label + ": size mismatch");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(actual[i], expected[i], tolerance, label + "[" + std::to_string(i) + "]");
        }
    }

    // Elementwise |actual[i] - expected[i]| <= tolerance * max(1, max_j |expected[j]|);
    // fails on size mismatch or any NaN/Inf in either input.
    template <class Actual, class Expected>
    void expect_all_near_relative(const Actual& actual, const Expected& expected, double tolerance,
        const std::string& message)
    {
        expect(actual.size() == expected.size(), message + ": sizes differ");
        double scale = 1.0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const double value = static_cast<double>(expected[i]);
            expect(
                std::isfinite(value), message + ": non-finite expected[" + std::to_string(i) + "]");
            scale = std::max(scale, std::abs(value));
        }
        const double bound = tolerance * scale;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            expect_near(static_cast<double>(actual[i]), static_cast<double>(expected[i]), bound,
                message + "[" + std::to_string(i) + "]");
        }
    }

} // namespace articulus_test
