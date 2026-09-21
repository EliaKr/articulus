#pragma once

// A batch of joint-space differences between two nearby configurations of an
// SE(3) (free), SE(2) (planar) and SO(3) (spherical) joint, with a long-double
// reference.
//
// The relative rotation between the two configurations sweeps 1e-4 .. 0.3 rad.
// That is the range where the SE(3)/SE(2) logarithm used to lose accuracy to
// the cancellation in 1 - cos(theta) (about 200 float eps near 1.7 degrees, and
// up to ~7e4 double eps at 1e-3 rad), so a backend that regresses shows up here
// even though its result still "looks" fine at loose tolerances.
//
// Both configurations are rounded to T first, and the reference is computed
// from those same rounded values, so the comparison measures only the
// arithmetic of the backend under test.

#include <articulus/articulus.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace articulus_test
{

    template <class T> articulus::Model<T> make_small_rotation_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const int base = model.add_body(
            "base", 0, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        const int plane = model.add_body("plane", base,
            articulus::JointModel<T>::se2({ T(0), T(0), T(1) }), articulus::SE3<T>::identity());
        model.add_body(
            "ball", plane, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        return model;
    }

    template <class T> struct SmallRotationCase
    {
        int batch { };
        int nq { };
        int nv { };
        // Coordinate-major, robot-fastest: value[coordinate * batch + robot].
        std::vector<T> q_from;
        std::vector<T> q_to;
        std::vector<long double> reference;
    };

    template <class T> SmallRotationCase<T> make_small_rotation_case(int batch)
    {
        using LD = long double;
        const articulus::Model<double> model = make_small_rotation_model<double>();
        const articulus::Model<LD> reference_model = make_small_rotation_model<LD>();

        SmallRotationCase<T> result;
        result.batch = batch;
        result.nq = model.nq();
        result.nv = model.nv();
        result.q_from.resize(static_cast<std::size_t>(result.nq) * batch);
        result.q_to.resize(static_cast<std::size_t>(result.nq) * batch);
        result.reference.resize(static_cast<std::size_t>(result.nv) * batch);

        constexpr std::array<double, 9> angles { 1e-4, 1e-3, 3e-3, 1e-2, 0.0186, 0.03, 0.05, 0.1,
            0.3 };
        std::mt19937_64 generator(20240921);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);

        for (int robot = 0; robot < batch; ++robot) {
            const double angle = angles[static_cast<std::size_t>(robot) % angles.size()];
            articulus::Vec3<double> axis { uniform(generator), uniform(generator),
                uniform(generator) };
            axis = axis.normalized();

            // A generic starting configuration (a rotated free joint and a
            // rotated planar joint), then a small step away from it.
            std::vector<double> from(static_cast<std::size_t>(result.nq));
            const articulus::Quaternion<double> start = articulus::Quaternion<double>::exp(
                { uniform(generator), uniform(generator), uniform(generator) });
            from[0] = start.w;
            from[1] = start.x;
            from[2] = start.y;
            from[3] = start.z;
            for (int i = 4; i < 7; ++i) {
                from[static_cast<std::size_t>(i)] = uniform(generator);
            }
            from[7] = 2.0 * uniform(generator);
            from[8] = uniform(generator);
            from[9] = uniform(generator);
            const articulus::Quaternion<double> ball_start = articulus::Quaternion<double>::exp(
                { uniform(generator), uniform(generator), uniform(generator) });
            from[10] = ball_start.w;
            from[11] = ball_start.x;
            from[12] = ball_start.y;
            from[13] = ball_start.z;

            std::vector<double> twist(static_cast<std::size_t>(result.nv));
            twist[0] = axis.x * angle;
            twist[1] = axis.y * angle;
            twist[2] = axis.z * angle;
            for (int i = 3; i < 6; ++i) {
                twist[static_cast<std::size_t>(i)] = uniform(generator);
            }
            twist[6] = (robot % 2 == 0 ? angle : -angle);
            twist[7] = uniform(generator);
            twist[8] = uniform(generator);
            articulus::Vec3<double> ball_axis { uniform(generator), uniform(generator),
                uniform(generator) };
            ball_axis = ball_axis.normalized();
            twist[9] = ball_axis.x * angle;
            twist[10] = ball_axis.y * angle;
            twist[11] = ball_axis.z * angle;

            std::vector<double> to(static_cast<std::size_t>(result.nq));
            articulus::integrate(model, from.data(), twist.data(), 1.0, to.data());

            // Round to T, then use exactly those values for the reference.
            std::vector<LD> from_reference(from.size());
            std::vector<LD> to_reference(to.size());
            for (int c = 0; c < result.nq; ++c) {
                const T from_value = static_cast<T>(from[static_cast<std::size_t>(c)]);
                const T to_value = static_cast<T>(to[static_cast<std::size_t>(c)]);
                result.q_from[static_cast<std::size_t>(c) * batch + robot] = from_value;
                result.q_to[static_cast<std::size_t>(c) * batch + robot] = to_value;
                from_reference[static_cast<std::size_t>(c)] = static_cast<LD>(from_value);
                to_reference[static_cast<std::size_t>(c)] = static_cast<LD>(to_value);
            }
            std::vector<LD> difference(static_cast<std::size_t>(result.nv));
            articulus::difference(
                reference_model, from_reference.data(), to_reference.data(), difference.data());
            for (int c = 0; c < result.nv; ++c) {
                result.reference[static_cast<std::size_t>(c) * batch + robot]
                    = difference[static_cast<std::size_t>(c)];
            }
        }
        return result;
    }

    // Every component must be within 8 eps of the long-double reference,
    // scaled by (1 + |reference|). The fixed implementations stay within about
    // 3 eps; the old cancellation gave ~200 eps in float and ~7e4 eps in double.
    template <class T>
    void expect_small_rotation_result(const std::vector<T>& actual,
        const SmallRotationCase<T>& reference, const std::string& label)
    {
        const long double epsilon = std::numeric_limits<T>::epsilon();
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const long double expected = reference.reference[i];
            const long double error = std::fabs(static_cast<long double>(actual[i]) - expected);
            const long double bound = 8.0L * epsilon * (1.0L + std::fabs(expected));
            if (!(error <= bound)) {
                const int coordinate = static_cast<int>(i) / reference.batch;
                const int robot = static_cast<int>(i) % reference.batch;
                throw std::runtime_error(label + ": coordinate " + std::to_string(coordinate)
                    + " of robot " + std::to_string(robot) + " is off by "
                    + std::to_string(static_cast<double>(error / epsilon)) + " eps (limit 8)");
            }
        }
    }

    // ---------------------------------------------------------------------
    // Integration with either quaternion sign and steps up to 5 rad.
    //
    // A free joint's configuration q and -q are the same rotation, but the
    // stored coefficients differ. Integration must stay on q's own sign (it is
    // q * exp(v dt), continuous in dt) on every backend; converting a rotation
    // matrix back to a quaternion once picked an arbitrary sign, and the scalar,
    // SIMD and CUDA backends disagreed on it in about 40% of states. The
    // quaternion coefficients are therefore compared directly (not just the
    // rotation they represent), against the same algorithm in long double.
    // ---------------------------------------------------------------------
    template <class T> struct IntegrateCase
    {
        int batch { };
        int nq { };
        int nv { };
        T dt { 1 };
        // Coordinate-major, robot-fastest.
        std::vector<T> q;
        std::vector<T> v;
        std::vector<long double> reference;
    };

    template <class T> IntegrateCase<T> make_integrate_case(int batch)
    {
        using LD = long double;
        const articulus::Model<double> model = make_small_rotation_model<double>();
        const articulus::Model<LD> reference_model = make_small_rotation_model<LD>();

        IntegrateCase<T> result;
        result.batch = batch;
        result.nq = model.nq();
        result.nv = model.nv();
        result.q.resize(static_cast<std::size_t>(result.nq) * batch);
        result.v.resize(static_cast<std::size_t>(result.nv) * batch);
        result.reference.resize(static_cast<std::size_t>(result.nq) * batch);

        constexpr std::array<double, 8> angles { 1e-4, 1e-2, 0.1, 0.3, 1.0, 2.0, 3.5, 5.0 };
        std::mt19937_64 generator(20240922);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);

        for (int robot = 0; robot < batch; ++robot) {
            const double angle = angles[static_cast<std::size_t>(robot) % angles.size()];
            // Alternate between the two representatives of every rotation.
            const double sign = (robot / 2) % 2 == 0 ? 1.0 : -1.0;
            articulus::Vec3<double> axis { uniform(generator), uniform(generator),
                uniform(generator) };
            axis = axis.normalized();

            std::vector<double> from(static_cast<std::size_t>(result.nq));
            const articulus::Quaternion<double> start = articulus::Quaternion<double>::exp(
                { 2.5 * uniform(generator), 2.5 * uniform(generator), 2.5 * uniform(generator) });
            from[0] = sign * start.w;
            from[1] = sign * start.x;
            from[2] = sign * start.y;
            from[3] = sign * start.z;
            for (int i = 4; i < 7; ++i) {
                from[static_cast<std::size_t>(i)] = uniform(generator);
            }
            from[7] = 1.5 * uniform(generator);
            from[8] = uniform(generator);
            from[9] = uniform(generator);
            // The spherical joint uses the opposite representative of its rotation.
            const articulus::Quaternion<double> ball_start = articulus::Quaternion<double>::exp(
                { 2.5 * uniform(generator), 2.5 * uniform(generator), 2.5 * uniform(generator) });
            from[10] = -sign * ball_start.w;
            from[11] = -sign * ball_start.x;
            from[12] = -sign * ball_start.y;
            from[13] = -sign * ball_start.z;

            std::vector<double> twist(static_cast<std::size_t>(result.nv));
            twist[0] = axis.x * angle;
            twist[1] = axis.y * angle;
            twist[2] = axis.z * angle;
            for (int i = 3; i < 6; ++i) {
                twist[static_cast<std::size_t>(i)] = uniform(generator);
            }
            twist[6] = (robot % 2 == 0 ? 0.5 * angle : -0.5 * angle);
            twist[7] = uniform(generator);
            twist[8] = uniform(generator);
            articulus::Vec3<double> ball_axis { uniform(generator), uniform(generator),
                uniform(generator) };
            ball_axis = ball_axis.normalized();
            twist[9] = ball_axis.x * angle;
            twist[10] = ball_axis.y * angle;
            twist[11] = ball_axis.z * angle;

            std::vector<LD> from_reference(from.size());
            std::vector<LD> twist_reference(twist.size());
            for (int c = 0; c < result.nq; ++c) {
                const T value = static_cast<T>(from[static_cast<std::size_t>(c)]);
                result.q[static_cast<std::size_t>(c) * batch + robot] = value;
                from_reference[static_cast<std::size_t>(c)] = static_cast<LD>(value);
            }
            for (int c = 0; c < result.nv; ++c) {
                const T value = static_cast<T>(twist[static_cast<std::size_t>(c)]);
                result.v[static_cast<std::size_t>(c) * batch + robot] = value;
                twist_reference[static_cast<std::size_t>(c)] = static_cast<LD>(value);
            }
            std::vector<LD> next(static_cast<std::size_t>(result.nq));
            articulus::integrate(
                reference_model, from_reference.data(), twist_reference.data(), LD(1), next.data());
            for (int c = 0; c < result.nq; ++c) {
                result.reference[static_cast<std::size_t>(c) * batch + robot]
                    = next[static_cast<std::size_t>(c)];
            }
        }
        return result;
    }

    // Within 8 eps of the long-double result, scaled by (1 + |reference|).
    template <class T>
    void expect_integrate_result(
        const std::vector<T>& actual, const IntegrateCase<T>& reference, const std::string& label)
    {
        const long double epsilon = std::numeric_limits<T>::epsilon();
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const long double expected = reference.reference[i];
            const long double error = std::fabs(static_cast<long double>(actual[i]) - expected);
            if (!(error <= 8.0L * epsilon * (1.0L + std::fabs(expected)))) {
                const int coordinate = static_cast<int>(i) / reference.batch;
                const int robot = static_cast<int>(i) % reference.batch;
                throw std::runtime_error(label + ": coordinate " + std::to_string(coordinate)
                    + " of robot " + std::to_string(robot) + " is "
                    + std::to_string(static_cast<double>(actual[i])) + ", expected "
                    + std::to_string(static_cast<double>(expected))
                    + (coordinate < 4 ? " (quaternion coefficients are sign-sensitive)" : ""));
            }
        }
    }

} // namespace articulus_test
