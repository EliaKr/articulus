#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

// Parsed before <articulus/simd.hpp> to verify that math::sqrt/sincos/atan2 resolve via ADL
// to the SIMD Pack overloads regardless of header include order.
namespace articulus_test::simd_pack_pre_include
{

    template <class T>
    void eval_pre_include_math(
        const T& x, const T& y, T& out_sqrt, T& out_sin, T& out_cos, T& out_atan2)
    {
        out_sqrt = articulus::math::sqrt(x);
        articulus::math::sincos(y, out_sin, out_cos);
        out_atan2 = articulus::math::atan2(out_sin, out_cos);
    }

} // namespace articulus_test::simd_pack_pre_include

#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_pack
{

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
        // Unary negation flips the sign bit, including +0.0 -> -0.0 and -0.0 -> +0.0.
        std::vector<T> zeros(static_cast<std::size_t>(Width), T(0));
        if (Width > 1) {
            zeros[1] = -T(0);
        }
        std::vector<T> negated(static_cast<std::size_t>(Width));
        (-articulus::simd::Pack<T, Width>::load(zeros.data())).store(negated.data());
        expect(std::signbit(negated[0]), "unary minus on +0.0 must produce -0.0");
        if (Width > 1) {
            expect(!std::signbit(negated[1]), "unary minus on -0.0 must produce +0.0");
        }
        (-value).store(negated.data());
        for (int lane = 0; lane < Width; ++lane) {
            expect_near(negated[static_cast<std::size_t>(lane)],
                -input[static_cast<std::size_t>(lane)], T(10) * std::numeric_limits<T>::epsilon(),
                "SIMD pack unary negation mismatch");
        }
    }

    // any_not_greater backs the ABA validity check: it must report a lane that
    // is smaller, equal, or NaN on either side, and stay false only when every
    // lane is strictly greater. Each lane is tried as the odd one out.
    template <class T, int Width> void test_pack_any_not_greater()
    {
        using Pack = articulus::simd::Pack<T, Width>;
        const T nan = std::numeric_limits<T>::quiet_NaN();
        const auto make = [](T fill, int odd_lane, T odd_value) {
            std::vector<T> values(static_cast<std::size_t>(Width), fill);
            if (odd_lane >= 0) {
                values[static_cast<std::size_t>(odd_lane)] = odd_value;
            }
            return Pack::load(values.data());
        };
        const Pack threshold(T(1));
        expect(!articulus::simd::any_not_greater(make(T(2), -1, T(0)), threshold),
            "all lanes greater must not be reported");
        for (int lane = 0; lane < Width; ++lane) {
            expect(articulus::simd::any_not_greater(make(T(2), lane, T(0.5)), threshold),
                "a smaller lane was not reported");
            expect(articulus::simd::any_not_greater(make(T(2), lane, T(1)), threshold),
                "an equal lane was not reported");
            expect(articulus::simd::any_not_greater(make(T(2), lane, T(-3)), threshold),
                "a negative lane was not reported");
            expect(articulus::simd::any_not_greater(make(T(2), lane, nan), threshold),
                "a NaN lane on the left was not reported");
            expect(articulus::simd::any_not_greater(make(T(2), -1, T(0)), make(T(1), lane, nan)),
                "a NaN lane on the right was not reported");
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

        // Exercise templates parsed before <articulus/simd.hpp> (ADL dispatch).
        articulus::simd::Pack<T, Width> adl_sqrt;
        articulus::simd::Pack<T, Width> adl_sin;
        articulus::simd::Pack<T, Width> adl_cos;
        articulus::simd::Pack<T, Width> adl_atan2;
        simd_pack_pre_include::eval_pre_include_math(articulus::simd::Pack<T, Width>(T(4)),
            packed_input, adl_sqrt, adl_sin, adl_cos, adl_atan2);
        std::vector<T> adl_sqrt_out(static_cast<std::size_t>(Width));
        std::vector<T> adl_sin_out(static_cast<std::size_t>(Width));
        std::vector<T> adl_cos_out(static_cast<std::size_t>(Width));
        std::vector<T> adl_atan2_out(static_cast<std::size_t>(Width));
        adl_sqrt.store(adl_sqrt_out.data());
        adl_sin.store(adl_sin_out.data());
        adl_cos.store(adl_cos_out.data());
        adl_atan2.store(adl_atan2_out.data());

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
            expect_near(adl_sqrt_out[static_cast<std::size_t>(lane)], T(2), tolerance,
                "Pre-include ADL sqrt mismatch");
            expect_near(adl_sin_out[static_cast<std::size_t>(lane)],
                sincos_sine[static_cast<std::size_t>(lane)], T(0),
                "Pre-include ADL sincos sine mismatch");
            expect_near(adl_cos_out[static_cast<std::size_t>(lane)],
                sincos_cosine[static_cast<std::size_t>(lane)], T(0),
                "Pre-include ADL sincos cosine mismatch");
            expect_near(adl_atan2_out[static_cast<std::size_t>(lane)],
                atan2(sincos_sine[static_cast<std::size_t>(lane)],
                    sincos_cosine[static_cast<std::size_t>(lane)]),
                tolerance, "Pre-include ADL atan2 mismatch");
        }
    }

    TestCases cases()
    {
        return {
            { "pack_arithmetic<float, native>",
                [] { test_pack_arithmetic<float, articulus::simd::native_width_v<float>>(); } },
            { "pack_arithmetic<double, native>",
                [] { test_pack_arithmetic<double, articulus::simd::native_width_v<double>>(); } },
            { "pack_any_not_greater<float, native>",
                [] {
                    test_pack_any_not_greater<float, articulus::simd::native_width_v<float>>();
                } },
            { "pack_any_not_greater<double, native>",
                [] {
                    test_pack_any_not_greater<double, articulus::simd::native_width_v<double>>();
                } },
            { "pack_any_not_greater<float, 1>", [] { test_pack_any_not_greater<float, 1>(); } },
            { "pack_any_not_greater<double, 1>", [] { test_pack_any_not_greater<double, 1>(); } },
            { "pack_any_not_greater<float, 3>", [] { test_pack_any_not_greater<float, 3>(); } },
            { "pack_transcendental_math<float, native>",
                [] {
                    test_pack_transcendental_math<float, articulus::simd::native_width_v<float>>();
                } },
            { "pack_transcendental_math<double, native>",
                [] {
                    test_pack_transcendental_math<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "pack_transcendental_math<float, 1>",
                [] { test_pack_transcendental_math<float, 1>(); } },
            { "pack_transcendental_math<double, 1>",
                [] { test_pack_transcendental_math<double, 1>(); } },
        };
    }

} // namespace articulus_test::simd_pack
