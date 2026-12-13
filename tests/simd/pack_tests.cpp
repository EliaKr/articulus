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

    template <class T, int Width> void test_pack_mask_and_select()
    {
        using Pack = articulus::simd::Pack<T, Width>;
        using Mask = articulus::simd::Mask<T, Width>;
        const T nan = std::numeric_limits<T>::quiet_NaN();

        // Default-constructed Mask is all-false.
        const Mask empty { };
        expect(!articulus::simd::any(empty), "default-constructed Mask must have no true lanes");
        for (int lane = 0; lane < Width; ++lane) {
            expect(!empty[lane], "default-constructed Mask lane must be false");
        }

        std::vector<T> lhs_values(static_cast<std::size_t>(Width));
        std::vector<T> rhs_values(static_cast<std::size_t>(Width));
        std::vector<T> true_values(static_cast<std::size_t>(Width));
        std::vector<T> false_values(static_cast<std::size_t>(Width));
        for (int lane = 0; lane < Width; ++lane) {
            lhs_values[static_cast<std::size_t>(lane)] = T(lane % 3) - T(1);
            rhs_values[static_cast<std::size_t>(lane)] = T(0);
            true_values[static_cast<std::size_t>(lane)] = T(100 + lane);
            false_values[static_cast<std::size_t>(lane)] = T(-200 - lane);
        }
        const Pack lhs = Pack::load(lhs_values.data());
        const Pack rhs = Pack::load(rhs_values.data());
        const Pack when_true = Pack::load(true_values.data());
        const Pack when_false = Pack::load(false_values.data());

        const Mask lt = lhs < rhs;
        const Mask gt = lhs > rhs;
        const Mask eq = lhs == rhs;
        const Mask not_lt = !lt;
        const Mask lt_or_eq = lt || eq;
        const Mask not_lt_and_not_gt = !lt && !gt;

        for (int lane = 0; lane < Width; ++lane) {
            const T l = lhs_values[static_cast<std::size_t>(lane)];
            const T r = rhs_values[static_cast<std::size_t>(lane)];
            expect(lt[lane] == (l < r), "Mask operator< mismatch");
            expect(gt[lane] == (l > r), "Mask operator> mismatch");
            expect(eq[lane] == (l == r), "Mask operator== mismatch");
            expect(not_lt[lane] == !(l < r), "Mask operator! mismatch");
            expect(lt_or_eq[lane] == ((l < r) || (l == r)), "Mask operator|| mismatch");
            expect(not_lt_and_not_gt[lane] == (!(l < r) && !(l > r)), "Mask operator&& mismatch");
        }

        // select must pick when_true on true lanes and when_false on false lanes.
        std::vector<T> selected(static_cast<std::size_t>(Width));
        articulus::simd::select(lt, when_true, when_false).store(selected.data());
        for (int lane = 0; lane < Width; ++lane) {
            const T expected = (lhs_values[static_cast<std::size_t>(lane)]
                                   < rhs_values[static_cast<std::size_t>(lane)])
                ? true_values[static_cast<std::size_t>(lane)]
                : false_values[static_cast<std::size_t>(lane)];
            expect_near(
                selected[static_cast<std::size_t>(lane)], expected, T(0), "SIMD select mismatch");
        }

        // NaN comparisons must evaluate to false in every lane.
        for (int lane = 0; lane < Width; ++lane) {
            std::vector<T> nan_left(static_cast<std::size_t>(Width), T(0));
            std::vector<T> nan_right(static_cast<std::size_t>(Width), T(0));
            nan_left[static_cast<std::size_t>(lane)] = nan;
            nan_right[static_cast<std::size_t>(lane)] = nan;
            const Pack left_pack = Pack::load(nan_left.data());
            const Pack right_pack = Pack::load(nan_right.data());
            const Pack zero(T(0));
            expect(!(left_pack < zero)[lane], "NaN < 0 must be false");
            expect(!(left_pack > zero)[lane], "NaN > 0 must be false");
            expect(!(left_pack == zero)[lane], "NaN == 0 must be false");
            expect(!(zero < right_pack)[lane], "0 < NaN must be false");
            expect(!(zero > right_pack)[lane], "0 > NaN must be false");
            expect(!(zero == right_pack)[lane], "0 == NaN must be false");
            expect(!(left_pack == left_pack)[lane], "NaN == NaN must be false");
        }

        // any(mask) must detect every individual lane and stay false when none are set.
        for (int lane = 0; lane < Width; ++lane) {
            std::vector<T> probe(static_cast<std::size_t>(Width), T(0));
            probe[static_cast<std::size_t>(lane)] = T(1);
            const Mask single = Pack::load(probe.data()) > Pack(T(0));
            expect(articulus::simd::any(single), "any(mask) failed to detect single true lane");
        }
        expect(!articulus::simd::any(Pack(T(0)) > Pack(T(1))),
            "any(mask) must be false when all lanes are false");

        // reduce_sum matches scalar sum within floating-point tolerance.
        std::vector<T> sum_input(static_cast<std::size_t>(Width));
        T expected_sum = T(0);
        for (int lane = 0; lane < Width; ++lane) {
            const T value = T(lane + 1) * T(0.375) - T(0.5);
            sum_input[static_cast<std::size_t>(lane)] = value;
            expected_sum += value;
        }
        expect_near(articulus::simd::reduce_sum(Pack::load(sum_input.data())), expected_sum,
            T(16) * std::numeric_limits<T>::epsilon(), "SIMD reduce_sum mismatch");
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
            { "pack_mask_and_select<float, native>",
                [] {
                    test_pack_mask_and_select<float, articulus::simd::native_width_v<float>>();
                } },
            { "pack_mask_and_select<double, native>",
                [] {
                    test_pack_mask_and_select<double, articulus::simd::native_width_v<double>>();
                } },
            { "pack_mask_and_select<float, 1>", [] { test_pack_mask_and_select<float, 1>(); } },
            { "pack_mask_and_select<double, 1>", [] { test_pack_mask_and_select<double, 1>(); } },
            { "pack_mask_and_select<float, 3>", [] { test_pack_mask_and_select<float, 3>(); } },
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
