#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_pack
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
        }
    }

    void run()
    {
        test_pack_arithmetic<float, articulus::simd::native_width_v<float>>();
        test_pack_arithmetic<double, articulus::simd::native_width_v<double>>();
        test_pack_any_not_greater<float, articulus::simd::native_width_v<float>>();
        test_pack_any_not_greater<double, articulus::simd::native_width_v<double>>();
        test_pack_any_not_greater<float, 1>();
        test_pack_any_not_greater<double, 1>();
        test_pack_any_not_greater<float, 3>();
        test_pack_transcendental_math<float, articulus::simd::native_width_v<float>>();
        test_pack_transcendental_math<double, articulus::simd::native_width_v<double>>();
        test_pack_transcendental_math<float, 1>();
        test_pack_transcendental_math<double, 1>();
    }

} // namespace articulus_test::simd_pack
