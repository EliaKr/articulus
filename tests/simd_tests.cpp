#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{

    template <class T> void expect_near(T actual, T expected, T tolerance, const char* message)
    {
        if (std::abs(actual - expected) > tolerance) {
            throw std::runtime_error(message);
        }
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
        model.add_body(
            "se3", parent, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        return model;
    }

    template <class T, int Width> void test_configuration_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t q_count = static_cast<std::size_t>(nq) * batch_size;
        const std::size_t v_count = static_cast<std::size_t>(nv) * batch_size;
        std::vector<T> q(q_count);
        std::vector<T> v(v_count);
        std::vector<T> expected_next(q_count);
        std::vector<T> expected_difference(v_count);
        std::vector<T> expected_interpolation(q_count);
        std::vector<T> expected_distance(batch_size);
        const int revolute = model.q_index()[1];
        const int prismatic = model.q_index()[2];
        const int continuous = model.q_index()[3];
        const int so2 = model.q_index()[4];
        const int so3 = model.q_index()[5];
        const int se2 = model.q_index()[6];
        const int se3 = model.q_index()[7];

        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[revolute] = T(0.1) * scale;
            q_lane[prismatic] = T(-0.05) * scale;
            q_lane[continuous] = T(0.2) * scale;
            q_lane[so2] = T(-0.15) * scale;
            const auto so3_rotation = articulus::Quaternion<T>::exp(
                { T(0.01) * scale, T(-0.02) * scale, T(0.015) * scale });
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            q_lane[se2] = T(0.03) * scale;
            q_lane[se2 + 1] = T(-0.02) * scale;
            q_lane[se2 + 2] = T(0.04) * scale;
            q_lane[se3] = T(0.05) * scale;
            q_lane[se3 + 1] = T(-0.03) * scale;
            q_lane[se3 + 2] = T(0.02) * scale;
            const auto se3_rotation = articulus::Quaternion<T>::exp(
                { T(-0.015) * scale, T(0.01) * scale, T(0.02) * scale });
            q_lane[se3 + 3] = se3_rotation.w;
            q_lane[se3 + 4] = se3_rotation.x;
            q_lane[se3 + 5] = se3_rotation.y;
            q_lane[se3 + 6] = se3_rotation.z;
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

        articulus::simd::Workspace<T, Width> workspace(model, batch_size);
        std::vector<T> actual(q_count);
        articulus::simd::integrate(model, workspace, q.data(), v.data(), T(0.025), actual.data());
        for (std::size_t index = 0; index < q_count; ++index) {
            expect_near(actual[index], expected_next[index], T(3e-5),
                "SIMD configuration integrate mismatch");
        }

        articulus::simd::interpolate(
            model, workspace, q.data(), expected_next.data(), T(0.5), actual.data());
        for (std::size_t index = 0; index < q_count; ++index) {
            expect_near(actual[index], expected_interpolation[index], T(3e-5),
                "SIMD configuration interpolate mismatch");
        }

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

} // namespace

int main()
{
    try {
        test_pack_arithmetic<float, articulus::simd::native_width_v<float>>();
        test_pack_arithmetic<double, articulus::simd::native_width_v<double>>();
        const articulus::Model<float> float_model = make_test_model<float>();
        test_configuration_batch<float, articulus::simd::native_width_v<float>>(float_model);
        test_configuration_batch<float, 1>(float_model);
        const articulus::Model<double> double_model = make_test_model<double>();
        test_configuration_batch<double, articulus::simd::native_width_v<double>>(double_model);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "articulus SIMD tests passed\n";
    return 0;
}
