#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/principal_axis_model.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/small_rotation_case.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_math
{

    void test_math_constants()
    {
        using namespace articulus::math;
        expect_near(constants<double>::pi, std::acos(-1.0), 0.0, "double pi constant");
        expect_near(
            constants<float>::pi, static_cast<float>(std::acos(-1.0F)), 0.0F, "float pi constant");
        expect(constants<float>::epsilon > constants<double>::epsilon,
            "type-dependent machine epsilon");
        expect(constants<float>::finite_difference_step > constants<double>::finite_difference_step,
            "type-dependent finite-difference step");
        expect(constants<float>::small_angle_squared > constants<double>::small_angle_squared,
            "type-dependent small-angle threshold");
    }

    void test_spatial_math()
    {
        using T = double;
        const articulus::Vec3<T> a { 1.0, 2.0, 3.0 };
        const articulus::Vec3<T> b { -2.0, 1.0, 4.0 };
        const auto c = a.cross(b);
        expect_near(c.x, 5.0, 1e-12, "Vec3 cross x");
        expect_near(c.y, -10.0, 1e-12, "Vec3 cross y");
        expect_near(c.z, 5.0, 1e-12, "Vec3 cross z");

        const auto R = articulus::SO3<T>::exp({ 0.2, -0.1, 0.3 });
        const auto recovered = R.log();
        expect_near(recovered.x, 0.2, 1e-10, "SO3 log x");
        expect_near(recovered.y, -0.1, 1e-10, "SO3 log y");
        expect_near(recovered.z, 0.3, 1e-10, "SO3 log z");

        const articulus::SE3<T> pose { R, { 1.0, 2.0, -0.5 } };
        const auto pose_recovered = articulus::SE3<T>::exp(pose.log());
        const auto error = pose_recovered.inverse() * pose;
        expect_near(error.translation.norm(), 0.0, 1e-10, "SE3 exp/log translation");
        expect_near(error.rotation.log().norm(), 0.0, 1e-10, "SE3 exp/log rotation");

        const auto point = pose.act({ 0.5, -1.0, 2.0 });
        const auto point_recovered = pose.inverse().act(point);
        expect_near((point_recovered - articulus::Vec3<T> { 0.5, -1.0, 2.0 }).norm(), 0.0, 1e-10,
            "SE3 inverse");

        const articulus::SpatialTransform<T> transform
            = articulus::SpatialTransform<T>::from_pose(pose);
        const articulus::SpatialForce<T> child_force { { 0.7, -0.4, 0.2 }, { -1.0, 0.5, 0.3 } };
        const auto parent_force = transform.apply_force_to_parent(child_force);
        const auto expected_force = pose.rotation.matrix() * child_force.force;
        const auto expected_torque
            = pose.rotation.matrix() * child_force.torque + pose.translation.cross(expected_force);
        expect_near((parent_force.force - expected_force).norm(), 0.0, 1e-12,
            "Spatial force transform force");
        expect_near((parent_force.torque - expected_torque).norm(), 0.0, 1e-12,
            "Spatial force transform torque");
    }

    // The ABA inertia kernels exploit symmetry. Check them against the general
    // (unsymmetrized) formulas, and that their results are exactly symmetric.
    template <class T> void check_symmetric_inertia_kernels(double tolerance)
    {
        std::mt19937_64 generator(2718);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        const auto random_vec = [&](double scale) {
            return articulus::Vec3<T> { static_cast<T>(scale * unit(generator)),
                static_cast<T>(scale * unit(generator)), static_cast<T>(scale * unit(generator)) };
        };
        const auto expect_symmetric
            = [](const articulus::SpatialMatrix6<T>& matrix, const char* message) {
                  for (int row = 0; row < 6; ++row) {
                      for (int column = row + 1; column < 6; ++column) {
                          expect(matrix(row, column) == matrix(column, row), message);
                      }
                  }
              };
        for (int trial = 0; trial < 64; ++trial) {
            const T scale = static_cast<T>(1.0 + 0.5 * unit(generator));
            articulus::SpatialMatrix6<T> matrix = articulus::SpatialMatrix6<T>::from_inertia(
                articulus::SpatialInertia<T>::from_com(scale, random_vec(0.3),
                    { T(0.7) * scale, T(0.01), T(0.02), T(0.01), T(0.8) * scale, T(0.03), T(0.02),
                        T(0.03), T(0.9) * scale }));
            // Start from an exactly symmetric matrix and apply rank-one updates.
            for (int row = 0; row < 6; ++row) {
                for (int column = row + 1; column < 6; ++column) {
                    matrix(column, row) = matrix(row, column);
                }
            }
            for (int update = 0; update < 3; ++update) {
                const articulus::SpatialForce<T> column { random_vec(1.0), random_vec(1.0) };
                const T weight = static_cast<T>(-0.2 - 0.1 * std::abs(unit(generator)));
                articulus::SpatialMatrix6<T> naive = matrix;
                const T values[6] = { column.torque.x, column.torque.y, column.torque.z,
                    column.force.x, column.force.y, column.force.z };
                for (int row = 0; row < 6; ++row) {
                    for (int index = 0; index < 6; ++index) {
                        naive(row, index) -= values[row] * weight * values[index];
                    }
                }
                matrix.subtract_rank_one(column, weight);
                for (int row = 0; row < 6; ++row) {
                    for (int index = 0; index < 6; ++index) {
                        expect_near(matrix(row, index), naive(row, index),
                            tolerance * (1.0 + std::abs(static_cast<double>(naive(row, index)))),
                            "rank-one update matches the dense formula");
                    }
                }
                expect_symmetric(matrix, "rank-one update keeps the matrix exactly symmetric");
            }

            const auto rotation = articulus::SO3<T>::exp(random_vec(2.0));
            const articulus::SpatialTransform<T> transform { rotation.matrix(), random_vec(1.5) };
            const auto fast = matrix.transform_symmetric_to_parent(transform);
            const auto reference = matrix.transform_to_parent(transform);
            for (int row = 0; row < 6; ++row) {
                for (int index = 0; index < 6; ++index) {
                    expect_near(fast(row, index), reference(row, index),
                        tolerance * (1.0 + std::abs(static_cast<double>(reference(row, index)))),
                        "symmetric transform matches the general X^T A X");
                }
            }
            expect_symmetric(fast, "symmetric transform result is exactly symmetric");
        }
    }

    void test_symmetric_inertia_kernels()
    {
        check_symmetric_inertia_kernels<double>(1e-12);
        check_symmetric_inertia_kernels<float>(2e-4);
    }

    void test_vectors_and_matrices()
    {
        using T = double;
        constexpr auto check_constexpr_indexing = []() constexpr {
            articulus::Vec2<T> v2 { 1.0, -2.0 };
            v2[0] = 3.0;
            v2[1] = -4.0;
            const articulus::Vec2<T> cv2 = v2;
            articulus::Vec3<T> v3 { 1.0, 2.0, 3.0 };
            v3[0] = 4.0;
            v3[1] = 5.0;
            v3[2] = 6.0;
            const articulus::Vec3<T> cv3 = v3;
            return cv2[0] == 3.0 && cv2[1] == -4.0 && cv3[0] == 4.0 && cv3[1] == 5.0
                && cv3[2] == 6.0;
        };
        static_assert(check_constexpr_indexing(), "Vec2/Vec3 operator[] must be constexpr");

        const articulus::Vec2<T> a2 { 1.0, -2.0 };
        const articulus::Vec2<T> b2 { -3.0, 4.0 };
        expect_vec2_near(a2 + b2, { -2.0, 2.0 }, 1e-14, "Vec2 addition");
        expect_vec2_near(a2 - b2, { 4.0, -6.0 }, 1e-14, "Vec2 subtraction");
        expect_near((a2 * 2.5).norm(), std::sqrt(31.25), 1e-14, "Vec2 scalar product");

        Random random(0x2f5a4d7bULL);
        for (int iteration = 0; iteration < 256; ++iteration) {
            const articulus::Vec3<T> a = random.vector(-3.0, 3.0);
            const articulus::Vec3<T> b = random.vector(-3.0, 3.0);
            const articulus::Mat3<T> skew = articulus::Mat3<T>::skew(a);
            expect_vec_near(skew * b, a.cross(b), 1e-13, "skew matrix cross product");
            expect_near(a.dot(a.cross(b)), 0.0, 1e-13, "cross product orthogonality");
            expect_near(b.dot(a.cross(b)), 0.0, 1e-13, "cross product orthogonality 2");
            expect_vec_near(a.cross(b), -(b.cross(a)), 1e-13, "cross product antisymmetry");

            const articulus::Mat3<T> left = random.rotation().matrix();
            const articulus::Mat3<T> right = random.rotation().matrix();
            expect_identity(left.transpose() * left, 1e-12);
            expect_near(left.determinant(), 1.0, 1e-12, "rotation determinant");
            expect_matrix_near(
                left * articulus::Mat3<T>::identity(), left, 1e-13, "matrix identity product");
            expect_matrix_near((left * right).transpose(), right.transpose() * left.transpose(),
                1e-13, "matrix transpose product");
        }

        expect_vec_near(articulus::Vec3<T> { }.normalized(), { }, 0.0, "zero normalization");
    }

    void test_spatial_identities()
    {
        using T = double;
        Random random(0x71d0f29aULL);
        for (int iteration = 0; iteration < 512; ++iteration) {
            const articulus::SE3<T> first { random.rotation(), random.vector(-2.0, 2.0) };
            const articulus::SE3<T> second { random.rotation(), random.vector(-2.0, 2.0) };
            const articulus::SpatialTransform<T> X1
                = articulus::SpatialTransform<T>::from_pose(first);
            const articulus::SpatialTransform<T> X2
                = articulus::SpatialTransform<T>::from_pose(second);
            const articulus::SpatialTransform<T> composed
                = articulus::SpatialTransform<T>::from_pose(first * second);
            const articulus::SpatialMotion<T> motion { random.vector(-2.0, 2.0),
                random.vector(-2.0, 2.0) };
            const articulus::SpatialForce<T> force { random.vector(-2.0, 2.0),
                random.vector(-2.0, 2.0) };

            expect_pose_near(X1.to_pose(), first, 1e-12, "spatial transform pose round trip");
            expect_motion_near(articulus::SpatialTransform<T>::from_pose(first.inverse())
                                   .apply_motion(X1.apply_motion(motion)),
                motion, 2e-12, "spatial motion transform inverse");
            expect_near(motion_force_dot(X1.apply_motion(motion), force),
                motion_force_dot(motion, X1.apply_force_to_parent(force)), 2e-12,
                "spatial motion/force duality");
            expect_motion_near(composed.apply_motion(motion),
                X2.apply_motion(X1.apply_motion(motion)), 2e-12, "spatial transform composition");

            const articulus::SpatialMotion<T> other_motion { random.vector(-2.0, 2.0),
                random.vector(-2.0, 2.0) };
            expect_near(motion_force_dot(articulus::cross_motion(motion, other_motion), force),
                -motion_force_dot(other_motion, articulus::cross_force(motion, force)), 2e-12,
                "spatial cross duality");

            const articulus::SpatialForce<T> other_force { random.vector(-2.0, 2.0),
                random.vector(-2.0, 2.0) };
            const articulus::SpatialForce<T> diff = force - other_force;
            articulus::SpatialForce<T> acc = force;
            acc -= other_force;
            expect_vec_near(diff.torque, acc.torque, 1e-13, "spatial force -= torque");
            expect_vec_near(diff.force, acc.force, 1e-13, "spatial force -= force");
            expect_vec_near(
                (-force).torque, (-1.0 * force).torque, 1e-13, "spatial force negation torque");
            expect_vec_near(
                (-force).force, (force * -1.0).force, 1e-13, "spatial force negation force");
            acc *= 2.5;
            expect_vec_near(acc.torque, (diff * 2.5).torque, 1e-13, "spatial force *= torque");
            expect_vec_near(acc.force, (2.5 * diff).force, 1e-13, "spatial force *= force");

            const articulus::SpatialInertia<T> inertia
                = articulus::SpatialInertia<T>::from_com(1.5, random.vector(-0.5, 0.5),
                    articulus::Mat3<T> { 1.4, 0.1, -0.05, 0.1, 1.8, 0.08, -0.05, 0.08, 2.1 });
            const articulus::SpatialMotion<T> acceleration { random.vector(-2.0, 2.0),
                random.vector(-2.0, 2.0) };
            expect_motion_near(
                { inertia.mul(acceleration).torque, inertia.mul(acceleration).force },
                { inertia.momentum(acceleration).torque, inertia.momentum(acceleration).force },
                2e-12, "spatial inertia momentum equivalence");
            const articulus::SpatialMotion<T> other_acceleration { random.vector(-2.0, 2.0),
                random.vector(-2.0, 2.0) };
            expect_near(motion_force_dot(acceleration, inertia.mul(other_acceleration)),
                motion_force_dot(other_acceleration, inertia.mul(acceleration)), 2e-12,
                "spatial inertia symmetry");
        }
    }

    // The compile-time square root, from 0 to far above 1, within an ulp of std::sqrt; sqrt_epsilon
    // exactly.
    template <class T> void test_constexpr_sqrt()
    {
        static_assert(articulus::math::detail::constexpr_sqrt(T(0)) == T(0));
        expect(articulus::math::constants<T>::sqrt_epsilon
                == std::sqrt(std::numeric_limits<T>::epsilon()),
            "sqrt_epsilon");
        for (const T value : { T(1e-30), T(1e-12), T(0.25), T(1), T(2), T(10), T(12345.678),
                 T(1e20), std::numeric_limits<T>::max() }) {
            const T root = articulus::math::detail::constexpr_sqrt(value);
            const T reference = std::sqrt(value);
            expect(root == reference || root == std::nextafter(reference, T(0))
                    || root == std::nextafter(reference, std::numeric_limits<T>::infinity()),
                "constexpr_sqrt(" + std::to_string(static_cast<double>(value)) + ")");
        }
    }

    void test_nan_propagation()
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const articulus::Vec3<double> zero_v { 0.0, 0.0, 0.0 };
        const articulus::Vec3<double> zero_norm = zero_v.normalized();
        expect(zero_norm.x == 0.0 && zero_norm.y == 0.0 && zero_norm.z == 0.0,
            "zero Vec3 normalizes to zero");
        const articulus::Vec3<double> nan_v { nan, 1.0, 0.0 };
        const articulus::Vec3<double> nan_v_norm = nan_v.normalized();
        expect(std::isnan(nan_v_norm.x) && std::isnan(nan_v_norm.y) && std::isnan(nan_v_norm.z),
            "NaN Vec3 propagates NaN on normalize");

        const articulus::Quaternion<double> zero_q { 0.0, 0.0, 0.0, 0.0 };
        const articulus::Quaternion<double> zero_q_norm = zero_q.normalized();
        expect(zero_q_norm.w == 1.0 && zero_q_norm.x == 0.0 && zero_q_norm.y == 0.0
                && zero_q_norm.z == 0.0,
            "zero Quaternion normalizes to identity");
        const articulus::Quaternion<double> nan_q { nan, 0.0, 0.0, 0.0 };
        const articulus::Quaternion<double> nan_q_norm = nan_q.normalized();
        expect(std::isnan(nan_q_norm.w) && std::isnan(nan_q_norm.x) && std::isnan(nan_q_norm.y)
                && std::isnan(nan_q_norm.z),
            "NaN Quaternion propagates NaN on normalize");
    }

    void test_assertion_nan_rejection()
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const auto id = articulus::Mat3<double>::identity();

        articulus::Mat3<double> nan_mat = id;
        nan_mat.v[4] = nan;
        articulus::Mat3<double> all_nan { nan, nan, nan, nan, nan, nan, nan, nan, nan };
        articulus::Mat3<double> inf_mat = id;
        inf_mat.v[2] = inf;

        expect_throws_as<std::runtime_error>([&] { expect_matrix_near(nan_mat, id, 1e-3, "nan"); },
            "expect_matrix_near rejects NaN");
        expect_throws_as<std::runtime_error>(
            [&] { expect_matrix_near(all_nan, id, 1e-3, "all nan"); },
            "expect_matrix_near rejects all-NaN");
        expect_throws_as<std::runtime_error>([&] { expect_matrix_near(inf_mat, id, 1e-3, "inf"); },
            "expect_matrix_near rejects Inf");
        expect_throws_as<std::runtime_error>(
            [&] { expect_identity(nan_mat, 1e-3); }, "expect_identity rejects NaN");
        expect_throws_as<std::runtime_error>(
            [&] { expect_identity(inf_mat, 1e-3); }, "expect_identity rejects Inf");

        const articulus::SE3<double> id_pose = articulus::SE3<double>::identity();
        const articulus::SE3<double> nan_rot_pose { articulus::SO3<double>(nan_mat),
            articulus::Vec3<double> { } };
        const articulus::SE3<double> inf_rot_pose { articulus::SO3<double>(inf_mat),
            articulus::Vec3<double> { } };
        expect_throws_as<std::runtime_error>(
            [&] { expect_pose_near(nan_rot_pose, id_pose, 1e-3, "nan pose"); },
            "expect_pose_near rejects NaN rotation");
        expect_throws_as<std::runtime_error>(
            [&] { expect_pose_near(inf_rot_pose, id_pose, 1e-3, "inf pose"); },
            "expect_pose_near rejects Inf rotation");

        const std::vector<double> ok_v { 1.0, 2.0, 3.0 };
        const std::vector<double> nan_v { 1.0, nan, 3.0 };
        const std::vector<double> inf_v { 1.0, inf, 3.0 };
        expect_all_near_relative(ok_v, ok_v, 1e-12, "identical vectors");
        expect_throws_as<std::runtime_error>(
            [&] { expect_all_near_relative(nan_v, ok_v, 1e-3, "nan actual"); },
            "expect_all_near_relative rejects NaN actual");
        expect_throws_as<std::runtime_error>(
            [&] { expect_all_near_relative(ok_v, nan_v, 1e-3, "nan expected"); },
            "expect_all_near_relative rejects NaN expected");
        expect_throws_as<std::runtime_error>(
            [&] { expect_all_near_relative(inf_v, ok_v, 1e-3, "inf actual"); },
            "expect_all_near_relative rejects Inf actual");
        expect_throws_as<std::runtime_error>(
            [&] { expect_all_near_relative(ok_v, inf_v, 1e-3, "inf expected"); },
            "expect_all_near_relative rejects Inf expected");
        expect(std::isnan(max_abs_error(nan_v, ok_v)), "max_abs_error propagates NaN");

        verify_vector_near(ok_v, ok_v, 1e-12, "identical vectors");
        expect_throws_as<std::runtime_error>(
            [&] { verify_vector_near(nan_v, ok_v, 1e-3, "nan actual"); },
            "verify_vector_near rejects NaN actual");
        expect_throws_as<std::runtime_error>(
            [&] { verify_vector_near(ok_v, nan_v, 1e-3, "nan expected"); },
            "verify_vector_near rejects NaN expected");
        expect_throws_as<std::runtime_error>(
            [&] { verify_vector_near(inf_v, ok_v, 1e-3, "inf actual"); },
            "verify_vector_near rejects Inf actual");
        expect_throws_as<std::runtime_error>(
            [&] { verify_vector_near(ok_v, std::vector<double> { 1.0 }, 1e-3, "size"); },
            "verify_vector_near rejects size mismatch");

        expect_near(nan_propagating_max({ -2.0, 3.5, 1.0 }), 3.5, 0.0,
            "nan_propagating_max returns finite max");
        expect(std::isnan(nan_propagating_max({ nan, 1.0 })),
            "nan_propagating_max propagates leading NaN");
        expect(std::isnan(nan_propagating_max({ 1.0, nan, 2.0 })),
            "nan_propagating_max propagates middle NaN");
        expect(std::isnan(nan_propagating_max({ 1.0, nan })),
            "nan_propagating_max propagates trailing NaN");
        expect_throws_as<std::runtime_error>(
            [] { (void)nan_propagating_max({ }); }, "nan_propagating_max rejects empty list");

        expect_throws_with<std::invalid_argument>(
            [] { throw std::invalid_argument("expected diagnostic text"); }, "diagnostic",
            "expect_throws_with matches substring");
        expect_throws_as<std::runtime_error>(
            [] {
                expect_throws_with<std::invalid_argument>(
                    [] { throw std::invalid_argument("other text"); }, "diagnostic", "mismatch");
            },
            "expect_throws_with rejects wrong message");
    }

    TestCases cases()
    {
        return {
            { "math_constants", [] { test_math_constants(); } },
            { "constexpr_sqrt<float>", [] { test_constexpr_sqrt<float>(); } },
            { "constexpr_sqrt<double>", [] { test_constexpr_sqrt<double>(); } },
            { "spatial_math", [] { test_spatial_math(); } },
            { "symmetric_inertia_kernels", [] { test_symmetric_inertia_kernels(); } },
            { "vectors_and_matrices", [] { test_vectors_and_matrices(); } },
            { "spatial_identities", [] { test_spatial_identities(); } },
            { "nan_propagation", [] { test_nan_propagation(); } },
            { "assertion_nan_rejection", [] { test_assertion_nan_rejection(); } },
        };
    }

} // namespace articulus_test::scalar_math
