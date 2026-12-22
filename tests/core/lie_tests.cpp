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
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/small_rotation_case.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_lie
{

    void test_so2_so3_and_quaternion_edges()
    {
        using T = double;
        const T pi = articulus::math::constants<T>::pi;
        const std::array<T, 9> angles { 0.0, 1e-12, -1e-12, 1e-7, -1e-7, pi - 1e-10, -pi + 1e-10,
            pi, -pi };
        for (const T angle : angles) {
            const articulus::SO2<T> rotation = articulus::SO2<T>::exp(angle);
            const T expected = std::atan2(std::sin(angle), std::cos(angle));
            expect_near(rotation.log(), expected, 1e-14, "SO(2) logarithm edge");
            expect_near((rotation * rotation.inverse()).log(), 0.0, 1e-14, "SO(2) inverse edge");
        }

        const std::array<articulus::Vec3<T>, 8> edge_vectors { articulus::Vec3<T> { 0, 0, 0 },
            { 1e-12, -2e-12, 3e-12 }, { pi, 0, 0 }, { 0, pi, 0 }, { 0, 0, -pi }, { 0.3, -0.4, 0.5 },
            { 0.0, 0.0, pi - 1e-8 }, { -0.2, 0.1, -0.3 } };

        for (const auto& tangent : edge_vectors) {
            const articulus::Quaternion<T> quaternion = articulus::Quaternion<T>::exp(tangent);
            expect_near(quaternion.squared_norm(), 1.0, 1e-13, "quaternion exp normalization");
            expect_vec_near(quaternion.log(), tangent, 3e-10, "quaternion logarithm edge");
            const articulus::Mat3<T> matrix = quaternion.matrix();
            expect_identity(matrix.transpose() * matrix, 1e-12);
            expect_near(matrix.determinant(), 1.0, 1e-12, "quaternion rotation determinant");
            expect_matrix_near(articulus::Quaternion<T>::from_matrix(matrix).matrix(), matrix,
                1e-12, "quaternion matrix round trip");

            const articulus::SO3<T> rotation { matrix };
            const articulus::SO3<T> reconstructed = articulus::SO3<T>::exp(rotation.log());
            expect_matrix_near(reconstructed.matrix(), matrix, 2e-10, "SO(3) exp/log edge");
            const articulus::Vec3<T> recovered_tangent = rotation.log();
            expect_identity(articulus::SO3<T>::left_jacobian(recovered_tangent)
                    * articulus::SO3<T>::left_jacobian_inverse(recovered_tangent),
                1e-8);
            expect_identity(articulus::SO3<T>::right_jacobian(recovered_tangent)
                    * articulus::SO3<T>::right_jacobian_inverse(recovered_tangent),
                1e-8);
            expect_matrix_near(articulus::Quaternion<T>::exp(quaternion.log()).matrix(), matrix,
                2e-10, "quaternion exp/log edge");

            const articulus::Quaternion<T> negated { -quaternion.w, -quaternion.x, -quaternion.y,
                -quaternion.z };
            expect_matrix_near(negated.matrix(), matrix, 1e-12, "quaternion sign equivalence");
            expect_matrix_near(articulus::Quaternion<T>::exp(negated.log()).matrix(), matrix, 2e-10,
                "negative quaternion logarithm");
        }

        const std::array<articulus::Vec3<T>, 3> near_pi_axes = {
            articulus::Vec3<T> { 1.0, 2.0, -3.0 }.normalized(),
            articulus::Vec3<T> { -4.0, 1.0, 2.0 }.normalized(),
            articulus::Vec3<T> { 0.2, -0.9, 0.4 }.normalized(),
        };
        for (const auto& axis : near_pi_axes) {
            for (const T distance : { 1e-4, 1e-6, 1e-8, 1e-10 }) {
                const articulus::Vec3<T> tangent = axis * (pi - distance);
                const articulus::SO3<T> rotation = articulus::SO3<T>::exp(tangent);
                const articulus::Vec3<T> recovered = rotation.log();
                expect_vec_near(recovered, tangent, 3e-8, "SO(3) arbitrary near-pi logarithm");
                expect_matrix_near(articulus::SO3<T>::exp(recovered).matrix(), rotation.matrix(),
                    3e-10, "SO(3) arbitrary near-pi reconstruction");
            }
        }

        Random random(0x9c2d1371ULL);
        for (int iteration = 0; iteration < 512; ++iteration) {
            const articulus::Vec3<T> tangent
                = random.axis() * random.uniform(-pi + 1e-6, pi - 1e-6);
            const articulus::SO3<T> first = articulus::SO3<T>::exp(tangent);
            const articulus::SO3<T> second = random.rotation();
            const articulus::SO3<T> composed = first * second;
            const articulus::Vec3<T> probe = random.vector(-1.0, 1.0);
            expect_vec_near(composed.act(probe), first.act(second.act(probe)), 1e-12,
                "SO(3) action composition");
            expect_matrix_near(articulus::SO3<T>::exp(composed.log()).matrix(), composed.matrix(),
                3e-10, "SO(3) random exp/log");

            const articulus::Mat3<T> left_jacobian = articulus::SO3<T>::left_jacobian(tangent);
            const articulus::Mat3<T> left_inverse
                = articulus::SO3<T>::left_jacobian_inverse(tangent);
            const articulus::Mat3<T> right_jacobian = articulus::SO3<T>::right_jacobian(tangent);
            const articulus::Mat3<T> right_inverse
                = articulus::SO3<T>::right_jacobian_inverse(tangent);
            expect_identity(left_jacobian * left_inverse, 2e-10);
            expect_identity(right_jacobian * right_inverse, 2e-10);
        }
    }

    void test_se2_and_se3_manifolds()
    {
        using T = double;
        const T pi = articulus::math::constants<T>::pi;
        const std::array<T, 7> angles { 0.0, 1e-12, -1e-12, 1e-7, -1e-7, pi - 1e-8, -pi };
        for (const T angle : angles) {
            const articulus::Twist3<T> tangent { angle, { 0.4, -0.8 } };
            const articulus::SE2<T> pose = articulus::SE2<T>::exp(tangent);
            expect_se2_near(articulus::SE2<T>::exp(pose.log()), pose, 2e-10, "SE(2) exp/log edge");
            expect_se2_near(
                pose.inverse() * pose, articulus::SE2<T>::identity(), 2e-10, "SE(2) inverse edge");
        }

        Random random(0x4b7e21d5ULL);
        for (int iteration = 0; iteration < 512; ++iteration) {
            const articulus::Twist3<T> first_tangent { random.uniform(-pi + 1e-6, pi - 1e-6),
                random.vector2(-2.0, 2.0) };
            const articulus::Twist3<T> second_tangent { random.uniform(-pi + 1e-6, pi - 1e-6),
                random.vector2(-2.0, 2.0) };
            const articulus::SE2<T> first = articulus::SE2<T>::exp(first_tangent);
            const articulus::SE2<T> second = articulus::SE2<T>::exp(second_tangent);
            expect_se2_near(
                articulus::SE2<T>::exp(first.log()), first, 3e-10, "SE(2) random exp/log");
            expect_se2_near(first * second, articulus::SE2<T>::exp((first * second).log()), 3e-10,
                "SE(2) group reconstruction");
            const articulus::Twist3<T> probe { random.uniform(-1.0, 1.0),
                random.vector2(-1.0, 1.0) };
            const auto lhs = (first * second).adjoint(probe);
            const auto rhs = first.adjoint(second.adjoint(probe));
            expect_near(lhs.angular, rhs.angular, 2e-12, "SE(2) adjoint composition angular");
            expect_vec2_near(lhs.linear, rhs.linear, 2e-12, "SE(2) adjoint composition linear");
        }

        const std::array<articulus::Vec3<T>, 7> angular_edges { articulus::Vec3<T> { },
            { 1e-12, -2e-12, 3e-12 }, { pi, 0, 0 }, { 0, -pi, 0 }, { 0, 0, pi - 1e-8 },
            { 0.2, -0.3, 0.4 }, { -0.5, 0.1, -0.2 } };
        for (const auto& angular : angular_edges) {
            const articulus::Twist6<T> tangent { angular, { 0.4, -0.7, 1.1 } };
            const articulus::SE3<T> pose = articulus::SE3<T>::exp(tangent);
            expect_pose_near(articulus::SE3<T>::exp(pose.log()), pose, 4e-9, "SE(3) exp/log edge");
            expect_pose_near(
                pose.inverse() * pose, articulus::SE3<T>::identity(), 4e-9, "SE(3) inverse edge");
        }

        const std::array<articulus::Vec3<T>, 3> se3_near_pi_axes = {
            articulus::Vec3<T> { 1.0, 2.0, -3.0 }.normalized(),
            articulus::Vec3<T> { -4.0, 1.0, 2.0 }.normalized(),
            articulus::Vec3<T> { 0.2, -0.9, 0.4 }.normalized(),
        };
        for (const auto& axis : se3_near_pi_axes) {
            for (const T distance : { 1e-4, 1e-6, 1e-8, 1e-10 }) {
                const articulus::Twist6<T> tangent { axis * (pi - distance),
                    { 2.5, -1.75, 0.625 } };
                const articulus::SE3<T> pose = articulus::SE3<T>::exp(tangent);
                const articulus::Twist6<T> recovered = pose.log();
                expect_vec_near(recovered.angular, tangent.angular, 3e-8,
                    "SE(3) arbitrary near-pi angular logarithm");
                expect_vec_near(recovered.linear, tangent.linear, 3e-8,
                    "SE(3) arbitrary near-pi linear logarithm");
                expect_pose_near(articulus::SE3<T>::exp(recovered), pose, 3e-10,
                    "SE(3) arbitrary near-pi reconstruction");
            }
        }

        for (int iteration = 0; iteration < 512; ++iteration) {
            const articulus::Twist6<T> first_tangent {
                random.axis() * random.uniform(-pi + 1e-6, pi - 1e-6), random.vector(-2.0, 2.0)
            };
            const articulus::Twist6<T> second_tangent {
                random.axis() * random.uniform(-pi + 1e-6, pi - 1e-6), random.vector(-2.0, 2.0)
            };
            const articulus::SE3<T> first = articulus::SE3<T>::exp(first_tangent);
            const articulus::SE3<T> second = articulus::SE3<T>::exp(second_tangent);
            const articulus::SE3<T> composed = first * second;
            expect_pose_near(
                articulus::SE3<T>::exp(composed.log()), composed, 5e-9, "SE(3) random exp/log");
            const articulus::Twist6<T> probe { random.vector(-1.0, 1.0), random.vector(-1.0, 1.0) };
            expect_twist_near((first * second).adjoint(probe), first.adjoint(second.adjoint(probe)),
                3e-12, "SE(3) adjoint composition");
        }
    }

    void test_se3_float_log_edges()
    {
        using T = float;
        const T float_pi = articulus::math::constants<T>::pi;
        const articulus::Vec3<T> axis = articulus::Vec3<T> { 1.0F, -2.0F, 3.0F }.normalized();
        const std::array<T, 5> angles { 0.0F, 1e-7F, 1e-5F, 1e-3F, float_pi - 1e-5F };

        for (const T angle : angles) {
            const articulus::Twist6<T> tangent { axis * angle, { 2.5F, -1.75F, 0.625F } };
            const articulus::SE3<T> pose = articulus::SE3<T>::exp(tangent);
            const articulus::Twist6<T> recovered = pose.log();
            const articulus::SE3<T> reconstructed = articulus::SE3<T>::exp(recovered);
            expect_pose_near(reconstructed, pose, 2e-5F, "SE(3) float exp/log edge");
            expect_vec_near(
                recovered.linear, tangent.linear, 2e-5F, "SE(3) float linear logarithm edge");
        }
    }

    // SE(3)/SE(2) exponentials, logarithms and the inverse SO(3) Jacobian must be
    // accurate to a few eps at every angle. The previous code evaluated 1 - cos
    // (theta), which cancels for small angles: about 200 float eps near 1.7
    // degrees and up to ~7e4 double eps at 1e-3 rad. The older float test used
    // an absolute tolerance of 2e-5 (about 170 eps), which hid it.
    template <class T> void test_small_angle_accuracy()
    {
        using LD = long double;
        const LD epsilon = std::numeric_limits<T>::epsilon();
        const LD bound = 8.0L * epsilon;
        Random random(2024);

        const auto lift = [](const articulus::Vec3<T>& v) {
            return articulus::Vec3<LD> { static_cast<LD>(v.x), static_cast<LD>(v.y),
                static_cast<LD>(v.z) };
        };
        const auto lift_rotation = [](const articulus::Mat3<T>& m) {
            articulus::Mat3<LD> result;
            for (int i = 0; i < 9; ++i) {
                result.v[i] = static_cast<LD>(m.v[i]);
            }
            return result;
        };
        const auto distance = [](const articulus::Vec3<T>& a, const articulus::Vec3<LD>& b) {
            const LD dx = static_cast<LD>(a.x) - b.x;
            const LD dy = static_cast<LD>(a.y) - b.y;
            const LD dz = static_cast<LD>(a.z) - b.z;
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        };
        const auto scale = [](LD norm) { return LD(1) + norm; };

        for (const double angle :
            { 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 0.0186, 0.03, 0.05, 0.1, 0.3, 1.0, 3.0 }) {
            for (int trial = 0; trial < 60; ++trial) {
                const articulus::Vec3<double> axis = random.axis();
                const articulus::Vec3<T> w { static_cast<T>(axis.x * angle),
                    static_cast<T>(axis.y * angle), static_cast<T>(axis.z * angle) };
                const articulus::Vec3<T> p { static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)) };
                const std::string where = " (angle " + std::to_string(angle) + ")";

                // SE(3) exponential: translation of exp(w, p).
                const articulus::SE3<T> pose = articulus::SE3<T>::exp({ w, p });
                const articulus::SE3<LD> pose_reference
                    = articulus::SE3<LD>::exp({ lift(w), lift(p) });
                expect(distance(pose.translation, pose_reference.translation)
                        <= bound * scale(pose_reference.translation.norm()),
                    "SE(3) exp translation inaccurate" + where);

                // SE(3) logarithm of that same pose, against the long-double
                // logarithm of the same rounded pose.
                const articulus::SE3<LD> rounded { articulus::SO3<LD> {
                                                       lift_rotation(pose.rotation.matrix()) },
                    lift(pose.translation) };
                const articulus::Twist6<LD> log_reference = rounded.log();
                const articulus::Twist6<T> log_value = pose.log();
                expect(distance(log_value.linear, log_reference.linear)
                        <= bound * scale(log_reference.linear.norm()),
                    "SE(3) log linear part inaccurate" + where);

                // Inverse SO(3) Jacobian, entry by entry.
                const articulus::Mat3<T> inverse = articulus::SO3<T>::left_jacobian_inverse(w);
                const articulus::Mat3<LD> inverse_reference
                    = articulus::SO3<LD>::left_jacobian_inverse(lift(w));
                for (int i = 0; i < 9; ++i) {
                    expect(
                        std::fabs(static_cast<LD>(inverse.v[i]) - inverse_reference.v[i]) <= bound,
                        "SO(3) inverse left Jacobian inaccurate" + where);
                }

                // SE(2) exponential and logarithm.
                const T theta = static_cast<T>(angle * (trial % 2 == 0 ? 1.0 : -1.0));
                const articulus::SE2<T> planar = articulus::SE2<T>::exp({ theta, { p.x, p.y } });
                const articulus::SE2<LD> planar_reference = articulus::SE2<LD>::exp(
                    { static_cast<LD>(theta), { static_cast<LD>(p.x), static_cast<LD>(p.y) } });
                expect(std::hypot(
                           static_cast<LD>(planar.translation.x) - planar_reference.translation.x,
                           static_cast<LD>(planar.translation.y) - planar_reference.translation.y)
                        <= bound
                            * scale(std::hypot(
                                planar_reference.translation.x, planar_reference.translation.y)),
                    "SE(2) exp translation inaccurate" + where);
                const articulus::SE2<LD> planar_rounded {
                    articulus::SO2<LD> { static_cast<LD>(planar.rotation.angle) },
                    { static_cast<LD>(planar.translation.x), static_cast<LD>(planar.translation.y) }
                };
                const articulus::Twist3<LD> planar_log_reference = planar_rounded.log();
                const articulus::Twist3<T> planar_log = planar.log();
                expect(
                    std::hypot(static_cast<LD>(planar_log.linear.x) - planar_log_reference.linear.x,
                        static_cast<LD>(planar_log.linear.y) - planar_log_reference.linear.y)
                        <= bound
                            * scale(std::hypot(
                                planar_log_reference.linear.x, planar_log_reference.linear.y)),
                    "SE(2) log linear part inaccurate" + where);
            }
        }
    }

    // The same accuracy through the public configuration API, for a free joint
    // and a planar joint whose relative rotation sweeps 1e-4 .. 0.3 rad.
    template <class T> void test_small_rotation_difference_accuracy()
    {
        const int batch = 27;
        const auto model = make_small_rotation_model<T>();
        const auto reference = make_small_rotation_case<T>(batch);
        std::vector<T> difference(static_cast<std::size_t>(reference.nv) * batch);
        for (int robot = 0; robot < batch; ++robot) {
            const std::size_t r = static_cast<std::size_t>(robot);
            articulus::difference(model, reference.q_from.data() + r * reference.nq,
                reference.q_to.data() + r * reference.nq, difference.data() + r * reference.nv);
        }
        expect_small_rotation_result(difference, reference, "scalar difference()");
    }

    // Partial-fraction forms of the inverse-Jacobian coefficient beta = (1 - alpha) / theta^2 and
    // of beta'(theta) / theta, from (theta/2) cot(theta/2) = 1 - 2 theta^2 sum_k 1 / (a_k -
    // theta^2) with a_k = (2 pi k)^2:
    //   beta = 2 sum_k 1 / (a_k - theta^2),   beta' / theta = 4 sum_k 1 / (a_k - theta^2)^2.
    // Every term is positive, so neither cancels at any angle below 2 pi. The tails beyond K are
    // their midpoint integrals.
    inline long double reference_beta(long double theta2)
    {
        const long double pi = 3.141592653589793238462643383279502884L;
        const int K = 20000;
        long double sum = 0;
        for (int k = K; k >= 1; --k) {
            sum += 1 / (4 * pi * pi * static_cast<long double>(k) * k - theta2);
        }
        const long double tail = K + 0.5L;
        return 2 * (sum + 1 / (4 * pi * pi * tail));
    }

    inline long double reference_beta_dot_over_theta(long double theta2)
    {
        const long double pi = 3.141592653589793238462643383279502884L;
        const int K = 20000;
        long double sum = 0;
        for (int k = K; k >= 1; --k) {
            const long double a = 4 * pi * pi * static_cast<long double>(k) * k - theta2;
            sum += 1 / (a * a);
        }
        const long double tail = K + 0.5L;
        return 4 * (sum + 1 / (3 * 16 * pi * pi * pi * pi * tail * tail * tail));
    }

    // beta'(theta)/theta, and the SE(3) exponential's right Jacobian it enters, across 1e-6 .. 3
    // rad. The closed form of beta'/theta cancels two terms of size 2/theta^4 against a value of
    // 1/360, so it loses about 720 eps / theta^4 relative; the Taylor series covers theta < 2.
    template <class T> void test_exp_right_jacobian_accuracy()
    {
        using LD = long double;
        const LD eps = std::numeric_limits<T>::epsilon();
        Random random(37);
        const auto lift = [](const articulus::Vec3<T>& v) {
            return articulus::Vec3<LD> { static_cast<LD>(v.x), static_cast<LD>(v.y),
                static_cast<LD>(v.z) };
        };
        const auto max_difference = [](const articulus::Vec3<T>& a, const articulus::Vec3<LD>& b) {
            return std::max({ std::fabs(static_cast<LD>(a.x) - b.x),
                std::fabs(static_cast<LD>(a.y) - b.y), std::fabs(static_cast<LD>(a.z) - b.z) });
        };

        LD worst_beta_dot = 0;
        LD worst_action = 0;
        for (int step = 0; step <= 64; ++step) {
            const double angle = std::pow(10.0, -6.0 + step * (6.0 + std::log10(3.0)) / 64.0);
            const T theta = static_cast<T>(angle);
            const T theta2 = theta * theta;
            const LD beta_dot_reference = reference_beta_dot_over_theta(static_cast<LD>(theta2));
            const LD beta_dot
                = static_cast<LD>(articulus::SO3<T>::right_jacobian_beta_dot_over_theta(theta2));
            worst_beta_dot = std::max(
                worst_beta_dot, std::fabs(beta_dot - beta_dot_reference) / beta_dot_reference);

            for (int trial = 0; trial < 8; ++trial) {
                const articulus::Vec3<double> axis = random.axis();
                const articulus::Vec3<T> phi { static_cast<T>(axis.x * angle),
                    static_cast<T>(axis.y * angle), static_cast<T>(axis.z * angle) };
                const articulus::Vec3<T> rho { static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)) };
                const articulus::Twist6<T> direction {
                    { static_cast<T>(random.uniform(-1.0, 1.0)),
                        static_cast<T>(random.uniform(-1.0, 1.0)),
                        static_cast<T>(random.uniform(-1.0, 1.0)) },
                    { static_cast<T>(random.uniform(-1.0, 1.0)),
                        static_cast<T>(random.uniform(-1.0, 1.0)),
                        static_cast<T>(random.uniform(-1.0, 1.0)) }
                };
                const articulus::Twist6<T> value
                    = articulus::SE3<T>::exp_right_jacobian_action({ phi, rho }, direction);

                const articulus::Vec3<LD> w = lift(phi);
                const LD w2 = w.squared_norm();
                const articulus::Vec3<LD> p = articulus::SO3<LD>::left_jacobian(w) * lift(rho);
                const articulus::Mat3<LD> jr = articulus::SO3<LD>::right_jacobian(w);
                const articulus::Vec3<LD> correction
                    = articulus::SE3<LD>::jacobian_correction_action(w, p, reference_beta(w2),
                        reference_beta_dot_over_theta(w2), w2, lift(direction.angular));
                const articulus::Vec3<LD> angular = jr * lift(direction.angular);
                const articulus::Vec3<LD> linear = jr * (lift(direction.linear) - correction);
                worst_action = std::max({ worst_action, max_difference(value.angular, angular),
                    max_difference(value.linear, linear) });
            }
        }
        std::cout << "  max relative beta_dot error " << static_cast<double>(worst_beta_dot / eps)
                  << " eps, max absolute exp_right_jacobian_action error "
                  << static_cast<double>(worst_action / eps) << " eps\n";
        expect(worst_beta_dot <= 64 * eps, "right_jacobian_beta_dot_over_theta inaccurate");
        expect(worst_action <= 64 * eps, "SE3::exp_right_jacobian_action inaccurate");
    }

    // At theta = 2 k pi the left Jacobian of SO(3) is singular, but the SE(3) exponential's right
    // Jacobian is finite: its action matches long-double central differences of Exp there and next
    // to it, and the transpose action is its transpose.
    template <class T> void test_exp_right_jacobian_at_full_turns()
    {
        using LD = long double;
        const LD pi = 3.141592653589793238462643383279502884L;
        const LD eps = std::numeric_limits<T>::epsilon();
        Random random(41);
        const auto lift = [](const articulus::Twist6<T>& t) {
            return articulus::Twist6<LD> { { static_cast<LD>(t.angular.x),
                                               static_cast<LD>(t.angular.y),
                                               static_cast<LD>(t.angular.z) },
                { static_cast<LD>(t.linear.x), static_cast<LD>(t.linear.y),
                    static_cast<LD>(t.linear.z) } };
        };
        const auto random_twist = [&] {
            return articulus::Twist6<T> { { static_cast<T>(random.uniform(-1.0, 1.0)),
                                              static_cast<T>(random.uniform(-1.0, 1.0)),
                                              static_cast<T>(random.uniform(-1.0, 1.0)) },
                { static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)),
                    static_cast<T>(random.uniform(-1.0, 1.0)) } };
        };
        const auto dot = [](const articulus::Twist6<T>& a, const articulus::Twist6<T>& b) {
            return static_cast<LD>(a.angular.dot(b.angular))
                + static_cast<LD>(a.linear.dot(b.linear));
        };
        for (const LD angle :
            { 2 * pi, 2 * pi * (1 + 1e-6L), 2 * pi * (1 - 1e-4L), 4 * pi, 6 * pi }) {
            for (int trial = 0; trial < 8; ++trial) {
                const articulus::Vec3<double> axis = random.axis();
                articulus::Twist6<T> xi = random_twist();
                xi.angular = { static_cast<T>(axis.x * angle), static_cast<T>(axis.y * angle),
                    static_cast<T>(axis.z * angle) };
                const articulus::Twist6<T> direction = random_twist();
                const articulus::Twist6<T> cotangent = random_twist();
                const articulus::Twist6<T> value
                    = articulus::SE3<T>::exp_right_jacobian_action(xi, direction);
                const articulus::Twist6<T> transpose
                    = articulus::SE3<T>::exp_right_jacobian_transpose_action(xi, cotangent);

                const LD h = 1e-5L;
                const articulus::Twist6<LD> x = lift(xi);
                const articulus::Twist6<LD> d = lift(direction);
                const articulus::SE3<LD> base_inverse = articulus::SE3<LD>::exp(x).inverse();
                const auto step = [&](LD sign) {
                    const articulus::Twist6<LD> moved { x.angular + d.angular * (sign * h),
                        x.linear + d.linear * (sign * h) };
                    return (base_inverse * articulus::SE3<LD>::exp(moved)).log();
                };
                const articulus::Twist6<LD> plus = step(1);
                const articulus::Twist6<LD> minus = step(-1);
                const LD components[6][2] = {
                    { value.angular.x, (plus.angular.x - minus.angular.x) / (2 * h) },
                    { value.angular.y, (plus.angular.y - minus.angular.y) / (2 * h) },
                    { value.angular.z, (plus.angular.z - minus.angular.z) / (2 * h) },
                    { value.linear.x, (plus.linear.x - minus.linear.x) / (2 * h) },
                    { value.linear.y, (plus.linear.y - minus.linear.y) / (2 * h) },
                    { value.linear.z, (plus.linear.z - minus.linear.z) / (2 * h) },
                };
                const std::string where = " at theta " + std::to_string(static_cast<double>(angle));
                for (const auto& [got, want] : components) {
                    expect(std::isfinite(static_cast<double>(got)),
                        "SE3::exp_right_jacobian_action not finite" + where);
                    expect(std::fabs(got - want)
                            <= std::max(LD(256) * eps, LD(1e-7)) * std::max(LD(1), std::fabs(want)),
                        "SE3::exp_right_jacobian_action differs from Exp's differences" + where);
                }
                const LD forward = dot(value, cotangent);
                const LD backward = dot(direction, transpose);
                expect(std::fabs(forward - backward)
                        <= LD(256) * eps * std::max(LD(1), std::fabs(forward)),
                    "SE3::exp_right_jacobian_transpose_action is not the transpose" + where);
            }
        }
    }

    // The Gram-Schmidt decoders have no rotation where a is zero or b is parallel to it (b zero
    // included): there the decoders and their derivatives are NaN, never a matrix with zero
    // columns. Inputs that only come close keep a proper rotation.
    template <class T> void test_gram_schmidt_degenerate_inputs()
    {
        using V = articulus::Vec3<T>;
        const auto all_nan = [](std::initializer_list<T> values) {
            return std::all_of(values.begin(), values.end(), [](T x) { return std::isnan(x); });
        };
        const auto nan_vec = [&](const V& v) { return all_nan({ v.x, v.y, v.z }); };
        const auto nan_matrix = [&](const articulus::Mat3<T>& m) {
            return all_nan({ m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), m(2, 0), m(2, 1),
                m(2, 2) });
        };
        const V t { T(1), T(2), T(3) };
        const V one { T(1), T(1), T(1) };
        const articulus::RotationGramSchmidtTangent<T> degenerate[] = {
            { V { T(0), T(0), T(0) }, V { T(0), T(1), T(0) } }, // a zero
            { V { T(1), T(0), T(0) }, V { T(2), T(0), T(0) } }, // b parallel to a
            { V { T(1), T(2), T(3) }, V { T(-2), T(-4), T(-6) } }, // b antiparallel
            { V { T(1), T(0), T(0) }, V { T(0), T(0), T(0) } }, // b zero
        };
        for (const auto& z : degenerate) {
            expect(nan_matrix(articulus::SO3<T>::from_gram_schmidt(z).matrix()), "SO3 decoder");
            expect(nan_vec(articulus::SO3<T>::from_gram_schmidt_jvp(z, { one, one })), "SO3 JVP");
            const auto vjp = articulus::SO3<T>::from_gram_schmidt_vjp(z, one);
            expect(nan_vec(vjp.a) && nan_vec(vjp.b), "SO3 VJP");
            const articulus::GramSchmidtTangent<T> pose { z.a, z.b, t };
            const auto decoded = articulus::SE3<T>::from_gram_schmidt(pose);
            expect(nan_matrix(decoded.rotation.matrix()) && nan_vec(decoded.translation),
                "SE3 decoder");
            const auto jvp = articulus::SE3<T>::from_gram_schmidt_jvp(pose, { one, one, one });
            expect(nan_vec(jvp.angular) && nan_vec(jvp.linear), "SE3 JVP");
            const auto pose_vjp = articulus::SE3<T>::from_gram_schmidt_vjp(pose, { one, one });
            expect(nan_vec(pose_vjp.a) && nan_vec(pose_vjp.b) && nan_vec(pose_vjp.t), "SE3 VJP");
        }
        const auto planar = articulus::SE2<T>::from_gram_schmidt(
            { articulus::Vec2<T> { T(0), T(0) }, articulus::Vec2<T> { T(1), T(1) } });
        expect(std::isnan(planar.rotation.angle), "SE2 decoder of a zero direction");

        const T tilt = std::is_same_v<T, float> ? T(1e-3) : T(1e-6);
        const articulus::RotationGramSchmidtTangent<T> resolvable[] = {
            { V { T(1), T(0), T(0) }, V { T(1), tilt, T(0) } },
            // The smallest a whose squared norm does not underflow, times 16.
            { V { T(16) * std::sqrt(std::numeric_limits<T>::min()), T(0), T(0) },
                V { T(0), T(1), T(0) } },
            { V { T(0.3), T(-1), T(2) }, V { T(1), T(0.5), T(-0.2) } },
        };
        for (const auto& z : resolvable) {
            const articulus::Mat3<T> R = articulus::SO3<T>::from_gram_schmidt(z).matrix();
            const articulus::Mat3<T> gram = R.transpose() * R;
            T worst = std::fabs(R.determinant() - T(1));
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const T err = std::fabs(gram(i, j) - (i == j ? T(1) : T(0)));
                    if (std::isnan(err) || (!std::isnan(worst) && err > worst)) {
                        worst = err;
                    }
                }
            }
            // Orthogonality is lost like eps |b| / |c|, c the part of b off a's direction.
            const articulus::Vec3<T> r1 = z.a.normalized();
            const articulus::Vec3<T> c = z.b - r1 * r1.dot(z.b);
            const T conditioning = std::sqrt(z.b.squared_norm() / c.squared_norm());
            expect(worst <= T(16) * std::numeric_limits<T>::epsilon() * conditioning,
                "a resolvable input keeps a proper rotation");
        }
    }

    // Quaternion::exp must be accurate at every angle. Its small-angle branch
    // once normalized (1, w/2), which is only correct to O(theta^2): up to ~1500
    // double eps (and ~20 float eps) just below the cutoff. The reference is an
    // independent long-double sin/cos evaluation.
    template <class T> void test_quaternion_exp_accuracy()
    {
        using LD = long double;
        const LD eps = std::numeric_limits<T>::epsilon();
        Random random(31);
        for (const double angle : { 1e-6, 1e-5, 3e-5, 6e-5, 1e-4, 1.2e-4, 2e-4, 2.4e-4, 1e-3, 1e-2,
                 0.0186, 0.03, 0.037, 0.05, 0.1, 1.0, 3.0 }) {
            for (int trial = 0; trial < 100; ++trial) {
                const articulus::Vec3<double> axis = random.axis();
                const articulus::Vec3<T> w { static_cast<T>(axis.x * angle),
                    static_cast<T>(axis.y * angle), static_cast<T>(axis.z * angle) };
                const LD wx = w.x;
                const LD wy = w.y;
                const LD wz = w.z;
                const LD theta = std::sqrt(wx * wx + wy * wy + wz * wz);
                const LD half = theta / 2;
                const LD expected[4] = { std::cos(half), wx * std::sin(half) / theta,
                    wy * std::sin(half) / theta, wz * std::sin(half) / theta };
                const articulus::Quaternion<T> q = articulus::Quaternion<T>::exp(w);
                const T actual[4] = { q.w, q.x, q.y, q.z };
                for (int i = 0; i < 4; ++i) {
                    expect(std::fabs(static_cast<LD>(actual[i]) - expected[i]) <= LD(8) * eps,
                        "Quaternion::exp inaccurate (angle " + std::to_string(angle) + ")");
                }
            }
        }
    }

    // Free-joint integration is q * exp(v dt) as a quaternion product. It must
    //  - stay on q's own sign, so trajectories are continuous (it once went
    //    through a rotation matrix and back, which picks an arbitrary sign: 9 flips
    //    in 2000 steps, and -identity came back as +identity),
    //  - agree with SO3Joint::integrate on the rotation part,
    //  - represent the same pose as pose(q) * SE3::exp(v dt) for any step size,
    //  - not let the stored norm drift.
    template <class T> void test_se3_integrate_convention()
    {
        using LD = long double;
        const T eps = std::numeric_limits<T>::epsilon();
        articulus::SE3Joint<T> free_joint;
        articulus::SO3Joint<T> spherical_joint;

        // Continuity along a long trajectory (about 60 rad in total).
        {
            T q[7] = { 1, 0, 0, 0, 0, 0, 0 };
            T next[7];
            const T v[6] = { 0, 0, 3, T(0.1), 0, 0 };
            for (int step = 0; step < 2000; ++step) {
                free_joint.integrate(q, v, T(0.01), next);
                const T dot = q[0] * next[0] + q[1] * next[1] + q[2] * next[2] + q[3] * next[3];
                expect(dot > T(0), "free-joint quaternion flipped sign along a trajectory");
                const T norm
                    = next[0] * next[0] + next[1] * next[1] + next[2] * next[2] + next[3] * next[3];
                expect(std::fabs(norm - T(1)) < T(20) * eps, "free-joint quaternion norm drifted");
                for (int i = 0; i < 7; ++i) {
                    q[i] = next[i];
                }
            }
        }

        // -identity is the same rotation as identity; a small step must not
        // change which representative is stored.
        {
            const T q[7] = { -1, 0, 0, 0, 0, 0, 0 };
            const T v[6] = { 0, 0, T(0.01), 0, 0, 0 };
            T next[7];
            free_joint.integrate(q, v, T(1), next);
            expect(
                next[0] < T(-0.99), "free-joint integrate changed the quaternion representative");
        }

        Random random(77);
        for (const double angle :
            { 1e-6, 3e-5, 1e-4, 2e-4, 1e-3, 0.03, 0.1, 1.0, 3.0, 3.14159, 4.0, 6.0 }) {
            for (int trial = 0; trial < 100; ++trial) {
                const double sign = trial % 2 == 0 ? 1.0 : -1.0;
                const articulus::Quaternion<double> start
                    = articulus::Quaternion<double>::exp(random.vector(-2.0, 2.0));
                const articulus::Vec3<double> axis = random.axis();
                const T q[7] = { static_cast<T>(sign * start.w), static_cast<T>(sign * start.x),
                    static_cast<T>(sign * start.y), static_cast<T>(sign * start.z),
                    static_cast<T>(random.uniform(-1, 1)), static_cast<T>(random.uniform(-1, 1)),
                    static_cast<T>(random.uniform(-1, 1)) };
                const T v[6] = { static_cast<T>(axis.x * angle), static_cast<T>(axis.y * angle),
                    static_cast<T>(axis.z * angle), static_cast<T>(random.uniform(-1, 1)),
                    static_cast<T>(random.uniform(-1, 1)), static_cast<T>(random.uniform(-1, 1)) };
                T next[7];
                free_joint.integrate(q, v, T(1), next);
                const std::string where = " (angle " + std::to_string(angle) + ")";

                // The rotation part is exactly what SO3Joint produces.
                T spherical_next[4];
                spherical_joint.integrate(q, v, T(1), spherical_next);
                for (int i = 0; i < 4; ++i) {
                    expect(std::fabs(next[i] - spherical_next[i]) <= T(8) * eps,
                        "free-joint rotation differs from SO3Joint::integrate" + where);
                }

                // The same pose as pose(q) * exp(v), in long double.
                LD q_ld[7];
                for (int i = 0; i < 7; ++i) {
                    q_ld[i] = static_cast<LD>(q[i]);
                }
                const articulus::SE3<LD> reference = articulus::SE3Joint<LD> { }.pose(q_ld)
                    * articulus::SE3<LD>::exp({ { static_cast<LD>(v[0]), static_cast<LD>(v[1]),
                                                    static_cast<LD>(v[2]) },
                        { static_cast<LD>(v[3]), static_cast<LD>(v[4]), static_cast<LD>(v[5]) } });
                LD next_ld[7];
                for (int i = 0; i < 7; ++i) {
                    next_ld[i] = static_cast<LD>(next[i]);
                }
                const articulus::SE3<LD> actual = articulus::SE3Joint<LD> { }.pose(next_ld);
                const LD bound = LD(8) * eps;
                for (int i = 0; i < 9; ++i) {
                    expect(
                        std::fabs(actual.rotation.matrix().v[i] - reference.rotation.matrix().v[i])
                            <= bound,
                        "free-joint integrate rotation differs from pose composition" + where);
                }
                expect(std::fabs(actual.translation.x - reference.translation.x) <= bound * 4
                        && std::fabs(actual.translation.y - reference.translation.y) <= bound * 4
                        && std::fabs(actual.translation.z - reference.translation.z) <= bound * 4,
                    "free-joint integrate translation differs from pose composition" + where);
            }
        }
    }

    // The same convention through the public configuration API, for a free and a
    // planar joint, with both quaternion representatives and steps up to 5 rad.
    template <class T> void test_integrate_matches_long_double()
    {
        const int batch = 32;
        const auto model = make_small_rotation_model<T>();
        const auto reference = make_integrate_case<T>(batch);
        std::vector<T> next(static_cast<std::size_t>(reference.nq) * batch);
        for (int robot = 0; robot < batch; ++robot) {
            const std::size_t r = static_cast<std::size_t>(robot);
            articulus::integrate(model, reference.q.data() + r * reference.nq,
                reference.v.data() + r * reference.nv, reference.dt,
                next.data() + r * reference.nq);
        }
        expect_integrate_result(next, reference, "scalar integrate()");
    }

    template <class T> void test_se3_log_right_jacobian()
    {
        const T pi = articulus::math::constants<T>::pi;
        const T tol = std::is_same_v<T, float> ? T(5e-5) : T(1e-12);
        const std::array<T, 7> angles { T(0), T(1e-12), T(1e-7), T(1e-4), T(0.8), T(-2.3),
            pi - T(1e-3) };
        Random random(0x51a7c321ULL);
        for (const T angle : angles) {
            const auto axis = random.axis();
            const articulus::Vec3<T> w { static_cast<T>(axis.x) * angle,
                static_cast<T>(axis.y) * angle, static_cast<T>(axis.z) * angle };
            const auto p_d = random.vector(-2.0, 2.0);
            const articulus::Vec3<T> p { static_cast<T>(p_d.x), static_cast<T>(p_d.y),
                static_cast<T>(p_d.z) };
            const articulus::SE3<T> pose { articulus::SO3<T>::exp(w), p };

            T dense[36] { };
            pose.log_right_jacobian(dense);
            articulus::Mat3<T> diag, coupling;
            pose.log_right_jacobian(diag, coupling);

            // Check block structure and agreement with the two-block overload.
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    expect_near(dense[r * 6 + c], diag(r, c), tol, "Jlog6 top-left block");
                    expect_near(dense[r * 6 + (c + 3)], T(0), tol, "Jlog6 top-right block zero");
                    expect_near(
                        dense[(r + 3) * 6 + c], coupling(r, c), tol, "Jlog6 bottom-left block");
                    expect_near(
                        dense[(r + 3) * 6 + (c + 3)], diag(r, c), tol, "Jlog6 bottom-right block");
                }
            }
            // Check every column against matrix-free log_right_jacobian_action.
            for (int col = 0; col < 6; ++col) {
                T u[6] { };
                u[col] = T(1);
                const articulus::Twist6<T> dir { { u[0], u[1], u[2] }, { u[3], u[4], u[5] } };
                const articulus::Twist6<T> action = pose.log_right_jacobian_action(dir);
                const T expected[6] { action.angular.x, action.angular.y, action.angular.z,
                    action.linear.x, action.linear.y, action.linear.z };
                for (int row = 0; row < 6; ++row) {
                    expect_near(dense[row * 6 + col], expected[row], tol,
                        "dense Jlog6 column vs matrix-free action");
                }
            }
        }
    }

    TestCases cases()
    {
        return {
            { "so2_so3_and_quaternion_edges", [] { test_so2_so3_and_quaternion_edges(); } },
            { "se2_and_se3_manifolds", [] { test_se2_and_se3_manifolds(); } },
            { "se3_float_log_edges", [] { test_se3_float_log_edges(); } },
            { "se3_log_right_jacobian<float>", [] { test_se3_log_right_jacobian<float>(); } },
            { "se3_log_right_jacobian<double>", [] { test_se3_log_right_jacobian<double>(); } },
            { "small_angle_accuracy<float>", [] { test_small_angle_accuracy<float>(); } },
            { "small_angle_accuracy<double>", [] { test_small_angle_accuracy<double>(); } },
            { "small_rotation_difference_accuracy<float>",
                [] { test_small_rotation_difference_accuracy<float>(); } },
            { "small_rotation_difference_accuracy<double>",
                [] { test_small_rotation_difference_accuracy<double>(); } },
            { "gram_schmidt_degenerate_inputs<float>",
                [] { test_gram_schmidt_degenerate_inputs<float>(); } },
            { "gram_schmidt_degenerate_inputs<double>",
                [] { test_gram_schmidt_degenerate_inputs<double>(); } },
            { "exp_right_jacobian_at_full_turns<float>",
                [] { test_exp_right_jacobian_at_full_turns<float>(); } },
            { "exp_right_jacobian_at_full_turns<double>",
                [] { test_exp_right_jacobian_at_full_turns<double>(); } },
            { "exp_right_jacobian_accuracy<float>",
                [] { test_exp_right_jacobian_accuracy<float>(); } },
            { "exp_right_jacobian_accuracy<double>",
                [] { test_exp_right_jacobian_accuracy<double>(); } },
            { "quaternion_exp_accuracy<float>", [] { test_quaternion_exp_accuracy<float>(); } },
            { "quaternion_exp_accuracy<double>", [] { test_quaternion_exp_accuracy<double>(); } },
            { "se3_integrate_convention<float>", [] { test_se3_integrate_convention<float>(); } },
            { "se3_integrate_convention<double>", [] { test_se3_integrate_convention<double>(); } },
            { "integrate_matches_long_double<float>",
                [] { test_integrate_matches_long_double<float>(); } },
            { "integrate_matches_long_double<double>",
                [] { test_integrate_matches_long_double<double>(); } },
        };
    }

} // namespace articulus_test::scalar_lie
