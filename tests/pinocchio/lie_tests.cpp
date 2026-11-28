#include "../support/go2_fixture.hpp"
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_lie
{
    Eigen::Matrix3d to_eigen(const articulus::Mat3<double>& matrix)
    {
        Eigen::Matrix3d result;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                result(row, column) = matrix(row, column);
            }
        }
        return result;
    }

    Eigen::Vector3d to_eigen(const articulus::Vec3<double>& vector)
    {
        return { vector.x, vector.y, vector.z };
    }

    void test_se3_log_against_pinocchio()
    {
        using T = double;
        const std::array<articulus::Vec3<T>, 3> axes = {
            articulus::Vec3<T> { 1.0, 2.0, -3.0 }.normalized(),
            articulus::Vec3<T> { -4.0, 1.0, 2.0 }.normalized(),
            articulus::Vec3<T> { 0.2, -0.9, 0.4 }.normalized(),
        };
        const std::array<T, 6> angles { 0.0, 1e-7, 1e-4, 0.8, -2.4,
            articulus::math::constants<T>::pi - 1e-2 };

        for (std::size_t i = 0; i < axes.size(); ++i) {
            for (const T angle : angles) {
                const articulus::SE3<T> pose {
                    articulus::SO3<T>::exp(axes[i] * angle),
                    { 0.35 + 0.2 * i, -1.1 + 0.15 * angle, 2.0 - 0.1 * i },
                };
                const pinocchio::SE3 pin_pose(
                    to_eigen(pose.rotation.matrix()), to_eigen(pose.translation));
                const articulus::Twist6<T> actual = pose.log();
                const pinocchio::Motion expected = pinocchio::log6(pin_pose);

                expect_near(actual.angular.x, expected.angular()[0], 2e-9,
                    "SE(3) angular logarithm differs from Pinocchio");
                expect_near(actual.angular.y, expected.angular()[1], 2e-9,
                    "SE(3) angular logarithm differs from Pinocchio");
                expect_near(actual.angular.z, expected.angular()[2], 2e-9,
                    "SE(3) angular logarithm differs from Pinocchio");
                expect_near(actual.linear.x, expected.linear()[0], 2e-9,
                    "SE(3) linear logarithm differs from Pinocchio");
                expect_near(actual.linear.y, expected.linear()[1], 2e-9,
                    "SE(3) linear logarithm differs from Pinocchio");
                expect_near(actual.linear.z, expected.linear()[2], 2e-9,
                    "SE(3) linear logarithm differs from Pinocchio");
            }
        }
    }

    void test_se3_exp_jacobian_against_pinocchio()
    {
        using T = double;
        std::mt19937 rng(7);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec3
            = [&]() { return articulus::Vec3<T> { uniform(rng), uniform(rng), uniform(rng) }; };

        // A few fixed angles (including near-zero and near-pi) plus random ones, each with a
        // random translation part and a random perturbation direction.
        std::vector<T> angles { 0.0, 1e-7, 1e-4, 0.8, -2.4,
            articulus::math::constants<T>::pi - 1e-2 };
        for (int i = 0; i < 20; ++i) {
            angles.push_back(uniform(rng) * articulus::math::constants<T>::pi);
        }

        for (const T angle : angles) {
            const articulus::Vec3<T> axis = random_vec3().normalized();
            const articulus::Twist6<T> tangent { axis * angle, random_vec3() };
            const articulus::Twist6<T> direction { random_vec3(), random_vec3() };

            // Against Pinocchio's Jexp6 (right Jacobian of exp6, (linear, angular) tangent order).
            const pinocchio::Motion nu(to_eigen(tangent.linear), to_eigen(tangent.angular));
            const Eigen::Matrix<T, 6, 6> jacobian = pinocchio::Jexp6(nu);
            Eigen::Matrix<T, 6, 1> direction_pin;
            direction_pin << to_eigen(direction.linear), to_eigen(direction.angular);
            const Eigen::Matrix<T, 6, 1> expected_pin = jacobian * direction_pin;

            const articulus::Twist6<T> actual
                = articulus::SE3<T>::exp_right_jacobian_action(tangent, direction);

            expect_near(actual.linear.x, expected_pin[0], 1e-9,
                "SE(3) exp right-Jacobian linear part differs from Pinocchio");
            expect_near(actual.linear.y, expected_pin[1], 1e-9,
                "SE(3) exp right-Jacobian linear part differs from Pinocchio");
            expect_near(actual.linear.z, expected_pin[2], 1e-9,
                "SE(3) exp right-Jacobian linear part differs from Pinocchio");
            expect_near(actual.angular.x, expected_pin[3], 1e-9,
                "SE(3) exp right-Jacobian angular part differs from Pinocchio");
            expect_near(actual.angular.y, expected_pin[4], 1e-9,
                "SE(3) exp right-Jacobian angular part differs from Pinocchio");
            expect_near(actual.angular.z, expected_pin[5], 1e-9,
                "SE(3) exp right-Jacobian angular part differs from Pinocchio");

            // Against a finite difference of exp itself (independent of Pinocchio's convention).
            constexpr T eps = 1e-6;
            const articulus::SE3<T> base = articulus::SE3<T>::exp(tangent);
            const articulus::Twist6<T> perturbed_tangent {
                tangent.angular + direction.angular * eps,
                tangent.linear + direction.linear * eps,
            };
            const articulus::SE3<T> perturbed = articulus::SE3<T>::exp(perturbed_tangent);
            const articulus::Twist6<T> finite_difference = (base.inverse() * perturbed).log();
            expect_near(actual.angular.x, finite_difference.angular.x / eps, 2e-4,
                "SE(3) exp right-Jacobian angular part differs from finite difference");
            expect_near(actual.angular.y, finite_difference.angular.y / eps, 2e-4,
                "SE(3) exp right-Jacobian angular part differs from finite difference");
            expect_near(actual.angular.z, finite_difference.angular.z / eps, 2e-4,
                "SE(3) exp right-Jacobian angular part differs from finite difference");
            expect_near(actual.linear.x, finite_difference.linear.x / eps, 2e-4,
                "SE(3) exp right-Jacobian linear part differs from finite difference");
            expect_near(actual.linear.y, finite_difference.linear.y / eps, 2e-4,
                "SE(3) exp right-Jacobian linear part differs from finite difference");
            expect_near(actual.linear.z, finite_difference.linear.z / eps, 2e-4,
                "SE(3) exp right-Jacobian linear part differs from finite difference");

            // Adjoint consistency: <ybar, J v> == <J^T ybar, v>, independent of both references.
            const articulus::Twist6<T> cotangent { random_vec3(), random_vec3() };
            const T lhs
                = cotangent.angular.dot(actual.angular) + cotangent.linear.dot(actual.linear);
            const articulus::Twist6<T> transposed
                = articulus::SE3<T>::exp_right_jacobian_transpose_action(tangent, cotangent);
            const T rhs = transposed.angular.dot(direction.angular)
                + transposed.linear.dot(direction.linear);
            expect_near(lhs, rhs, 1e-9, "SE(3) exp right-Jacobian transpose is not the adjoint");
        }
    }

    void test_se3_adjoint_against_pinocchio()
    {
        using T = double;
        std::mt19937 rng(11);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec3
            = [&]() { return articulus::Vec3<T> { uniform(rng), uniform(rng), uniform(rng) }; };

        for (int i = 0; i < 20; ++i) {
            const articulus::SE3<T> pose {
                articulus::SO3<T>::exp(
                    random_vec3() * (uniform(rng) * articulus::math::constants<T>::pi)),
                random_vec3(),
            };
            const pinocchio::SE3 pin_pose(
                to_eigen(pose.rotation.matrix()), to_eigen(pose.translation));
            const articulus::Twist6<T> twist { random_vec3(), random_vec3() };
            const pinocchio::Motion pin_twist(to_eigen(twist.linear), to_eigen(twist.angular));

            const articulus::Twist6<T> actual = pose.adjoint(twist);
            const pinocchio::Motion expected = pin_pose.act(pin_twist);
            expect_near(actual.angular.x, expected.angular()[0], 1e-11,
                "SE(3) adjoint angular part differs from Pinocchio");
            expect_near(actual.angular.y, expected.angular()[1], 1e-11,
                "SE(3) adjoint angular part differs from Pinocchio");
            expect_near(actual.angular.z, expected.angular()[2], 1e-11,
                "SE(3) adjoint angular part differs from Pinocchio");
            expect_near(actual.linear.x, expected.linear()[0], 1e-11,
                "SE(3) adjoint linear part differs from Pinocchio");
            expect_near(actual.linear.y, expected.linear()[1], 1e-11,
                "SE(3) adjoint linear part differs from Pinocchio");
            expect_near(actual.linear.z, expected.linear()[2], 1e-11,
                "SE(3) adjoint linear part differs from Pinocchio");

            // Adjoint-transpose consistency: <ybar, Ad v> == <Ad^T ybar, v>.
            const articulus::Twist6<T> cotangent { random_vec3(), random_vec3() };
            const T lhs
                = cotangent.angular.dot(actual.angular) + cotangent.linear.dot(actual.linear);
            const articulus::Twist6<T> transposed = pose.adjoint_transpose(cotangent);
            const T rhs
                = transposed.angular.dot(twist.angular) + transposed.linear.dot(twist.linear);
            expect_near(lhs, rhs, 1e-9, "SE(3) adjoint transpose is not the adjoint's adjoint");
        }
    }

    void test_se3_log_jacobian_against_pinocchio()
    {
        using T = double;
        std::mt19937 rng(13);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec3
            = [&]() { return articulus::Vec3<T> { uniform(rng), uniform(rng), uniform(rng) }; };

        std::vector<T> angles { 1e-7, 1e-4, 0.8, -2.4, articulus::math::constants<T>::pi - 1e-2 };
        for (int i = 0; i < 20; ++i) {
            angles.push_back(uniform(rng) * articulus::math::constants<T>::pi);
        }

        for (const T angle : angles) {
            const articulus::SE3<T> pose {
                articulus::SO3<T>::exp(random_vec3().normalized() * angle),
                random_vec3(),
            };
            const articulus::Twist6<T> direction { random_vec3(), random_vec3() };

            const pinocchio::SE3 pin_pose(
                to_eigen(pose.rotation.matrix()), to_eigen(pose.translation));
            const Eigen::Matrix<T, 6, 6> jacobian = pinocchio::Jlog6(pin_pose);
            Eigen::Matrix<T, 6, 1> direction_pin;
            direction_pin << to_eigen(direction.linear), to_eigen(direction.angular);
            const Eigen::Matrix<T, 6, 1> expected_pin = jacobian * direction_pin;

            const articulus::Twist6<T> actual = pose.log_right_jacobian_action(direction);

            // Dense 6x6 log right Jacobian matches Pinocchio's Jlog6 (permuted angular/linear).
            T dense[36] { };
            pose.log_right_jacobian(dense);
            for (int r = 0; r < 6; ++r) {
                const int pin_r = r < 3 ? r + 3 : r - 3;
                for (int c = 0; c < 6; ++c) {
                    const int pin_c = c < 3 ? c + 3 : c - 3;
                    expect_near(dense[r * 6 + c], jacobian(pin_r, pin_c), 1e-8,
                        "dense SE(3) log right-Jacobian differs from Pinocchio");
                }
            }

            expect_near(actual.linear.x, expected_pin[0], 1e-8,
                "SE(3) log right-Jacobian linear part differs from Pinocchio");
            expect_near(actual.linear.y, expected_pin[1], 1e-8,
                "SE(3) log right-Jacobian linear part differs from Pinocchio");
            expect_near(actual.linear.z, expected_pin[2], 1e-8,
                "SE(3) log right-Jacobian linear part differs from Pinocchio");
            expect_near(actual.angular.x, expected_pin[3], 1e-8,
                "SE(3) log right-Jacobian angular part differs from Pinocchio");
            expect_near(actual.angular.y, expected_pin[4], 1e-8,
                "SE(3) log right-Jacobian angular part differs from Pinocchio");
            expect_near(actual.angular.z, expected_pin[5], 1e-8,
                "SE(3) log right-Jacobian angular part differs from Pinocchio");

            // Against a finite difference of log itself.
            constexpr T eps = 1e-6;
            const articulus::Twist6<T> base = pose.log();
            const articulus::SE3<T> perturbed = pose
                * articulus::SE3<T>::exp({ direction.angular * eps, direction.linear * eps });
            const articulus::Twist6<T> perturbed_log = perturbed.log();
            expect_near(actual.angular.x, (perturbed_log.angular.x - base.angular.x) / eps, 2e-4,
                "SE(3) log right-Jacobian angular part differs from finite difference");
            expect_near(actual.angular.y, (perturbed_log.angular.y - base.angular.y) / eps, 2e-4,
                "SE(3) log right-Jacobian angular part differs from finite difference");
            expect_near(actual.angular.z, (perturbed_log.angular.z - base.angular.z) / eps, 2e-4,
                "SE(3) log right-Jacobian angular part differs from finite difference");
            expect_near(actual.linear.x, (perturbed_log.linear.x - base.linear.x) / eps, 2e-4,
                "SE(3) log right-Jacobian linear part differs from finite difference");
            expect_near(actual.linear.y, (perturbed_log.linear.y - base.linear.y) / eps, 2e-4,
                "SE(3) log right-Jacobian linear part differs from finite difference");
            expect_near(actual.linear.z, (perturbed_log.linear.z - base.linear.z) / eps, 2e-4,
                "SE(3) log right-Jacobian linear part differs from finite difference");

            // Adjoint consistency: <ybar, J v> == <J^T ybar, v>.
            const articulus::Twist6<T> cotangent { random_vec3(), random_vec3() };
            const T lhs
                = cotangent.angular.dot(actual.angular) + cotangent.linear.dot(actual.linear);
            const articulus::Twist6<T> transposed
                = pose.log_right_jacobian_transpose_action(cotangent);
            const T rhs = transposed.angular.dot(direction.angular)
                + transposed.linear.dot(direction.linear);
            expect_near(lhs, rhs, 1e-8, "SE(3) log right-Jacobian transpose is not the adjoint");
        }
    }

    // compose/inverse/act/log's two-pose overload's JVPs and VJPs are thin combinations of
    // exp_right_jacobian, log_right_jacobian, adjoint and adjoint_transpose -- each already
    // checked directly against Pinocchio above. This checks the combinations themselves, against
    // finite differences of the primal operations and against JVP/VJP adjoint consistency,
    // independent of Pinocchio.
    void test_se3_compose_inverse_act_log_derivatives()
    {
        using T = double;
        std::mt19937 rng(17);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec3
            = [&]() { return articulus::Vec3<T> { uniform(rng), uniform(rng), uniform(rng) }; };
        const auto random_twist
            = [&]() { return articulus::Twist6<T> { random_vec3(), random_vec3() }; };
        const auto random_pose = [&]() {
            return articulus::SE3<T> {
                articulus::SO3<T>::exp(random_vec3() * (uniform(rng) * 3.0)),
                random_vec3(),
            };
        };
        constexpr T eps = 1e-6;

        for (int i = 0; i < 30; ++i) {
            const articulus::SE3<T> a = random_pose();
            const articulus::SE3<T> b = random_pose();
            const articulus::Twist6<T> delta_a = random_twist();
            const articulus::Twist6<T> delta_b = random_twist();

            // compose
            {
                const articulus::SE3<T> c = a * b;
                const articulus::SE3<T> a2
                    = a * articulus::SE3<T>::exp({ delta_a.angular * eps, delta_a.linear * eps });
                const articulus::SE3<T> b2
                    = b * articulus::SE3<T>::exp({ delta_b.angular * eps, delta_b.linear * eps });
                const articulus::Twist6<T> finite_difference = (c.inverse() * (a2 * b2)).log();
                const articulus::Twist6<T> actual
                    = articulus::SE3<T>::compose_jvp(b, delta_a, delta_b);
                expect_near(actual.angular.x, finite_difference.angular.x / eps, 2e-4,
                    "compose JVP differs from finite difference");
                expect_near(actual.linear.x, finite_difference.linear.x / eps, 2e-4,
                    "compose JVP differs from finite difference");

                const articulus::Twist6<T> cotangent = random_twist();
                const T lhs
                    = cotangent.angular.dot(actual.angular) + cotangent.linear.dot(actual.linear);
                const auto [a_bar, b_bar] = articulus::SE3<T>::compose_vjp(b, cotangent);
                const T rhs = a_bar.angular.dot(delta_a.angular) + a_bar.linear.dot(delta_a.linear)
                    + b_bar.angular.dot(delta_b.angular) + b_bar.linear.dot(delta_b.linear);
                expect_near(lhs, rhs, 1e-8, "compose VJP is not the adjoint of compose JVP");
            }

            // inverse
            {
                const articulus::SE3<T> y = a.inverse();
                const articulus::SE3<T> a2
                    = a * articulus::SE3<T>::exp({ delta_a.angular * eps, delta_a.linear * eps });
                const articulus::Twist6<T> finite_difference = (y.inverse() * a2.inverse()).log();
                const articulus::Twist6<T> actual = a.inverse_jvp(delta_a);
                expect_near(actual.angular.x, finite_difference.angular.x / eps, 2e-4,
                    "inverse JVP differs from finite difference");
                expect_near(actual.linear.x, finite_difference.linear.x / eps, 2e-4,
                    "inverse JVP differs from finite difference");

                const articulus::Twist6<T> cotangent = random_twist();
                const T lhs
                    = cotangent.angular.dot(actual.angular) + cotangent.linear.dot(actual.linear);
                const articulus::Twist6<T> transposed = a.inverse_vjp(cotangent);
                const T rhs = transposed.angular.dot(delta_a.angular)
                    + transposed.linear.dot(delta_a.linear);
                expect_near(lhs, rhs, 1e-8, "inverse VJP is not the adjoint of inverse JVP");
            }

            // point action
            {
                const articulus::Vec3<T> point = random_vec3();
                const articulus::Vec3<T> delta_point = random_vec3();
                const articulus::Vec3<T> y = a.act(point);
                const articulus::SE3<T> a2
                    = a * articulus::SE3<T>::exp({ delta_a.angular * eps, delta_a.linear * eps });
                const articulus::Vec3<T> y2 = a2.act(point + delta_point * eps);
                const articulus::Vec3<T> finite_difference = (y2 - y) / eps;
                const articulus::Vec3<T> actual = a.act_jvp(point, delta_a, delta_point);
                expect_near(
                    actual.x, finite_difference.x, 2e-4, "act JVP differs from finite difference");
                expect_near(
                    actual.y, finite_difference.y, 2e-4, "act JVP differs from finite difference");
                expect_near(
                    actual.z, finite_difference.z, 2e-4, "act JVP differs from finite difference");

                const articulus::Vec3<T> y_bar = random_vec3();
                const T lhs = y_bar.dot(actual);
                const auto [tau_bar, point_bar] = a.act_vjp(point, y_bar);
                const T rhs = tau_bar.angular.dot(delta_a.angular)
                    + tau_bar.linear.dot(delta_a.linear) + point_bar.dot(delta_point);
                expect_near(lhs, rhs, 1e-9, "act VJP is not the adjoint of act JVP");
            }

            // log (two-pose overload)
            {
                const articulus::Twist6<T> r = articulus::SE3<T>::log(a, b);
                const articulus::SE3<T> a2
                    = a * articulus::SE3<T>::exp({ delta_a.angular * eps, delta_a.linear * eps });
                const articulus::SE3<T> b2
                    = b * articulus::SE3<T>::exp({ delta_b.angular * eps, delta_b.linear * eps });
                const articulus::Twist6<T> r2 = articulus::SE3<T>::log(a2, b2);
                const articulus::Twist6<T> actual
                    = articulus::SE3<T>::log_jvp(a, b, delta_a, delta_b);
                expect_near(actual.angular.x, (r2.angular.x - r.angular.x) / eps, 2e-4,
                    "log JVP differs from finite difference");
                expect_near(actual.linear.x, (r2.linear.x - r.linear.x) / eps, 2e-4,
                    "log JVP differs from finite difference");

                const articulus::Twist6<T> cotangent = random_twist();
                const T lhs
                    = cotangent.angular.dot(actual.angular) + cotangent.linear.dot(actual.linear);
                const auto [a_bar, b_bar] = articulus::SE3<T>::log_vjp(a, b, cotangent);
                const T rhs = a_bar.angular.dot(delta_a.angular) + a_bar.linear.dot(delta_a.linear)
                    + b_bar.angular.dot(delta_b.angular) + b_bar.linear.dot(delta_b.linear);
                expect_near(lhs, rhs, 1e-7, "log VJP is not the adjoint of log JVP");
            }
        }
    }

    // from_gram_schmidt's JVP/VJP are new closed-form math (not combinations of the above), so
    // they get the same three-way check: finite difference of the primal, JVP/VJP adjoint
    // consistency, and a direct orthonormality check on the decoded rotation.
    void test_se3_gram_schmidt_derivatives()
    {
        using T = double;
        std::mt19937 rng(23);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec3
            = [&]() { return articulus::Vec3<T> { uniform(rng), uniform(rng), uniform(rng) }; };
        constexpr T eps = 1e-6;

        for (int i = 0; i < 30; ++i) {
            // a, b kept away from the collinear degeneracy documented on from_gram_schmidt.
            const articulus::Vec3<T> a = random_vec3() + articulus::Vec3<T> { 2.0, 0.0, 0.0 };
            const articulus::Vec3<T> b = random_vec3() + articulus::Vec3<T> { 0.0, 2.0, 0.0 };
            const articulus::GramSchmidtTangent<T> z { a, b, random_vec3() };

            const articulus::SE3<T> pose = articulus::SE3<T>::from_gram_schmidt(z);
            const articulus::Mat3<T>& R = pose.rotation.matrix();
            const articulus::Mat3<T> RtR = R.transpose() * R;
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    expect_near(RtR(row, col), row == col ? T(1) : T(0), 1e-12,
                        "from_gram_schmidt's rotation is not orthonormal");
                }
            }
            expect_near(R.determinant(), 1.0, 1e-12, "from_gram_schmidt's rotation is not proper");
            expect_near(
                pose.translation.x, z.t.x, 1e-15, "from_gram_schmidt's translation differs from t");

            const articulus::GramSchmidtTangent<T> dz { random_vec3(), random_vec3(),
                random_vec3() };
            const articulus::Twist6<T> actual = articulus::SE3<T>::from_gram_schmidt_jvp(z, dz);

            const articulus::GramSchmidtTangent<T> z2 {
                z.a + dz.a * eps,
                z.b + dz.b * eps,
                z.t + dz.t * eps,
            };
            const articulus::Twist6<T> finite_difference
                = (pose.inverse() * articulus::SE3<T>::from_gram_schmidt(z2)).log();
            expect_near(actual.angular.x, finite_difference.angular.x / eps, 2e-4,
                "from_gram_schmidt_jvp's angular part differs from finite difference");
            expect_near(actual.angular.y, finite_difference.angular.y / eps, 2e-4,
                "from_gram_schmidt_jvp's angular part differs from finite difference");
            expect_near(actual.angular.z, finite_difference.angular.z / eps, 2e-4,
                "from_gram_schmidt_jvp's angular part differs from finite difference");
            expect_near(actual.linear.x, finite_difference.linear.x / eps, 2e-4,
                "from_gram_schmidt_jvp's linear part differs from finite difference");
            expect_near(actual.linear.y, finite_difference.linear.y / eps, 2e-4,
                "from_gram_schmidt_jvp's linear part differs from finite difference");
            expect_near(actual.linear.z, finite_difference.linear.z / eps, 2e-4,
                "from_gram_schmidt_jvp's linear part differs from finite difference");

            const articulus::Twist6<T> cotangent { random_vec3(), random_vec3() };
            const T lhs
                = cotangent.angular.dot(actual.angular) + cotangent.linear.dot(actual.linear);
            const articulus::GramSchmidtTangent<T> z_bar
                = articulus::SE3<T>::from_gram_schmidt_vjp(z, cotangent);
            const T rhs = z_bar.a.dot(dz.a) + z_bar.b.dot(dz.b) + z_bar.t.dot(dz.t);
            expect_near(lhs, rhs, 1e-8,
                "from_gram_schmidt_vjp is not the adjoint of from_gram_schmidt_jvp");
        }
    }

    // SO(3)'s exp/log right-Jacobian actions, checked against Pinocchio's Jexp3/Jlog3 directly,
    // against finite differences of exp/log, and against JVP/VJP adjoint consistency; then
    // adjoint/compose/inverse/act/log(two-rotation), checked against finite differences and
    // adjoint consistency (the same combinations as SE(3)'s, so no new closed-form math beyond
    // the two right-Jacobian functions).
    void test_so3_derivatives()
    {
        using T = double;
        std::mt19937 rng(29);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec3
            = [&]() { return articulus::Vec3<T> { uniform(rng), uniform(rng), uniform(rng) }; };
        constexpr T eps = 1e-6;

        std::vector<T> angles { 1e-7, 1e-4, 0.8, -2.4, articulus::math::constants<T>::pi - 1e-2 };
        for (int i = 0; i < 20; ++i) {
            angles.push_back(uniform(rng) * articulus::math::constants<T>::pi);
        }

        for (const T angle : angles) {
            const articulus::Vec3<T> phi = random_vec3().normalized() * angle;
            const articulus::Vec3<T> direction = random_vec3();
            const articulus::SO3<T> rotation = articulus::SO3<T>::exp(phi);

            // exp's right Jacobian vs Pinocchio's Jexp3, and vs a finite difference of exp.
            Eigen::Matrix<T, 3, 3> jacobian;
            pinocchio::Jexp3(to_eigen(phi), jacobian);
            const Eigen::Matrix<T, 3, 1> expected = jacobian * to_eigen(direction);
            const articulus::Vec3<T> actual
                = articulus::SO3<T>::exp_right_jacobian_action(phi, direction);
            expect_near(
                actual.x, expected[0], 1e-9, "SO(3) exp right-Jacobian differs from Pinocchio");
            expect_near(
                actual.y, expected[1], 1e-9, "SO(3) exp right-Jacobian differs from Pinocchio");
            expect_near(
                actual.z, expected[2], 1e-9, "SO(3) exp right-Jacobian differs from Pinocchio");

            const articulus::SO3<T> perturbed = articulus::SO3<T>::exp(phi + direction * eps);
            const articulus::Vec3<T> finite_difference = (rotation.inverse() * perturbed).log();
            expect_near(actual.x, finite_difference.x / eps, 2e-4,
                "SO(3) exp right-Jacobian differs from finite difference");
            expect_near(actual.y, finite_difference.y / eps, 2e-4,
                "SO(3) exp right-Jacobian differs from finite difference");
            expect_near(actual.z, finite_difference.z / eps, 2e-4,
                "SO(3) exp right-Jacobian differs from finite difference");

            const articulus::Vec3<T> cotangent = random_vec3();
            const articulus::Vec3<T> transposed
                = articulus::SO3<T>::exp_right_jacobian_transpose_action(phi, cotangent);
            expect_near(cotangent.dot(actual), transposed.dot(direction), 1e-9,
                "SO(3) exp right-Jacobian transpose is not the adjoint");

            // log's own right Jacobian vs Pinocchio's Jlog3, and vs a finite difference of log.
            Eigen::Matrix<T, 3, 3> log_jacobian;
            pinocchio::Jlog3(to_eigen(rotation.matrix()), log_jacobian);
            const Eigen::Matrix<T, 3, 1> expected_log = log_jacobian * to_eigen(direction);
            const articulus::Vec3<T> actual_log = rotation.log_right_jacobian_action(direction);
            expect_near(actual_log.x, expected_log[0], 1e-8,
                "SO(3) log right-Jacobian differs from Pinocchio");
            expect_near(actual_log.y, expected_log[1], 1e-8,
                "SO(3) log right-Jacobian differs from Pinocchio");
            expect_near(actual_log.z, expected_log[2], 1e-8,
                "SO(3) log right-Jacobian differs from Pinocchio");

            const articulus::Vec3<T> base_log = rotation.log();
            const articulus::SO3<T> perturbed_rotation
                = rotation * articulus::SO3<T>::exp(direction * eps);
            const articulus::Vec3<T> perturbed_log = perturbed_rotation.log();
            expect_near(actual_log.x, (perturbed_log.x - base_log.x) / eps, 2e-4,
                "SO(3) log right-Jacobian differs from finite difference");
            expect_near(actual_log.y, (perturbed_log.y - base_log.y) / eps, 2e-4,
                "SO(3) log right-Jacobian differs from finite difference");
            expect_near(actual_log.z, (perturbed_log.z - base_log.z) / eps, 2e-4,
                "SO(3) log right-Jacobian differs from finite difference");

            const articulus::Vec3<T> log_cotangent = random_vec3();
            const articulus::Vec3<T> log_transposed
                = rotation.log_right_jacobian_transpose_action(log_cotangent);
            expect_near(log_cotangent.dot(actual_log), log_transposed.dot(direction), 1e-8,
                "SO(3) log right-Jacobian transpose is not the adjoint");
        }

        for (int i = 0; i < 30; ++i) {
            const articulus::SO3<T> a
                = articulus::SO3<T>::exp(random_vec3() * (uniform(rng) * 3.0));
            const articulus::SO3<T> b
                = articulus::SO3<T>::exp(random_vec3() * (uniform(rng) * 3.0));
            const articulus::Vec3<T> delta_a = random_vec3();
            const articulus::Vec3<T> delta_b = random_vec3();

            // adjoint, against Pinocchio's rotation action (Ad_R(w) = Rw for SO(3)).
            {
                const articulus::Vec3<T> actual = a.adjoint(delta_a);
                expect_near(actual.x, a.act(delta_a).x, 1e-12, "SO(3) adjoint differs from R w");
                const articulus::Vec3<T> cotangent = random_vec3();
                const T lhs = cotangent.dot(actual);
                const articulus::Vec3<T> transposed = a.adjoint_transpose(cotangent);
                const T rhs = transposed.dot(delta_a);
                expect_near(lhs, rhs, 1e-9, "SO(3) adjoint transpose is not the adjoint's adjoint");
            }

            // compose
            {
                const articulus::SO3<T> c = a * b;
                const articulus::SO3<T> a2 = a * articulus::SO3<T>::exp(delta_a * eps);
                const articulus::SO3<T> b2 = b * articulus::SO3<T>::exp(delta_b * eps);
                const articulus::Vec3<T> finite_difference = (c.inverse() * (a2 * b2)).log();
                const articulus::Vec3<T> actual
                    = articulus::SO3<T>::compose_jvp(b, delta_a, delta_b);
                expect_near(actual.x, finite_difference.x / eps, 2e-4,
                    "SO(3) compose JVP differs from finite difference");

                const articulus::Vec3<T> cotangent = random_vec3();
                const T lhs = cotangent.dot(actual);
                const auto [a_bar, b_bar] = articulus::SO3<T>::compose_vjp(b, cotangent);
                const T rhs = a_bar.dot(delta_a) + b_bar.dot(delta_b);
                expect_near(lhs, rhs, 1e-8, "SO(3) compose VJP is not the adjoint of compose JVP");
            }

            // inverse
            {
                const articulus::SO3<T> y = a.inverse();
                const articulus::SO3<T> a2 = a * articulus::SO3<T>::exp(delta_a * eps);
                const articulus::Vec3<T> finite_difference = (y.inverse() * a2.inverse()).log();
                const articulus::Vec3<T> actual = a.inverse_jvp(delta_a);
                expect_near(actual.x, finite_difference.x / eps, 2e-4,
                    "SO(3) inverse JVP differs from finite difference");

                const articulus::Vec3<T> cotangent = random_vec3();
                const T lhs = cotangent.dot(actual);
                const articulus::Vec3<T> transposed = a.inverse_vjp(cotangent);
                const T rhs = transposed.dot(delta_a);
                expect_near(lhs, rhs, 1e-8, "SO(3) inverse VJP is not the adjoint of inverse JVP");
            }

            // point action
            {
                const articulus::Vec3<T> point = random_vec3();
                const articulus::Vec3<T> delta_point = random_vec3();
                const articulus::Vec3<T> y = a.act(point);
                const articulus::SO3<T> a2 = a * articulus::SO3<T>::exp(delta_a * eps);
                const articulus::Vec3<T> y2 = a2.act(point + delta_point * eps);
                const articulus::Vec3<T> finite_difference = (y2 - y) / eps;
                const articulus::Vec3<T> actual = a.act_jvp(point, delta_a, delta_point);
                expect_near(actual.x, finite_difference.x, 2e-4,
                    "SO(3) act JVP differs from finite difference");
                expect_near(actual.y, finite_difference.y, 2e-4,
                    "SO(3) act JVP differs from finite difference");
                expect_near(actual.z, finite_difference.z, 2e-4,
                    "SO(3) act JVP differs from finite difference");

                const articulus::Vec3<T> y_bar = random_vec3();
                const T lhs = y_bar.dot(actual);
                const auto [tau_bar, point_bar] = a.act_vjp(point, y_bar);
                const T rhs = tau_bar.dot(delta_a) + point_bar.dot(delta_point);
                expect_near(lhs, rhs, 1e-9, "SO(3) act VJP is not the adjoint of act JVP");
            }

            // log (two-rotation overload)
            {
                const articulus::Vec3<T> r = articulus::SO3<T>::log(a, b);
                const articulus::SO3<T> a2 = a * articulus::SO3<T>::exp(delta_a * eps);
                const articulus::SO3<T> b2 = b * articulus::SO3<T>::exp(delta_b * eps);
                const articulus::Vec3<T> r2 = articulus::SO3<T>::log(a2, b2);
                const articulus::Vec3<T> actual
                    = articulus::SO3<T>::log_jvp(a, b, delta_a, delta_b);
                expect_near(actual.x, (r2.x - r.x) / eps, 2e-4,
                    "SO(3) log JVP differs from finite difference");

                const articulus::Vec3<T> cotangent = random_vec3();
                const T lhs = cotangent.dot(actual);
                const auto [a_bar, b_bar] = articulus::SO3<T>::log_vjp(a, b, cotangent);
                const T rhs = a_bar.dot(delta_a) + b_bar.dot(delta_b);
                expect_near(lhs, rhs, 1e-7, "SO(3) log VJP is not the adjoint of log JVP");
            }
        }
    }

    // SE(2)'s new Jacobian/adjoint/compose/inverse/act/log derivatives are implemented by
    // embedding into SE(3) (see se2.hpp); this first checks that embedding is faithful for the
    // *primal* operations SE(2) already had (exp, log, compose, inverse, act, adjoint), then
    // checks the new derivatives against finite differences and adjoint consistency exactly like
    // SE(3)'s own tests.
    template <class T> T dot2(const articulus::Vec2<T>& a, const articulus::Vec2<T>& b)
    {
        return a.x * b.x + a.y * b.y;
    }

    void test_se2_derivatives()
    {
        using T = double;
        std::mt19937 rng(31);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec2
            = [&]() { return articulus::Vec2<T> { uniform(rng), uniform(rng) }; };
        const auto random_twist3
            = [&]() { return articulus::Twist3<T> { uniform(rng) * 3.0, random_vec2() }; };
        const auto random_pose = [&]() { return articulus::SE2<T>::exp(random_twist3()); };
        constexpr T eps = 1e-6;

        for (int i = 0; i < 30; ++i) {
            const articulus::SE2<T> a = random_pose();
            const articulus::SE2<T> b = random_pose();

            // The embedding is faithful for every primal operation SE(2) already had.
            {
                const articulus::Twist3<T> tangent = random_twist3();
                const articulus::SE2<T> exp_direct = articulus::SE2<T>::exp(tangent);
                const articulus::SE3<T> exp_embedded
                    = articulus::SE3<T>::exp(articulus::SE2<T>::to_twist6(tangent));
                const articulus::Vec3<T> embedded_rotation_log = exp_embedded.rotation.log();
                expect_near(exp_direct.rotation.angle, embedded_rotation_log.z, 1e-12,
                    "SE(2) exp differs from its SE(3) embedding");
                expect_near(embedded_rotation_log.x, 0.0, 1e-12,
                    "SE(2)-embedded SE(3) pose has nonzero x rotation");
                expect_near(embedded_rotation_log.y, 0.0, 1e-12,
                    "SE(2)-embedded SE(3) pose has nonzero y rotation");
                expect_near(exp_direct.translation.x, exp_embedded.translation.x, 1e-12,
                    "SE(2) exp differs from its SE(3) embedding");
                expect_near(exp_direct.translation.y, exp_embedded.translation.y, 1e-12,
                    "SE(2) exp differs from its SE(3) embedding");
                expect_near(exp_embedded.translation.z, 0.0, 1e-12,
                    "SE(2)-embedded SE(3) pose has nonzero z translation");

                const articulus::Twist3<T> log_direct = a.log();
                const articulus::Twist3<T> log_embedded
                    = articulus::SE2<T>::from_twist6(a.to_se3().log());
                expect_near(log_direct.angular, log_embedded.angular, 1e-11,
                    "SE(2) log differs from its SE(3) embedding");
                expect_near(log_direct.linear.x, log_embedded.linear.x, 1e-11,
                    "SE(2) log differs from its SE(3) embedding");
                expect_near(log_direct.linear.y, log_embedded.linear.y, 1e-11,
                    "SE(2) log differs from its SE(3) embedding");

                const articulus::SE2<T> composed_direct = a * b;
                const articulus::SE3<T> composed_embedded = a.to_se3() * b.to_se3();
                expect_near(composed_direct.translation.x, composed_embedded.translation.x, 1e-11,
                    "SE(2) compose differs from its SE(3) embedding");
                expect_near(composed_direct.translation.y, composed_embedded.translation.y, 1e-11,
                    "SE(2) compose differs from its SE(3) embedding");

                const articulus::Vec2<T> point = random_vec2();
                const articulus::Vec2<T> act_direct = a.act(point);
                const articulus::Vec3<T> act_embedded = a.to_se3().act({ point.x, point.y, T(0) });
                expect_near(act_direct.x, act_embedded.x, 1e-11,
                    "SE(2) act differs from its SE(3) embedding");
                expect_near(act_direct.y, act_embedded.y, 1e-11,
                    "SE(2) act differs from its SE(3) embedding");
                expect_near(
                    act_embedded.z, 0.0, 1e-11, "SE(2)-embedded point action has nonzero z");
            }

            const articulus::Twist3<T> delta_a = random_twist3();
            const articulus::Twist3<T> delta_b = random_twist3();

            // exp's right Jacobian vs a finite difference of exp.
            {
                const articulus::Twist3<T> direction = random_twist3();
                const articulus::Twist3<T> tangent = random_twist3();
                const articulus::Twist3<T> actual
                    = articulus::SE2<T>::exp_right_jacobian_action(tangent, direction);
                const articulus::SE2<T> base = articulus::SE2<T>::exp(tangent);
                const articulus::SE2<T> perturbed
                    = articulus::SE2<T>::exp({ tangent.angular + direction.angular * eps,
                        { tangent.linear.x + direction.linear.x * eps,
                            tangent.linear.y + direction.linear.y * eps } });
                const articulus::Twist3<T> finite_difference = (base.inverse() * perturbed).log();
                expect_near(actual.angular, finite_difference.angular / eps, 2e-4,
                    "SE(2) exp right-Jacobian differs from finite difference");
                expect_near(actual.linear.x, finite_difference.linear.x / eps, 2e-4,
                    "SE(2) exp right-Jacobian differs from finite difference");
                expect_near(actual.linear.y, finite_difference.linear.y / eps, 2e-4,
                    "SE(2) exp right-Jacobian differs from finite difference");

                const articulus::Twist3<T> cotangent = random_twist3();
                const articulus::Twist3<T> transposed
                    = articulus::SE2<T>::exp_right_jacobian_transpose_action(tangent, cotangent);
                const T lhs
                    = cotangent.angular * actual.angular + dot2(cotangent.linear, actual.linear);
                const T rhs = transposed.angular * direction.angular
                    + dot2(transposed.linear, direction.linear);
                expect_near(
                    lhs, rhs, 1e-8, "SE(2) exp right-Jacobian transpose is not the adjoint");
            }

            // compose
            {
                const articulus::SE2<T> c = a * b;
                const articulus::SE2<T> a2 = a
                    * articulus::SE2<T>::exp({ delta_a.angular * eps,
                        { delta_a.linear.x * eps, delta_a.linear.y * eps } });
                const articulus::SE2<T> b2 = b
                    * articulus::SE2<T>::exp({ delta_b.angular * eps,
                        { delta_b.linear.x * eps, delta_b.linear.y * eps } });
                const articulus::Twist3<T> finite_difference = (c.inverse() * (a2 * b2)).log();
                const articulus::Twist3<T> actual
                    = articulus::SE2<T>::compose_jvp(b, delta_a, delta_b);
                expect_near(actual.angular, finite_difference.angular / eps, 2e-4,
                    "SE(2) compose JVP differs from finite difference");

                const articulus::Twist3<T> cotangent = random_twist3();
                const T lhs
                    = cotangent.angular * actual.angular + dot2(cotangent.linear, actual.linear);
                const auto [a_bar, b_bar] = articulus::SE2<T>::compose_vjp(b, cotangent);
                const T rhs = a_bar.angular * delta_a.angular + dot2(a_bar.linear, delta_a.linear)
                    + b_bar.angular * delta_b.angular + dot2(b_bar.linear, delta_b.linear);
                expect_near(lhs, rhs, 1e-7, "SE(2) compose VJP is not the adjoint of compose JVP");
            }

            // log (two-pose overload)
            {
                const articulus::Twist3<T> r = articulus::SE2<T>::log(a, b);
                const articulus::SE2<T> a2 = a
                    * articulus::SE2<T>::exp({ delta_a.angular * eps,
                        { delta_a.linear.x * eps, delta_a.linear.y * eps } });
                const articulus::SE2<T> b2 = b
                    * articulus::SE2<T>::exp({ delta_b.angular * eps,
                        { delta_b.linear.x * eps, delta_b.linear.y * eps } });
                const articulus::Twist3<T> r2 = articulus::SE2<T>::log(a2, b2);
                const articulus::Twist3<T> actual
                    = articulus::SE2<T>::log_jvp(a, b, delta_a, delta_b);
                expect_near(actual.angular, (r2.angular - r.angular) / eps, 2e-4,
                    "SE(2) log JVP differs from finite difference");

                const articulus::Twist3<T> cotangent = random_twist3();
                const T lhs
                    = cotangent.angular * actual.angular + dot2(cotangent.linear, actual.linear);
                const auto [a_bar, b_bar] = articulus::SE2<T>::log_vjp(a, b, cotangent);
                const T rhs = a_bar.angular * delta_a.angular + dot2(a_bar.linear, delta_a.linear)
                    + b_bar.angular * delta_b.angular + dot2(b_bar.linear, delta_b.linear);
                expect_near(lhs, rhs, 1e-7, "SE(2) log VJP is not the adjoint of log JVP");
            }
        }
    }

    void test_so3_gram_schmidt_derivatives()
    {
        using T = double;
        std::mt19937 rng(37);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec3
            = [&]() { return articulus::Vec3<T> { uniform(rng), uniform(rng), uniform(rng) }; };
        constexpr T eps = 1e-6;

        for (int i = 0; i < 30; ++i) {
            const articulus::Vec3<T> a = random_vec3() + articulus::Vec3<T> { 2.0, 0.0, 0.0 };
            const articulus::Vec3<T> b = random_vec3() + articulus::Vec3<T> { 0.0, 2.0, 0.0 };
            const articulus::RotationGramSchmidtTangent<T> z { a, b };

            const articulus::SO3<T> rotation = articulus::SO3<T>::from_gram_schmidt(z);
            const articulus::Mat3<T>& R = rotation.matrix();
            const articulus::Mat3<T> RtR = R.transpose() * R;
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    expect_near(RtR(row, col), row == col ? T(1) : T(0), 1e-12,
                        "SO(3) from_gram_schmidt's rotation is not orthonormal");
                }
            }
            expect_near(
                R.determinant(), 1.0, 1e-12, "SO(3) from_gram_schmidt's rotation is not proper");

            const articulus::RotationGramSchmidtTangent<T> dz { random_vec3(), random_vec3() };
            const articulus::Vec3<T> actual = articulus::SO3<T>::from_gram_schmidt_jvp(z, dz);

            const articulus::RotationGramSchmidtTangent<T> z2 { z.a + dz.a * eps,
                z.b + dz.b * eps };
            const articulus::Vec3<T> finite_difference
                = (rotation.inverse() * articulus::SO3<T>::from_gram_schmidt(z2)).log();
            expect_near(actual.x, finite_difference.x / eps, 2e-4,
                "SO(3) from_gram_schmidt_jvp differs from finite difference");
            expect_near(actual.y, finite_difference.y / eps, 2e-4,
                "SO(3) from_gram_schmidt_jvp differs from finite difference");
            expect_near(actual.z, finite_difference.z / eps, 2e-4,
                "SO(3) from_gram_schmidt_jvp differs from finite difference");

            const articulus::Vec3<T> cotangent = random_vec3();
            const T lhs = cotangent.dot(actual);
            const articulus::RotationGramSchmidtTangent<T> z_bar
                = articulus::SO3<T>::from_gram_schmidt_vjp(z, cotangent);
            const T rhs = z_bar.a.dot(dz.a) + z_bar.b.dot(dz.b);
            expect_near(lhs, rhs, 1e-8,
                "SO(3) from_gram_schmidt_vjp is not the adjoint of from_gram_schmidt_jvp");
        }
    }

    void test_se2_gram_schmidt_derivatives()
    {
        using T = double;
        std::mt19937 rng(41);
        std::uniform_real_distribution<T> uniform(-1.0, 1.0);
        const auto random_vec2
            = [&]() { return articulus::Vec2<T> { uniform(rng), uniform(rng) }; };
        constexpr T eps = 1e-6;

        for (int i = 0; i < 30; ++i) {
            const articulus::Vec2<T> a = random_vec2() + articulus::Vec2<T> { 2.0, 0.0 };
            const articulus::Vec2<T> t = random_vec2();
            const articulus::PlanarGramSchmidtTangent<T> z { a, t };

            const articulus::SE2<T> pose = articulus::SE2<T>::from_gram_schmidt(z);
            expect_near(pose.translation.x, t.x, 1e-15,
                "SE(2) from_gram_schmidt's translation differs from t");
            expect_near(pose.translation.y, t.y, 1e-15,
                "SE(2) from_gram_schmidt's translation differs from t");

            const articulus::PlanarGramSchmidtTangent<T> dz { random_vec2(), random_vec2() };
            const articulus::Twist3<T> actual = articulus::SE2<T>::from_gram_schmidt_jvp(z, dz);

            const articulus::PlanarGramSchmidtTangent<T> z2 { a + dz.a * eps, t + dz.t * eps };
            const articulus::Twist3<T> finite_difference
                = (pose.inverse() * articulus::SE2<T>::from_gram_schmidt(z2)).log();
            expect_near(actual.angular, finite_difference.angular / eps, 2e-4,
                "SE(2) from_gram_schmidt_jvp differs from finite difference");
            expect_near(actual.linear.x, finite_difference.linear.x / eps, 2e-4,
                "SE(2) from_gram_schmidt_jvp differs from finite difference");
            expect_near(actual.linear.y, finite_difference.linear.y / eps, 2e-4,
                "SE(2) from_gram_schmidt_jvp differs from finite difference");

            const articulus::Twist3<T> cotangent { uniform(rng), random_vec2() };
            const T lhs
                = cotangent.angular * actual.angular + dot2(cotangent.linear, actual.linear);
            const articulus::PlanarGramSchmidtTangent<T> z_bar
                = articulus::SE2<T>::from_gram_schmidt_vjp(z, cotangent);
            const T rhs = dot2(z_bar.a, dz.a) + dot2(z_bar.t, dz.t);
            expect_near(lhs, rhs, 1e-7,
                "SE(2) from_gram_schmidt_vjp is not the adjoint of from_gram_schmidt_jvp");
        }
    }

    TestCases cases()
    {
        return {
            { "se3_log", [] { test_se3_log_against_pinocchio(); } },
            { "se3_exp_jacobian", [] { test_se3_exp_jacobian_against_pinocchio(); } },
            { "se3_adjoint", [] { test_se3_adjoint_against_pinocchio(); } },
            { "se3_log_jacobian", [] { test_se3_log_jacobian_against_pinocchio(); } },
            { "se3_compose_inverse_act_log_derivatives",
                [] { test_se3_compose_inverse_act_log_derivatives(); } },
            { "se3_gram_schmidt_derivatives", [] { test_se3_gram_schmidt_derivatives(); } },
            { "so3_derivatives", [] { test_so3_derivatives(); } },
            { "se2_derivatives", [] { test_se2_derivatives(); } },
            { "so3_gram_schmidt_derivatives", [] { test_so3_gram_schmidt_derivatives(); } },
            { "se2_gram_schmidt_derivatives", [] { test_se2_gram_schmidt_derivatives(); } },
        };
    }

} // namespace articulus_test::pinocchio_lie
