#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../support/assertions.hpp"
#include "../../support/small_rotation_case.hpp"

namespace articulus_test::property_manifold
{

    struct Random
    {
        explicit Random(std::uint64_t seed) : generator(seed) { }

        double uniform(double low, double high)
        {
            return std::uniform_real_distribution<double>(low, high)(generator);
        }

        articulus::Vec3<double> vector(double low, double high)
        {
            return { uniform(low, high), uniform(low, high), uniform(low, high) };
        }

        articulus::Vec2<double> vector2(double low, double high)
        {
            return { uniform(low, high), uniform(low, high) };
        }

        articulus::Vec3<double> axis()
        {
            articulus::Vec3<double> value;
            do {
                value = vector(-1.0, 1.0);
            } while (
                value.squared_norm() < articulus::math::constants<double>::small_angle_squared);
            return value.normalized();
        }

        articulus::SO3<double> rotation(
            double maximum_angle = articulus::math::constants<double>::pi
                - articulus::math::constants<double>::finite_difference_step)
        {
            return articulus::SO3<double>::exp(axis() * uniform(-maximum_angle, maximum_angle));
        }

        std::mt19937_64 generator;
    };

    template <class T>
    void check_joint_subspace(
        const articulus::JointModelView<T>& joint, const T* v, int nv, T tolerance)
    {
        articulus::SpatialMotion<T> accumulated;
        for (int column = 0; column < nv; ++column) {
            const articulus::SpatialMotion<T> subspace = joint.motion_subspace(column);
            accumulated += articulus::SpatialMotion<T> { subspace.angular * v[column],
                subspace.linear * v[column] };
        }
        expect_motion_near(accumulated, joint.motion(v), tolerance,
            "joint motion does not match its motion subspaces");

        std::array<T, 36> jacobian { };
        joint.jacobian(jacobian.data());
        for (int column = 0; column < nv; ++column) {
            const articulus::SpatialMotion<T> subspace = joint.motion_subspace(column);
            expect_near(jacobian[6 * column + 0], subspace.angular.x, tolerance,
                "joint Jacobian angular x");
            expect_near(jacobian[6 * column + 1], subspace.angular.y, tolerance,
                "joint Jacobian angular y");
            expect_near(jacobian[6 * column + 2], subspace.angular.z, tolerance,
                "joint Jacobian angular z");
            expect_near(
                jacobian[6 * column + 3], subspace.linear.x, tolerance, "joint Jacobian linear x");
            expect_near(
                jacobian[6 * column + 4], subspace.linear.y, tolerance, "joint Jacobian linear y");
            expect_near(
                jacobian[6 * column + 5], subspace.linear.z, tolerance, "joint Jacobian linear z");
        }
    }

    articulus::Model<double> make_scalar_chain()
    {
        using T = double;
        Random random(0x19e4c2a7ULL);
        articulus::Model<T> model;
        model.add_root("root");
        for (int i = 0; i < 7; ++i) {
            const articulus::Vec3<T> axis = random.axis();
            const articulus::SE3<T> placement { random.rotation(0.7), random.vector(-0.8, 0.8) };
            const articulus::Mat3<T> inertia_com { 1.0 + 0.1 * i, 0.02, 0.01, 0.02, 1.2 + 0.1 * i,
                0.03, 0.01, 0.03, 1.4 + 0.1 * i };
            const auto inertia = articulus::SpatialInertia<T>::from_com(
                0.8 + 0.2 * i, random.vector(-0.2, 0.2), inertia_com);
            const auto joint = i % 2 == 0 ? articulus::JointModel<T>::revolute(axis)
                                          : articulus::JointModel<T>::prismatic(axis);
            model.add_body("body" + std::to_string(i), i, joint, placement, inertia);
        }
        model.add_frame(
            "tip", 7, articulus::SE3<T> { random.rotation(0.4), random.vector(-0.3, 0.3) });
        model.add_frame(
            "root_sensor", 0, articulus::SE3<T> { random.rotation(0.4), random.vector(-0.3, 0.3) });
        return model;
    }

    double potential_energy(const articulus::Model<double>& model,
        articulus::Workspace<double>& workspace, const std::vector<double>& q)
    {
        articulus::forward_kinematics(model, workspace, q.data());
        double energy = 0.0;
        for (int body = 0; body < model.num_bodies(); ++body) {
            const auto& inertia = model.inertia()[body];
            energy -= inertia.mass * model.gravity().dot(workspace.pose[body].act(inertia.center));
        }
        return energy;
    }

    void test_vectors_and_matrices()
    {
        using T = double;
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
            std::vector<T> from(static_cast<std::size_t>(reference.nq));
            std::vector<T> to(static_cast<std::size_t>(reference.nq));
            std::vector<T> value(static_cast<std::size_t>(reference.nv));
            for (int c = 0; c < reference.nq; ++c) {
                from[static_cast<std::size_t>(c)]
                    = reference.q_from[static_cast<std::size_t>(c) * batch + robot];
                to[static_cast<std::size_t>(c)]
                    = reference.q_to[static_cast<std::size_t>(c) * batch + robot];
            }
            articulus::difference(model, from.data(), to.data(), value.data());
            for (int c = 0; c < reference.nv; ++c) {
                difference[static_cast<std::size_t>(c) * batch + robot]
                    = value[static_cast<std::size_t>(c)];
            }
        }
        expect_small_rotation_result(difference, reference, "scalar difference()");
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
            std::vector<T> q(static_cast<std::size_t>(reference.nq));
            std::vector<T> v(static_cast<std::size_t>(reference.nv));
            std::vector<T> out(static_cast<std::size_t>(reference.nq));
            for (int c = 0; c < reference.nq; ++c) {
                q[static_cast<std::size_t>(c)]
                    = reference.q[static_cast<std::size_t>(c) * batch + robot];
            }
            for (int c = 0; c < reference.nv; ++c) {
                v[static_cast<std::size_t>(c)]
                    = reference.v[static_cast<std::size_t>(c) * batch + robot];
            }
            articulus::integrate(model, q.data(), v.data(), reference.dt, out.data());
            for (int c = 0; c < reference.nq; ++c) {
                next[static_cast<std::size_t>(c) * batch + robot]
                    = out[static_cast<std::size_t>(c)];
            }
        }
        expect_integrate_result(next, reference, "scalar integrate()");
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

    void test_joint_manifold_properties()
    {
        using T = double;
        const T pi = articulus::math::constants<T>::pi;
        Random random(0x8a5317c4ULL);

        for (int iteration = 0; iteration < 256; ++iteration) {
            const articulus::Vec3<T> axis = random.axis();
            const T q_scalar[] = { random.uniform(-2.5, 2.5) };
            const T v_scalar[] = { random.uniform(-2.0, 2.0) };
            const auto revolute = articulus::JointModel<T>::revolute(axis).view();
            const auto prismatic = articulus::JointModel<T>::prismatic(axis).view();
            const auto screw
                = articulus::JointModel<T>::screw(axis, random.uniform(-1.0, 1.0)).view();
            check_joint_subspace(revolute, v_scalar, 1, 1e-13);
            check_joint_subspace(prismatic, v_scalar, 1, 1e-13);
            check_joint_subspace(screw, v_scalar, 1, 1e-13);

            for (const auto& joint : { revolute, prismatic, screw }) {
                T next[1] { };
                T difference[1] { };
                joint.integrate(q_scalar, v_scalar, 0.01, next);
                joint.difference(q_scalar, next, difference);
                expect_near(
                    difference[0], 0.01 * v_scalar[0], 1e-12, "scalar joint integrate/difference");
            }

            const auto continuous = articulus::JointModel<T>::continuous_rotation(axis).view();
            const T continuous_q[] = { random.uniform(-pi, pi) };
            T continuous_next[1] { };
            continuous.integrate(continuous_q, v_scalar, 0.01, continuous_next);
            expect(continuous_next[0] >= -pi && continuous_next[0] <= pi,
                "continuous angle is not principal");
            check_joint_subspace(continuous, v_scalar, 1, 1e-13);

            T spinning_angle = continuous_q[0];
            const T spinning_velocity[] = { 0.7 };
            for (int step = 0; step < 10000; ++step) {
                T next_angle[1] { };
                continuous.integrate(&spinning_angle, spinning_velocity, 0.1, next_angle);
                spinning_angle = next_angle[0];
                expect(spinning_angle >= -pi && spinning_angle <= pi,
                    "continuous angle left its principal interval while spinning");
            }
            const T wrapped_from[] = { pi - 1e-6 };
            const T wrapped_to[] = { -pi + 1e-6 };
            T wrapped_difference[1] { };
            continuous.difference(wrapped_from, wrapped_to, wrapped_difference);
            expect_near(
                wrapped_difference[0], 2e-6, 1e-12, "continuous angle branch-cut difference");

            const auto cylindrical = articulus::JointModel<T>::cylindrical(axis).view();
            const T cylindrical_v[] = { v_scalar[0], random.uniform(-2.0, 2.0) };
            check_joint_subspace(cylindrical, cylindrical_v, 2, 1e-13);
        }

        for (int iteration = 0; iteration < 256; ++iteration) {
            const auto translation = articulus::JointModel<T>::translation3().view();
            const auto so2 = articulus::JointModel<T>::so2().view();
            const auto se2 = articulus::JointModel<T>::se2().view();
            const auto so3 = articulus::JointModel<T>::so3().view();
            const auto se3 = articulus::JointModel<T>::se3().view();
            const T translation_v[] = { random.uniform(-2.0, 2.0), random.uniform(-2.0, 2.0),
                random.uniform(-2.0, 2.0) };
            const T so2_v[] = { random.uniform(-2.0, 2.0) };
            const T se2_v[] = { random.uniform(-1.0, 1.0), random.uniform(-2.0, 2.0),
                random.uniform(-2.0, 2.0) };
            const T so3_v[] = { random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0),
                random.uniform(-1.0, 1.0) };
            const T se3_v[] = { random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0),
                random.uniform(-1.0, 1.0), random.uniform(-2.0, 2.0), random.uniform(-2.0, 2.0),
                random.uniform(-2.0, 2.0) };
            check_joint_subspace(translation, translation_v, 3, 1e-13);
            check_joint_subspace(so2, so2_v, 1, 1e-13);
            check_joint_subspace(se2, se2_v, 3, 1e-13);
            check_joint_subspace(so3, so3_v, 3, 1e-13);
            check_joint_subspace(se3, se3_v, 6, 1e-13);

            const articulus::Quaternion<T> so3_q
                = articulus::Quaternion<T>::exp(random.axis() * random.uniform(-pi, pi));
            const T so3_configuration[] = { so3_q.w, so3_q.x, so3_q.y, so3_q.z };
            const T se2_configuration[]
                = { random.uniform(-pi, pi), random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0) };
            const articulus::Quaternion<T> se3_q
                = articulus::Quaternion<T>::exp(random.axis() * random.uniform(-pi, pi));
            const T se3_configuration[] = { se3_q.w, se3_q.x, se3_q.y, se3_q.z,
                random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0) };
            T next_so3[4] { };
            T difference_so3[3] { };
            so3.integrate(so3_configuration, so3_v, 0.01, next_so3);
            so3.difference(so3_configuration, next_so3, difference_so3);
            for (int i = 0; i < 3; ++i) {
                expect_near(
                    difference_so3[i], 0.01 * so3_v[i], 1e-11, "SO(3) joint integrate/difference");
            }
            T next_se2[3] { };
            T difference_se2[3] { };
            se2.integrate(se2_configuration, se2_v, 0.01, next_se2);
            se2.difference(se2_configuration, next_se2, difference_se2);
            for (int i = 0; i < 3; ++i) {
                expect_near(
                    difference_se2[i], 0.01 * se2_v[i], 1e-11, "SE(2) joint integrate/difference");
            }
            T next_se3[7] { };
            T difference_se3[6] { };
            se3.integrate(se3_configuration, se3_v, 0.01, next_se3);
            se3.difference(se3_configuration, next_se3, difference_se3);
            for (int i = 0; i < 6; ++i) {
                expect_near(
                    difference_se3[i], 0.01 * se3_v[i], 2e-10, "SE(3) joint integrate/difference");
            }
        }
    }

    void run()
    {
        test_vectors_and_matrices();
        test_so2_so3_and_quaternion_edges();
        test_se2_and_se3_manifolds();
        test_se3_float_log_edges();
        test_small_angle_accuracy<float>();
        test_small_angle_accuracy<double>();
        test_small_rotation_difference_accuracy<float>();
        test_small_rotation_difference_accuracy<double>();
        test_quaternion_exp_accuracy<float>();
        test_quaternion_exp_accuracy<double>();
        test_se3_integrate_convention<float>();
        test_se3_integrate_convention<double>();
        test_integrate_matches_long_double<float>();
        test_integrate_matches_long_double<double>();
        test_spatial_identities();
        test_joint_manifold_properties();
    }

} // namespace articulus_test::property_manifold
