#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../support/assertions.hpp"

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
                = { random.uniform(-pi, pi), random.uniform(-1.0, 1.0),
                    random.uniform(-1.0, 1.0) };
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
        test_spatial_identities();
        test_joint_manifold_properties();
    }

} // namespace articulus_test::property_manifold
