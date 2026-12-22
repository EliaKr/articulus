#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/small_rotation_case.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_model
{

    void test_batch_state_layout()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }), articulus::SE3<T>::identity());
        model.add_body("translation", hinge, articulus::JointModel<T>::translation3(),
            articulus::SE3<T>::identity());

        articulus::BatchState<T> state(model, 3);
        expect(state.nq == model.nq() && state.nv == model.nv(), "BatchState model dimensions");
        state.q_of(2)[0] = 1.25;
        state.v_of(1)[1] = -0.5;
        state.a_of(0)[2] = 0.75;
        state.tau_of(2)[3] = -1.0;
        expect_near(state.q[2 * state.nq], 1.25, 0.0, "BatchState q layout");
        expect_near(state.v[1 * state.nv + 1], -0.5, 0.0, "BatchState v layout");
        expect_near(state.a[2], 0.75, 0.0, "BatchState a layout");
        expect_near(state.tau[2 * state.nv + 3], -1.0, 0.0, "BatchState tau layout");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::BatchState<T> invalid(model, -1); }, "negative",
            "negative BatchState size accepted");
    }

    void test_static_joint_collection()
    {
        using T = double;

        const auto fixed = articulus::JointModel<T>::fixed().view();
        expect(fixed.nq() == 0 && fixed.nv() == 0, "fixed-joint dimensions");
        expect_near(fixed.pose(nullptr).translation.norm(), 0.0, 1e-12, "fixed-joint pose");

        const articulus::Vec3<T> axis { 0.0, 2.0, 0.0 };
        const articulus::HingeJoint<T> hinge { axis };
        const auto hinge_view = articulus::JointModel<T> { hinge }.view();
        expect_near(
            hinge_view.motion_subspace(0).angular.y, 1.0, 1e-12, "hinge axis normalization");
        const T hinge_q[] = { 0.4 };
        expect_near(hinge_view.pose(hinge_q).rotation.log().y, 0.4, 1e-12, "hinge pose");

        const auto continuous
            = articulus::JointModel<T>::continuous_rotation({ 0.0, 1.0, 0.0 }).view();
        const T continuous_q[] = { 3.0 };
        const T continuous_v[] = { 0.4 };
        T continuous_next[1] { };
        T continuous_difference[1] { };
        continuous.integrate(continuous_q, continuous_v, 1.0, continuous_next);
        continuous.difference(continuous_q, continuous_next, continuous_difference);
        expect(continuous.nq() == 1 && continuous.nv() == 1, "continuous-joint dimensions");
        expect(continuous_next[0] >= -articulus::math::constants<T>::pi
                && continuous_next[0] <= articulus::math::constants<T>::pi,
            "continuous-joint principal angle");
        expect_near(continuous_difference[0], 0.4, 1e-12, "continuous-joint wrapped difference");

        const auto prismatic = articulus::JointModel<T>::prismatic(axis).view();
        const T prismatic_q[] = { 0.25 };
        expect_near(prismatic.pose(prismatic_q).translation.y, 0.25, 1e-12, "prismatic pose");
        expect_near(
            prismatic.motion_subspace(0).linear.y, 1.0, 1e-12, "prismatic axis normalization");

        const auto translation3 = articulus::JointModel<T>::translation3().view();
        const T translation3_q[] = { 0.1, -0.2, 0.3 };
        expect(translation3.nq() == 3 && translation3.nv() == 3, "3D translation dimensions");
        expect_near(
            translation3.pose(translation3_q).translation.z, 0.3, 1e-12, "3D translation pose");
        expect_near(
            translation3.motion_subspace(2).linear.z, 1.0, 1e-12, "3D translation motion subspace");

        const auto screw = articulus::JointModel<T>::screw({ 0.0, 0.0, 1.0 }, 0.5).view();
        const T screw_q[] = { 0.8 };
        expect_near(screw.pose(screw_q).rotation.log().z, 0.8, 1e-12, "screw rotation");
        expect_near(screw.pose(screw_q).translation.z, 0.4, 1e-12, "screw translation");
        expect_near(screw.motion_subspace(0).linear.z, 0.5, 1e-12, "screw motion subspace");

        const auto cylindrical = articulus::JointModel<T>::cylindrical({ 0.0, 0.0, 1.0 }).view();
        const T cylindrical_q[] = { 0.4, 0.6 };
        expect(cylindrical.nq() == 2 && cylindrical.nv() == 2, "cylindrical dimensions");
        expect_near(
            cylindrical.pose(cylindrical_q).translation.z, 0.6, 1e-12, "cylindrical translation");
        expect_near(
            cylindrical.pose(cylindrical_q).rotation.log().z, 0.4, 1e-12, "cylindrical rotation");

        const auto so2 = articulus::JointModel<T>::so2().view();
        const T so2_q[] = { 0.7 };
        expect(so2.nq() == 1 && so2.nv() == 1, "SO(2) dimensions");
        expect_near(so2.pose(so2_q).rotation.log().z, 0.7, 1e-12, "SO(2) pose");

        const auto se2 = articulus::JointModel<T>::se2().view();
        const T se2_q[] = { 0.4, 0.2, -0.3 };
        const T se2_v[] = { -0.1, 0.5, 0.2 };
        T se2_next[3] { };
        T se2_difference[3] { };
        const auto se2_pose = se2.pose(se2_q);
        se2.integrate(se2_q, se2_v, 0.01, se2_next);
        se2.difference(se2_q, se2_next, se2_difference);
        expect(se2.nq() == 3 && se2.nv() == 3, "SE(2) dimensions");
        expect_near(se2_pose.rotation.log().z, 0.4, 1e-12, "SE(2) angle-first pose");
        expect_near(se2_pose.translation.x, 0.2, 1e-12, "SE(2) x translation");
        expect_near(se2_pose.translation.y, -0.3, 1e-12, "SE(2) y translation");
        for (int i = 0; i < 3; ++i) {
            expect_near(se2_difference[i], 0.01 * se2_v[i], 1e-12, "SE(2) integrate/difference");
        }

        const auto so3 = articulus::JointModel<T>::so3().view();
        const auto se3 = articulus::JointModel<T>::se3().view();
        expect(so3.nq() == 4 && so3.nv() == 3, "SO(3) dimensions");
        expect(se3.nq() == 7 && se3.nv() == 6, "SE(3) dimensions");
    }

    void test_float_and_batch_types()
    {
        articulus::Model<double> double_model;
        double_model.add_root();
        double_model.add_body("link", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
            articulus::SE3<double>::identity());
        const articulus::Model<float> model = double_model.cast<float>();
        model.view();

        articulus::Model<float> direct_model;
        direct_model.add_root();
        direct_model.add_body("link", 0,
            articulus::JointModel<float>::revolute({ 0.0F, 0.0F, 1.0F }),
            articulus::SE3<float>::identity());
        articulus::BatchState<float> state(direct_model, 4);
        state.q_of(2)[0] = 0.25F;
        articulus::Workspace<float> workspace(model);
        const float q[] = { 0.25F };
        const float v[] = { 0.0F };
        const float a[] = { 0.0F };
        float tau[] = { 0.0F };
        articulus::rnea(model, workspace, q, v, a, tau);
        expect(std::isfinite(tau[0]), "float RNEA");
    }

    void test_joint_models_and_variable_dimensions()
    {
        using T = double;
        const auto spherical = articulus::JointModel<T>::so3().view();
        const auto free_joint = articulus::JointModel<T>::se3().view();
        expect(spherical.nq() == 4 && spherical.nv() == 3, "spherical dimensions");
        expect(free_joint.nq() == 7 && free_joint.nv() == 6, "free-joint dimensions");

        const articulus::Vec3<T> rotation_vector { 0.2, -0.1, 0.3 };
        const articulus::Quaternion<T> quaternion = articulus::Quaternion<T>::exp(rotation_vector);
        const T spherical_q[] = { quaternion.w, quaternion.x, quaternion.y, quaternion.z };
        const auto spherical_pose = spherical.pose(spherical_q);
        expect_near(
            (spherical_pose.rotation.log() - rotation_vector).norm(), 0.0, 1e-10, "spherical pose");

        const T spherical_v[] = { 0.4, -0.2, 0.1 };
        T spherical_next[4] { };
        spherical.integrate(spherical_q, spherical_v, 0.01, spherical_next);
        T spherical_difference[3] { };
        spherical.difference(spherical_q, spherical_next, spherical_difference);
        for (int i = 0; i < 3; ++i) {
            expect_near(spherical_difference[i], 0.01 * spherical_v[i], 1e-10,
                "spherical integrate/difference");
        }

        const articulus::Vec3<T> free_rotation { 0.1, 0.2, -0.15 };
        const articulus::Quaternion<T> free_quaternion
            = articulus::Quaternion<T>::exp(free_rotation);
        const T free_q[] = {
            free_quaternion.w,
            free_quaternion.x,
            free_quaternion.y,
            free_quaternion.z,
            0.5,
            -0.2,
            0.7,
        };
        const T free_v[] = { 0.2, -0.3, 0.1, 0.4, 0.1, -0.2 };
        T free_next[7] { };
        free_joint.integrate(free_q, free_v, 0.02, free_next);
        T free_difference[6] { };
        free_joint.difference(free_q, free_next, free_difference);
        for (int i = 0; i < 6; ++i) {
            expect_near(
                free_difference[i], 0.02 * free_v[i], 1e-10, "free-joint integrate/difference");
        }

        articulus::Model<T> model;
        model.add_root();
        model.add_body("ball", 0, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        model.add_body("floating", 1, articulus::JointModel<T>::se3(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.0 } });
        expect(model.nq() == 11 && model.nv() == 9, "model variable dimensions");
        expect(model.q_index()[1] == 0 && model.v_index()[1] == 0, "spherical offsets");
        expect(model.q_index()[2] == 4 && model.v_index()[2] == 3, "free-joint offsets");

        T q[11] { };
        model.neutral_configuration(q);
        expect_near(q[0], 1.0, 1e-12, "spherical neutral quaternion");
        expect_near(q[4], 1.0, 1e-12, "free-joint neutral quaternion");
        for (int i = 0; i < 4; ++i) {
            q[i] = spherical_q[i];
        }
        for (int i = 0; i < 4; ++i) {
            q[4 + i] = spherical_q[i];
        }
        q[8] = 0.2;
        q[9] = -0.1;
        q[10] = 0.4;
        const T v[9] = { 0.1, -0.2, 0.3, 0.2, -0.1, 0.4, -0.3, 0.2, 0.1 };
        const T a[9] = { -0.2, 0.1, 0.3, 0.1, 0.2, -0.2, 0.3, -0.1, 0.2 };
        T tau[9] { };
        articulus::Workspace<T> workspace(model);
        articulus::rnea(model, workspace, q, v, a, tau);
        for (T value : tau) {
            expect(std::isfinite(value), "variable-dimension RNEA");
        }
    }

    void test_free_floating_base_construction()
    {
        using T = double;
        const auto base_inertia = articulus::SpatialInertia<T>::from_com(
            5.0, { 0.08, -0.04, 0.12 }, { 0.7, 0.01, 0.02, 0.01, 0.8, 0.03, 0.02, 0.03, 0.9 });
        const auto link_inertia = articulus::SpatialInertia<T>::from_com(
            1.2, { 0.2, 0.0, 0.0 }, { 0.2, 0.0, 0.0, 0.0, 0.25, 0.01, 0.0, 0.01, 0.3 });

        articulus::Model<T> model;
        const int base = model.add_free_floating_base("base", base_inertia);
        const int hinge = model.add_body("hinge", base,
            articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.35, 0.0, 0.15 } }, link_inertia);
        model = model.with_gravity({ 0.4, -0.7, -9.6 });

        expect(base == 1 && hinge == 2, "free-floating base body indices");
        expect(model.num_bodies() == 3 && model.nq() == 8 && model.nv() == 7,
            "free-floating base dimensions");
        expect(
            model.parent()[base] == 0 && model.q_index()[base] == 0 && model.v_index()[base] == 0,
            "free-floating base topology");
        expect(model.joint_models()[base].nq() == 7 && model.joint_models()[base].nv() == 6,
            "free-floating base joint type");

        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(static_cast<std::size_t>(model.nv()));
        std::vector<T> a(static_cast<std::size_t>(model.nv()));
        std::vector<T> tau(static_cast<std::size_t>(model.nv()));
        std::vector<T> recovered_a(static_cast<std::size_t>(model.nv()));
        articulus::zero(model, q.data());
        const auto rotation = articulus::Quaternion<T>::exp({ 0.1, -0.15, 0.08 });
        q[0] = rotation.w;
        q[1] = rotation.x;
        q[2] = rotation.y;
        q[3] = rotation.z;
        q[4] = 0.4;
        q[5] = -0.2;
        q[6] = 0.65;
        q[7] = 0.25;
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            v[coordinate] = 0.1 * (coordinate + 1);
            a[coordinate] = -0.07 + 0.03 * coordinate;
        }

        articulus::Workspace<T> workspace(model);
        std::vector<articulus::SE3<T>> poses(static_cast<std::size_t>(model.num_bodies()));
        articulus::forward_kinematics(model, workspace, q.data(), poses.data());
        expect_near(poses[base].translation.x, q[4], 1e-12, "free-floating base pose x");
        expect_near(poses[base].translation.y, q[5], 1e-12, "free-floating base pose y");
        expect_near(poses[base].translation.z, q[6], 1e-12, "free-floating base pose z");

        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
        articulus::aba(model, workspace, q.data(), v.data(), tau.data(), recovered_a.data());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(recovered_a[coordinate], a[coordinate], 2e-10,
                "free-floating base ABA does not invert RNEA");
        }
    }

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

    // Empty-model algorithms, model construction errors, body/frame lookup, and FK through a fixed
    // body.
    void test_construction_and_lookup()
    {
        using T = double;
        articulus::Model<T> empty;
        articulus::Workspace<T> empty_workspace(empty);
        articulus::forward_kinematics(empty, empty_workspace, static_cast<const T*>(nullptr));
        articulus::rnea(empty, empty_workspace, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<T*>(nullptr));

        articulus::Model<T> model;
        expect_throws_as<std::out_of_range>(
            [&] {
                model.add_body(
                    "invalid", 0, articulus::JointModel<T>::fixed(), articulus::SE3<T>::identity());
            },
            "body before root must fail");
        model.add_root("root");
        expect_throws_as<std::logic_error>(
            [&] { model.add_root("second"); }, "second root must fail");
        const int fixed_body = model.add_body("fixed", 0, articulus::JointModel<T>::fixed(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 1.0, 2.0, 3.0 } });
        expect(fixed_body == 1, "fixed body index");
        expect_throws_as<std::out_of_range>(
            [&] {
                model.add_body("bad_parent", 99, articulus::JointModel<T>::fixed(),
                    articulus::SE3<T>::identity());
            },
            "out-of-range parent must fail");
        expect_throws_with<std::invalid_argument>(
            [&] {
                model.add_body(
                    "fixed", 0, articulus::JointModel<T>::fixed(), articulus::SE3<T>::identity());
            },
            "Duplicate", "duplicate body must fail");
        const int frame = model.add_frame("sensor", fixed_body);
        expect(frame == 0 && model.frame_index("sensor") == 0, "frame index");
        expect_throws_with<std::invalid_argument>([&] { model.add_frame("sensor", fixed_body); },
            "Duplicate", "duplicate frame must fail");
        expect_throws_as<std::out_of_range>(
            [&] { model.add_frame("bad", 99); }, "invalid frame parent must fail");
        expect_throws_with<std::invalid_argument>([&] { model.add_frame("fixed", fixed_body); },
            "Duplicate", "body/frame name collision");
        expect_throws_as<std::out_of_range>(
            [&] { model.body_index("missing"); }, "missing body lookup must fail");
        expect_throws_as<std::out_of_range>(
            [&] { model.frame_index("missing"); }, "missing frame lookup must fail");

        articulus::Workspace<T> fixed_workspace(model);
        T fixed_q[1] { };
        articulus::forward_kinematics(model, fixed_workspace, fixed_q);
        expect_vec_near(
            fixed_workspace.pose[1].translation, { 1.0, 2.0, 3.0 }, 1e-13, "fixed body FK");
    }

    // BatchState storage of a manifold model starts at the neutral configuration, and a zero-sized
    // batch is empty.
    void test_batch_state_neutral()
    {
        using T = double;
        articulus::Model<T> manifold_model;
        manifold_model.add_root();
        manifold_model.add_body(
            "ball", 0, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        articulus::BatchState<T> state(manifold_model, 3);
        expect(state.q.size() == 12 && state.v.size() == 9, "batch state storage size");
        for (int environment = 0; environment < state.batch_size; ++environment) {
            expect_near(state.q_of(environment)[0], 1.0, 0.0, "batch neutral quaternion");
            for (int coordinate = 1; coordinate < state.nq; ++coordinate) {
                expect_near(
                    state.q_of(environment)[coordinate], 0.0, 0.0, "batch neutral configuration");
            }
        }
        articulus::BatchState<T> empty_state(manifold_model, 0);
        expect(empty_state.q.empty() && empty_state.v.empty(), "zero-sized batch state");
    }

    // A copy holds the new values and everything derived from them; the original is untouched.
    template <class T> void test_with_parameters()
    {
        const articulus::Model<T> model = articulus_test::models::branching_tree<T>();
        const articulus::Vec3<T> gravity { T(0.1), T(-0.2), T(-3.0) };
        const articulus::Model<T> other_gravity = model.with_gravity(gravity);
        expect_vec_near(other_gravity.gravity(), gravity, T(0), "with_gravity value");
        expect(model.gravity().z != gravity.z, "with_gravity changed the original");

        std::vector<articulus::SpatialInertia<T>> inertias = model.inertia();
        for (articulus::SpatialInertia<T>& inertia : inertias) {
            inertia.mass *= T(3);
            inertia.center.x += T(0.05);
        }
        const articulus::Model<T> copy = model.with_inertias(inertias);

        // Built from scratch with the same inertias: what with_inertias must reproduce.
        articulus::Model<T> rebuilt;
        rebuilt.add_root(model.body_name(0), inertias[0]);
        for (int body = 1; body < model.num_bodies(); ++body) {
            rebuilt.add_body(model.body_name(body), model.parent()[body],
                model.joint_models()[body], model.Xtree()[body].to_pose(),
                inertias[static_cast<std::size_t>(body)], model.joint_info(body));
        }
        const articulus::ModelView<T> copied = copy.view();
        const articulus::ModelView<T> expected = rebuilt.view();
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect(copy.inertia()[body].mass == inertias[static_cast<std::size_t>(body)].mass,
                "with_inertias value");
            expect_near(copied.joint_inertia_tolerance[body],
                expected.joint_inertia_tolerance[body], T(0), "with_inertias tolerance");
            for (int entry = 0; entry < 36; ++entry) {
                expect_near(copied.inertia_matrix[body].v[entry],
                    expected.inertia_matrix[body].v[entry], T(0), "with_inertias matrix");
            }
            expect(model.inertia()[body].mass != inertias[static_cast<std::size_t>(body)].mass
                    || inertias[static_cast<std::size_t>(body)].mass == T(0),
                "with_inertias changed the original");
        }

        const articulus::Model<T> one = model.with_inertia(1, inertias[1]);
        expect(one.inertia()[1].mass == inertias[1].mass, "with_inertia value");
        expect(
            one.inertia()[2].mass == model.inertia()[2].mass, "with_inertia touched another body");

        std::vector<T> tolerance(static_cast<std::size_t>(model.num_bodies()));
        model.joint_inertia_tolerances(inertias.data(), 1, tolerance.data(), 1);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_near(tolerance[static_cast<std::size_t>(body)],
                expected.joint_inertia_tolerance[body], T(0), "joint_inertia_tolerances");
        }

        expect_throws_as<std::out_of_range>(
            [&] { (void)model.with_inertia(model.num_bodies(), inertias[0]); },
            "body out of range");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_inertias({ }); }, "wrong inertia count");
        articulus::SpatialInertia<T> asymmetric = inertias[1];
        asymmetric.inertia_com.v[1] += asymmetric.inertia_com.v[0] + T(1);
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_inertia(1, asymmetric); }, "asymmetric inertia");
        articulus::SpatialInertia<T> invalid = inertias[1];
        invalid.mass = T(-1);
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_inertia(1, invalid); }, "negative mass");
        invalid.mass = std::numeric_limits<T>::quiet_NaN();
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_inertia(1, invalid); }, "non-finite mass");

        // Non-PSD and triangle-inequality-violating inertias are rejected by default,
        // and accepted when validate_physical == false.
        const articulus::SpatialInertia<T> indefinite = articulus::SpatialInertia<T>::from_com(
            T(1), { }, articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1)));
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_inertia(1, indefinite); }, "indefinite inertia rejected");
        const articulus::Model<T> bypassed_indef = model.with_inertia(1, indefinite, false);
        expect(bypassed_indef.inertia()[1].inertia_com.v[8] == T(-1), "indefinite bypass works");

        const articulus::SpatialInertia<T> bad_triangle
            = articulus::SpatialInertia<T>::from_com(T(1), { },
                articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(0.1), T(0), T(0), T(0), T(0.1)));
        expect_throws_as<std::invalid_argument>([&] { (void)model.with_inertia(1, bad_triangle); },
            "triangle-inequality-violating inertia rejected");
        const articulus::Model<T> bypassed_tri = model.with_inertia(1, bad_triangle, false);
        expect(bypassed_tri.inertia()[1].inertia_com.v[0] == T(1), "triangle bypass works");

        // Placements (with_placement / with_placements) rebuild tolerances and leave original
        // intact.
        std::vector<articulus::SE3<T>> placements = model.placements();
        for (int body = 0; body < model.num_bodies(); ++body) {
            const articulus::SE3<T> p = model.placement(body);
            expect_vec_near(p.translation, placements[static_cast<std::size_t>(body)].translation,
                T(0), "placement(body) matches placements()");
        }
        for (int body = 1; body < model.num_bodies(); ++body) {
            const articulus::Twist6<T> delta { { T(0.11) * T(body), T(-0.07) * T(body), T(0.05) },
                { T(0.08) * T(body), T(-0.04), T(0.06) } };
            placements[static_cast<std::size_t>(body)]
                = placements[static_cast<std::size_t>(body)] * articulus::SE3<T>::exp(delta);
        }
        const articulus::Model<T> placed = model.with_placements(placements);
        articulus::Model<T> rebuilt_placed;
        rebuilt_placed.add_root(model.body_name(0), model.inertia()[0]);
        for (int body = 1; body < model.num_bodies(); ++body) {
            rebuilt_placed.add_body(model.body_name(body), model.parent()[body],
                model.joint_models()[body], placements[static_cast<std::size_t>(body)],
                model.inertia()[static_cast<std::size_t>(body)], model.joint_info(body));
        }
        const articulus::ModelView<T> placed_view = placed.view();
        const articulus::ModelView<T> expected_placed = rebuilt_placed.view();
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_vec_near(placed.Xtree()[body].r, expected_placed.Xtree[body].r, T(0),
                "with_placements translation");
            for (int entry = 0; entry < 9; ++entry) {
                expect_near(placed.Xtree()[body].E.v[entry], expected_placed.Xtree[body].E.v[entry],
                    T(0), "with_placements rotation");
            }
            expect_near(placed_view.joint_inertia_tolerance[body],
                expected_placed.joint_inertia_tolerance[body], T(0), "with_placements tolerance");
        }
        expect_vec_near(model.Xtree()[1].r, model.placement(1).translation, T(0),
            "with_placements left original untouched");
        const articulus::Model<T> one_placed = model.with_placement(1, placements[1]);
        expect_vec_near(
            one_placed.Xtree()[1].r, placed.Xtree()[1].r, T(0), "with_placement target");
        expect_vec_near(one_placed.Xtree()[2].r, model.Xtree()[2].r, T(0),
            "with_placement left other body untouched");

        std::vector<articulus::SpatialTransform<T>> xtrees;
        for (const articulus::SE3<T>& pose : placements) {
            xtrees.push_back(articulus::SpatialTransform<T>::from_pose(pose));
        }
        model.joint_inertia_tolerances(
            model.inertia().data(), 1, xtrees.data(), 1, tolerance.data(), 1);
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_near(tolerance[static_cast<std::size_t>(body)],
                expected_placed.joint_inertia_tolerance[body], T(0),
                "joint_inertia_tolerances with xtree");
        }

        expect_throws_as<std::out_of_range>(
            [&] { (void)model.with_placement(model.num_bodies(), placements[0]); },
            "placement body out of range");
        expect_throws_as<std::out_of_range>(
            [&] { (void)model.placement(model.num_bodies()); }, "placement getter out of range");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_placements({ }); }, "wrong placement count");
        articulus::SE3<T> bad_rot = placements[1];
        bad_rot.rotation = articulus::SO3<T>(articulus::Mat3<T>::identity() * T(2));
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_placement(1, bad_rot); }, "non-orthonormal placement");
        articulus::SE3<T> bad_trans = placements[1];
        bad_trans.translation.x = std::numeric_limits<T>::quiet_NaN();
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_placement(1, bad_trans); }, "non-finite placement");
    }

    // Model construction rejects a body inertia, a placement or a joint axis no algorithm can use,
    // and a rejected call leaves the model unchanged (also add_free_floating_base, which adds the
    // universe first).
    template <class T> void test_construction_rejects_invalid_bodies()
    {
        using articulus::JointModel;
        using articulus::SE3;
        using articulus::SpatialInertia;
        articulus::Model<T> model;
        model.add_root();
        const auto unit = SpatialInertia<T>::from_com(
            T(1), { T(0), T(0), T(0) }, articulus::Mat3<T>::identity() * T(0.1));
        auto negative = unit;
        negative.mass = T(-1);
        expect_throws_as<std::invalid_argument>(
            [&] {
                model.add_body("negative", 0, JointModel<T>::revolute({ T(0), T(0), T(1) }),
                    SE3<T>::identity(), negative);
            },
            "add_body with a negative mass");
        auto asymmetric = unit;
        asymmetric.inertia_com.v[1] = T(1);
        expect_throws_as<std::invalid_argument>(
            [&] {
                model.add_body("asymmetric", 0, JointModel<T>::revolute({ T(0), T(0), T(1) }),
                    SE3<T>::identity(), asymmetric);
            },
            "add_body with an asymmetric inertia");
        for (const auto& joint : { JointModel<T>::revolute({ T(0), T(0), T(0) }),
                 JointModel<T>::prismatic({ T(0), T(0), T(0) }),
                 JointModel<T>::continuous_rotation({ T(0), T(0), T(0) }),
                 JointModel<T>::screw({ T(0), T(0), T(0) }, T(0.1)),
                 JointModel<T>::cylindrical({ T(0), T(0), T(0) }) }) {
            expect_throws_as<std::invalid_argument>(
                [&] { model.add_body("zero_axis", 0, joint, SE3<T>::identity(), unit); },
                "a joint with a zero axis");
        }
        const T nan = std::numeric_limits<T>::quiet_NaN();
        expect_throws_as<std::invalid_argument>(
            [&] {
                model.add_body("non_finite", 0, JointModel<T>::revolute({ T(0), T(0), T(1) }),
                    SE3<T>(articulus::SO3<T>::identity(), { nan, T(0), T(0) }), unit);
            },
            "a non-finite placement");
        const articulus::Mat3<T> sheared { T(1), T(0.5), T(0), T(0), T(1), T(0), T(0), T(0), T(1) };
        expect_throws_as<std::invalid_argument>(
            [&] {
                model.add_body("sheared", 0, JointModel<T>::revolute({ T(0), T(0), T(1) }),
                    SE3<T>(articulus::SO3<T>(sheared), { T(0), T(0), T(0) }), unit);
            },
            "a placement whose rotation is not orthonormal");
        const articulus::Mat3<T> reflection { T(-1), T(0), T(0), T(0), T(1), T(0), T(0), T(0),
            T(1) };
        expect_throws_as<std::invalid_argument>(
            [&] {
                model.add_frame(
                    "mirrored", 0, SE3<T>(articulus::SO3<T>(reflection), { T(0), T(0), T(0) }));
            },
            "a frame placement that is a reflection");
        expect(model.num_bodies() == 1 && model.num_frames() == 0,
            "rejected bodies and frames leave the model unchanged");

        for (const std::string name : { "", "universe" }) {
            articulus::Model<T> floating;
            expect_throws_as<std::invalid_argument>(
                [&] { floating.add_free_floating_base(name, unit); },
                "add_free_floating_base with an invalid name");
            expect(floating.num_bodies() == 0, "a rejected free-floating base adds no universe");
        }
        articulus::Model<T> floating;
        expect_throws_as<std::invalid_argument>(
            [&] { floating.add_free_floating_base("base", negative); },
            "add_free_floating_base with a negative mass");
        expect(floating.num_bodies() == 0, "a rejected free-floating base adds no universe");
    }

    // Without mimic joints, independent_copy is a plain copy: it keeps the joint dynamics.
    template <class T> void test_independent_copy_keeps_joint_dynamics()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("link", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                T(1), { T(0.1), T(0), T(0) }, articulus::Mat3<T>::identity() * T(0.1)));
        model = model.with_armature({ T(0.5) })
                    .with_damping({ T(0.25) })
                    .with_friction({ T(0.125) }, T(0.01));
        const articulus::Model<T> copy = model.independent_copy();
        expect(copy.armature() == model.armature() && copy.damping() == model.damping()
                && copy.friction() == model.friction()
                && copy.friction_velocity() == model.friction_velocity(),
            "independent_copy without mimic joints keeps armature, damping and friction");
    }

    // The workspaces move, so they can live in a std::vector: one grown by emplace_back moves its
    // workspaces, which still give the results of new ones.
    template <class T> void test_workspaces_move()
    {
        static_assert(std::is_nothrow_move_constructible_v<articulus::Workspace<T>>
            && std::is_nothrow_move_assignable_v<articulus::Workspace<T>>);
        static_assert(std::is_nothrow_move_constructible_v<articulus::DerivativeWorkspace<T>>
            && std::is_nothrow_move_assignable_v<articulus::DerivativeWorkspace<T>>);
        static_assert(std::is_nothrow_move_constructible_v<articulus::VjpWorkspace<T>>
            && std::is_nothrow_move_assignable_v<articulus::VjpWorkspace<T>>);
        static_assert(std::is_nothrow_move_constructible_v<articulus::JvpWorkspace<T>>
            && std::is_nothrow_move_assignable_v<articulus::JvpWorkspace<T>>);

        const articulus::Model<T> model = models::branching_tree<T>();
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        articulus::neutral(model, q.data());
        std::vector<T> v(nv, T(0.3)), x(nv, T(-0.2)), dq(nv, T(0.1)), bar(nv, T(1));

        std::vector<articulus::Workspace<T>> workspaces;
        std::vector<articulus::DerivativeWorkspace<T>> derivatives;
        std::vector<articulus::VjpWorkspace<T>> vjps;
        std::vector<articulus::JvpWorkspace<T>> jvps;
        for (int k = 0; k < 4; ++k) {
            workspaces.emplace_back(model);
            derivatives.emplace_back(model);
            vjps.emplace_back(model);
            jvps.emplace_back(model);
        }
        articulus::Workspace<T> assigned(model);
        assigned = std::move(workspaces.back());

        const auto run
            = [&](articulus::Workspace<T>& workspace, articulus::DerivativeWorkspace<T>& derivative,
                  articulus::VjpWorkspace<T>& vjp, articulus::JvpWorkspace<T>& jvp) {
                  std::vector<T> out(3 * nv * nv + 8 * nv);
                  T* cursor = out.data();
                  const auto take
                      = [&](std::size_t count) { return std::exchange(cursor, cursor + count); };
                  T* const a = take(nv);
                  articulus::aba(model, workspace, q.data(), v.data(), x.data(), a);
                  T* const dq_dq = take(nv * nv);
                  T* const dq_dv = take(nv * nv);
                  T* const dq_dtau = take(nv * nv);
                  articulus::aba_derivatives(model, workspace, derivative, q.data(), v.data(),
                      x.data(), dq_dq, dq_dv, dq_dtau);
                  T* const tau = take(nv);
                  T* const q_bar = take(nv);
                  T* const v_bar = take(nv);
                  T* const a_bar = take(nv);
                  articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), x.data(),
                      bar.data(), tau, q_bar, v_bar, a_bar);
                  T* const tau_jvp = take(nv);
                  T* const dtau = take(nv);
                  articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), x.data(),
                      dq.data(), dq.data(), dq.data(), tau_jvp, dtau);
                  return out;
              };
        articulus::Workspace<T> fresh(model);
        articulus::DerivativeWorkspace<T> fresh_derivative(model);
        articulus::VjpWorkspace<T> fresh_vjp(model);
        articulus::JvpWorkspace<T> fresh_jvp(model);
        const std::vector<T> expected = run(fresh, fresh_derivative, fresh_vjp, fresh_jvp);
        expect(run(workspaces.front(), derivatives.front(), vjps.front(), jvps.front()) == expected,
            "moved workspaces give the results of new ones");
        expect(run(assigned, derivatives.back(), vjps.back(), jvps.back()) == expected,
            "a move-assigned workspace gives the results of a new one");
    }

    void test_workspace_buffer_validation()
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const articulus::Model<double> model = models::branching_tree<double>();
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<double> q(nq, 0.0), v(nv, 0.1), a(nv, 0.2), tau(nv, 0.0);
        articulus::neutral(model, q.data());

        {
            articulus::Workspace<double> ws(model);
            ws.crba_subtree_force.clear();
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::rnea(model, ws, q.data(), v.data(), a.data(), tau.data()); },
                "shrunk crba_subtree_force was accepted");
        }
        {
            articulus::Workspace<double> ws(model);
            ws.constraint_vectors.clear();
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::rnea(model, ws, q.data(), v.data(), a.data(), tau.data()); },
                "shrunk constraint_vectors was accepted");
        }
        {
            articulus::Workspace<double> ws(model);
            articulus::DerivativeWorkspace<double> dws(model);
            dws.tree_vectors.clear();
            std::vector<double> dq(nv * nv), dv(nv * nv);
            expect_throws_as<std::invalid_argument>(
                [&] {
                    articulus::rnea_derivatives(
                        model, ws, dws, q.data(), v.data(), a.data(), dq.data(), dv.data());
                },
                "shrunk DerivativeWorkspace::tree_vectors was accepted");
        }
        {
            articulus::Workspace<double> ws(model);
            articulus::VjpWorkspace<double> vws(model);
            vws.mass_solve_force.clear();
            std::vector<double> bar(nv, 1.0), qb(nv), vb(nv), ab(nv);
            expect_throws_as<std::invalid_argument>(
                [&] {
                    articulus::rnea_vjp(model, ws, vws, q.data(), v.data(), a.data(), bar.data(),
                        tau.data(), qb.data(), vb.data(), ab.data());
                },
                "shrunk VjpWorkspace::mass_solve_force was accepted");
        }
#endif
    }

    TestCases cases()
    {
        return {
            { "with_parameters<float>", [] { test_with_parameters<float>(); } },
            { "workspaces_move<double>", [] { test_workspaces_move<double>(); } },
            { "workspace_buffer_validation", [] { test_workspace_buffer_validation(); } },
            { "construction_rejects_invalid_bodies<float>",
                [] { test_construction_rejects_invalid_bodies<float>(); } },
            { "construction_rejects_invalid_bodies<double>",
                [] { test_construction_rejects_invalid_bodies<double>(); } },
            { "independent_copy_keeps_joint_dynamics<double>",
                [] { test_independent_copy_keeps_joint_dynamics<double>(); } },
            { "with_parameters<double>", [] { test_with_parameters<double>(); } },
            { "batch_state_layout", [] { test_batch_state_layout(); } },
            { "static_joint_collection", [] { test_static_joint_collection(); } },
            { "float_and_batch_types", [] { test_float_and_batch_types(); } },
            { "joint_models_and_variable_dimensions",
                [] { test_joint_models_and_variable_dimensions(); } },
            { "free_floating_base_construction", [] { test_free_floating_base_construction(); } },
            { "joint_manifold_properties", [] { test_joint_manifold_properties(); } },
            { "construction_and_lookup", [] { test_construction_and_lookup(); } },
            { "batch_state_neutral", [] { test_batch_state_neutral(); } },
        };
    }

} // namespace articulus_test::scalar_model
