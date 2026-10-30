#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/crba_derivatives.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/crba_vjp.hpp>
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
#include <vector>

#include "../support/assertions.hpp"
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
        state.q_at(0)[2] = 1.25;
        state.v_at(1)[1] = -0.5;
        state.a_at(2)[0] = 0.75;
        state.tau_at(3)[2] = -1.0;
        expect_near(state.q[2], 1.25, 0.0, "BatchState q layout");
        expect_near(state.v[1 * state.batch_size + 1], -0.5, 0.0, "BatchState v layout");
        expect_near(state.a[2 * state.batch_size], 0.75, 0.0, "BatchState a layout");
        expect_near(state.tau[3 * state.batch_size + 2], -1.0, 0.0, "BatchState tau layout");
        expect_throws([&] { articulus::BatchState<T> invalid(model, -1); },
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
        state.q_at(0)[2] = 0.25F;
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
        model.set_gravity({ 0.4, -0.7, -9.6 });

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

    void test_model_algorithms_and_edges()
    {
        using T = double;
        articulus::Model<T> empty;
        articulus::Workspace<T> empty_workspace(empty);
        articulus::forward_kinematics(empty, empty_workspace, static_cast<const T*>(nullptr));
        articulus::rnea(empty, empty_workspace, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<T*>(nullptr));

        articulus::Model<T> model;
        expect_throws(
            [&] {
                model.add_body(
                    "invalid", 0, articulus::JointModel<T>::fixed(), articulus::SE3<T>::identity());
            },
            "body before root must fail");
        model.add_root("root");
        expect_throws([&] { model.add_root("second"); }, "second root must fail");
        const int fixed_body = model.add_body("fixed", 0, articulus::JointModel<T>::fixed(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 1.0, 2.0, 3.0 } });
        expect(fixed_body == 1, "fixed body index");
        expect_throws(
            [&] {
                model.add_body("bad_parent", 99, articulus::JointModel<T>::fixed(),
                    articulus::SE3<T>::identity());
            },
            "out-of-range parent must fail");
        expect_throws(
            [&] {
                model.add_body(
                    "fixed", 0, articulus::JointModel<T>::fixed(), articulus::SE3<T>::identity());
            },
            "duplicate body must fail");
        const int frame = model.add_frame("sensor", fixed_body);
        expect(frame == 0 && model.frame_index("sensor") == 0, "frame index");
        expect_throws([&] { model.add_frame("sensor", fixed_body); }, "duplicate frame must fail");
        expect_throws([&] { model.add_frame("bad", 99); }, "invalid frame parent must fail");
        expect_throws([&] { model.add_frame("fixed", fixed_body); }, "body/frame name collision");
        expect_throws([&] { model.body_index("missing"); }, "missing body lookup must fail");
        expect_throws([&] { model.frame_index("missing"); }, "missing frame lookup must fail");

        articulus::Workspace<T> fixed_workspace(model);
        T fixed_q[1] { };
        articulus::forward_kinematics(model, fixed_workspace, fixed_q);
        expect_vec_near(
            fixed_workspace.pose[1].translation, { 1.0, 2.0, 3.0 }, 1e-13, "fixed body FK");

        articulus::Model<T> chain = make_scalar_chain();
        expect(chain.num_bodies() == 8 && chain.num_frames() == 2, "random chain dimensions");
        expect(chain.nq() == 7 && chain.nv() == 7, "random chain state dimensions");
        std::vector<T> q(chain.nq());
        std::vector<T> v(chain.nv());
        std::vector<T> a(chain.nv());
        Random random(0x5f28d3e1ULL);
        for (int i = 0; i < chain.nq(); ++i) {
            q[i] = random.uniform(-2.0, 2.0);
            v[i] = random.uniform(-1.0, 1.0);
            a[i] = random.uniform(-1.0, 1.0);
        }

        articulus::Workspace<T> workspace(chain);
        std::vector<articulus::SE3<T>> body_output(chain.num_bodies());
        std::vector<articulus::SE3<T>> frame_output(chain.num_frames());
        articulus::forward_kinematics(chain, workspace, q.data(), body_output.data());
        for (int body = 0; body < chain.num_bodies(); ++body) {
            expect_pose_near(
                body_output[body], workspace.pose[body], 1e-13, "FK output/workspace mismatch");
        }
        articulus::update_frames(chain, workspace, frame_output.data());
        for (int frame_index = 0; frame_index < chain.num_frames(); ++frame_index) {
            const auto& descriptor = chain.frames()[frame_index];
            expect_pose_near(frame_output[frame_index],
                workspace.pose[descriptor.parent_body] * descriptor.Xframe.to_pose(), 1e-13,
                "frame update mismatch");
        }
        std::vector<articulus::SE3<T>> combined_bodies(chain.num_bodies());
        std::vector<articulus::SE3<T>> combined_frames(chain.num_frames());
        articulus::forward_frame_kinematics(
            chain, workspace, q.data(), combined_bodies.data(), combined_frames.data());
        for (int body = 0; body < chain.num_bodies(); ++body) {
            expect_pose_near(
                combined_bodies[body], body_output[body], 1e-13, "combined FK body mismatch");
        }
        for (int frame_index = 0; frame_index < chain.num_frames(); ++frame_index) {
            expect_pose_near(combined_frames[frame_index], frame_output[frame_index], 1e-13,
                "combined FK frame mismatch");
        }

        const int target_body = chain.num_bodies() - 1;
        const int target_frame = chain.frame_index("tip");
        std::array<T, 42> local_body_jacobian { };
        std::array<T, 42> world_body_jacobian { };
        std::array<T, 42> local_frame_jacobian { };
        std::array<T, 42> world_frame_jacobian { };
        articulus::body_jacobian(chain, workspace, q.data(), target_body,
            local_body_jacobian.data(), articulus::ReferenceFrame::Local);
        articulus::body_jacobian(chain, workspace, q.data(), target_body,
            world_body_jacobian.data(), articulus::ReferenceFrame::LocalWorldAligned);
        articulus::frame_jacobian(chain, workspace, q.data(), target_frame,
            local_frame_jacobian.data(), articulus::ReferenceFrame::Local);
        articulus::frame_jacobian(chain, workspace, q.data(), target_frame,
            world_frame_jacobian.data(), articulus::ReferenceFrame::LocalWorldAligned);

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int coordinate = 0; coordinate < chain.nq(); ++coordinate) {
            std::vector<T> q_plus = q;
            q_plus[coordinate] += epsilon;
            articulus::Workspace<T> plus_workspace(chain);
            articulus::forward_kinematics(chain, plus_workspace, q_plus.data());

            const articulus::SE3<T>& body_pose = workspace.pose[target_body];
            const articulus::SE3<T>& body_plus_pose = plus_workspace.pose[target_body];
            const articulus::Twist6<T> body_local_delta
                = (body_pose.inverse() * body_plus_pose).log();
            const articulus::Vec3<T> body_world_angular
                = (body_plus_pose.rotation * body_pose.rotation.inverse()).log();
            const articulus::Vec3<T> body_world_linear
                = body_plus_pose.translation - body_pose.translation;
            expect_near(local_body_jacobian[6 * coordinate + 0],
                body_local_delta.angular.x / epsilon, 4e-6, "local body Jacobian angular x");
            expect_near(local_body_jacobian[6 * coordinate + 1],
                body_local_delta.angular.y / epsilon, 4e-6, "local body Jacobian angular y");
            expect_near(local_body_jacobian[6 * coordinate + 2],
                body_local_delta.angular.z / epsilon, 4e-6, "local body Jacobian angular z");
            expect_near(local_body_jacobian[6 * coordinate + 3],
                body_local_delta.linear.x / epsilon, 4e-6, "local body Jacobian linear x");
            expect_near(local_body_jacobian[6 * coordinate + 4],
                body_local_delta.linear.y / epsilon, 4e-6, "local body Jacobian linear y");
            expect_near(local_body_jacobian[6 * coordinate + 5],
                body_local_delta.linear.z / epsilon, 4e-6, "local body Jacobian linear z");
            expect_near(world_body_jacobian[6 * coordinate + 0], body_world_angular.x / epsilon,
                4e-6, "world body Jacobian angular x");
            expect_near(world_body_jacobian[6 * coordinate + 1], body_world_angular.y / epsilon,
                4e-6, "world body Jacobian angular y");
            expect_near(world_body_jacobian[6 * coordinate + 2], body_world_angular.z / epsilon,
                4e-6, "world body Jacobian angular z");
            expect_near(world_body_jacobian[6 * coordinate + 3], body_world_linear.x / epsilon,
                4e-6, "world body Jacobian linear x");
            expect_near(world_body_jacobian[6 * coordinate + 4], body_world_linear.y / epsilon,
                4e-6, "world body Jacobian linear y");
            expect_near(world_body_jacobian[6 * coordinate + 5], body_world_linear.z / epsilon,
                4e-6, "world body Jacobian linear z");

            const articulus::SE3<T>& frame_pose = workspace.frame_pose[target_frame];
            const articulus::SE3<T>& frame_plus_pose
                = plus_workspace.pose[chain.frames()[target_frame].parent_body]
                * chain.frames()[target_frame].Xframe.to_pose();
            const articulus::Twist6<T> frame_local_delta
                = (frame_pose.inverse() * frame_plus_pose).log();
            const articulus::Vec3<T> frame_world_angular
                = (frame_plus_pose.rotation * frame_pose.rotation.inverse()).log();
            const articulus::Vec3<T> frame_world_linear
                = frame_plus_pose.translation - frame_pose.translation;
            expect_near(local_frame_jacobian[6 * coordinate + 0],
                frame_local_delta.angular.x / epsilon, 4e-6, "local frame Jacobian angular x");
            expect_near(local_frame_jacobian[6 * coordinate + 1],
                frame_local_delta.angular.y / epsilon, 4e-6, "local frame Jacobian angular y");
            expect_near(local_frame_jacobian[6 * coordinate + 2],
                frame_local_delta.angular.z / epsilon, 4e-6, "local frame Jacobian angular z");
            expect_near(local_frame_jacobian[6 * coordinate + 3],
                frame_local_delta.linear.x / epsilon, 4e-6, "local frame Jacobian linear x");
            expect_near(local_frame_jacobian[6 * coordinate + 4],
                frame_local_delta.linear.y / epsilon, 4e-6, "local frame Jacobian linear y");
            expect_near(local_frame_jacobian[6 * coordinate + 5],
                frame_local_delta.linear.z / epsilon, 4e-6, "local frame Jacobian linear z");
            expect_near(world_frame_jacobian[6 * coordinate + 0], frame_world_angular.x / epsilon,
                4e-6, "world frame Jacobian angular x");
            expect_near(world_frame_jacobian[6 * coordinate + 1], frame_world_angular.y / epsilon,
                4e-6, "world frame Jacobian angular y");
            expect_near(world_frame_jacobian[6 * coordinate + 2], frame_world_angular.z / epsilon,
                4e-6, "world frame Jacobian angular z");
            expect_near(world_frame_jacobian[6 * coordinate + 3], frame_world_linear.x / epsilon,
                4e-6, "world frame Jacobian linear x");
            expect_near(world_frame_jacobian[6 * coordinate + 4], frame_world_linear.y / epsilon,
                4e-6, "world frame Jacobian linear y");
            expect_near(world_frame_jacobian[6 * coordinate + 5], frame_world_linear.z / epsilon,
                4e-6, "world frame Jacobian linear z");
        }

        chain.set_gravity({ 0.7, -3.2, -9.1 });
        std::vector<T> tau(chain.nv());
        std::fill(v.begin(), v.end(), 0.0);
        std::fill(a.begin(), a.end(), 0.0);
        articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
        const T energy_epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int coordinate = 0; coordinate < chain.nq(); ++coordinate) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[coordinate] += energy_epsilon;
            q_minus[coordinate] -= energy_epsilon;
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            const T derivative = (potential_energy(chain, plus_workspace, q_plus)
                                     - potential_energy(chain, minus_workspace, q_minus))
                / (2.0 * energy_epsilon);
            expect_near(tau[coordinate], derivative, 3e-6, "RNEA gravity gradient");
        }

        chain.set_gravity({ 0.0, 0.0, 0.0 });
        std::vector<std::vector<T>> mass_matrix(
            chain.nv(), std::vector<T>(static_cast<std::size_t>(chain.nv())));
        for (int column = 0; column < chain.nv(); ++column) {
            std::fill(a.begin(), a.end(), 0.0);
            a[column] = 1.0;
            articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
            for (int row = 0; row < chain.nv(); ++row) {
                mass_matrix[row][column] = tau[row];
            }
        }
        for (int row = 0; row < chain.nv(); ++row) {
            for (int column = 0; column < chain.nv(); ++column) {
                expect_near(mass_matrix[row][column], mass_matrix[column][row], 2e-10,
                    "RNEA mass matrix symmetry");
            }
        }
        std::fill(a.begin(), a.end(), 0.0);
        for (int coordinate = 0; coordinate < chain.nv(); ++coordinate) {
            a[coordinate] = random.uniform(-1.0, 1.0);
        }
        articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
        for (int row = 0; row < chain.nv(); ++row) {
            T expected { };
            for (int column = 0; column < chain.nv(); ++column) {
                expected += mass_matrix[row][column] * a[column];
            }
            expect_near(tau[row], expected, 3e-10, "RNEA mass matrix application");
        }

        articulus::Model<T> manifold_model;
        manifold_model.add_root();
        manifold_model.add_body(
            "ball", 0, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        articulus::BatchState<T> state(manifold_model, 3);
        expect(state.q.size() == 12 && state.v.size() == 9, "batch state storage size");
        for (int environment = 0; environment < state.batch_size; ++environment) {
            expect_near(state.q_at(0)[environment], 1.0, 0.0, "batch neutral quaternion");
            for (int coordinate = 1; coordinate < state.nq; ++coordinate) {
                expect_near(
                    state.q_at(coordinate)[environment], 0.0, 0.0, "batch neutral configuration");
            }
        }
        articulus::BatchState<T> empty_state(manifold_model, 0);
        expect(empty_state.q.empty() && empty_state.v.empty(), "zero-sized batch state");
    }

    TestCases cases()
    {
        return {
            { "batch_state_layout", [] { test_batch_state_layout(); } },
            { "static_joint_collection", [] { test_static_joint_collection(); } },
            { "float_and_batch_types", [] { test_float_and_batch_types(); } },
            { "joint_models_and_variable_dimensions",
                [] { test_joint_models_and_variable_dimensions(); } },
            { "free_floating_base_construction", [] { test_free_floating_base_construction(); } },
            { "joint_manifold_properties", [] { test_joint_manifold_properties(); } },
            { "model_algorithms_and_edges", [] { test_model_algorithms_and_edges(); } },
        };
    }

} // namespace articulus_test::scalar_model
