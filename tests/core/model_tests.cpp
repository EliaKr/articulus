#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"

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

    void run()
    {
        test_batch_state_layout();
        test_static_joint_collection();
        test_float_and_batch_types();
        test_joint_models_and_variable_dimensions();
        test_free_floating_base_construction();
    }

} // namespace articulus_test::scalar_model
