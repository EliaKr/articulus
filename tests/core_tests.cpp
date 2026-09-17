#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace
{

    void expect(bool condition, const char* message)
    {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    template <class T> void expect_near(T actual, T expected, T tolerance, const char* message)
    {
        if (std::abs(actual - expected) > tolerance) {
            throw std::runtime_error(message);
        }
    }

    template <class Function> void expect_throws(Function&& function, const char* message)
    {
        bool threw = false;
        try {
            function();
        } catch (const std::exception&) {
            threw = true;
        }
        expect(threw, message);
    }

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

    void test_one_link_rnea()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            2.0, { 1.0, 0.0, 0.0 }, articulus::Mat3<T>::identity());
        model.add_body("link", 0, articulus::JointModel<T>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.0 } }, inertia);
        articulus::Workspace<T> workspace(model);

        const T q[] = { 0.0 };
        const T v[] = { 0.0 };
        const T a[] = { 0.0 };
        T tau[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a, tau);

        // The joint origin and COM together place the COM one metre along +X,
        // so gravity produces a +Y torque and the required actuator torque is
        // -Y.
        expect_near(tau[0], -19.62, 1e-10, "one-link gravity torque");

        const articulus::SpatialForce<T> external_forces[] = {
            { { 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 } },
            { { 0.0, 3.0, 0.0 }, { 0.0, 0.0, 0.0 } },
        };
        T tau_with_external_force[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a, external_forces, tau_with_external_force);
        expect_near(
            tau_with_external_force[0], -22.62, 1e-10, "one-link external torque contribution");

        T tau_with_null_external_forces[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a,
            static_cast<const articulus::SpatialForce<T>*>(nullptr), tau_with_null_external_forces);
        expect_near(
            tau_with_null_external_forces[0], tau[0], 1e-10, "null external forces change RNEA");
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
        const T se2_q[] = { 0.2, -0.3, 0.4 };
        const T se2_v[] = { -0.1, 0.5, 0.2 };
        T se2_next[3] { };
        T se2_difference[3] { };
        se2.integrate(se2_q, se2_v, 0.01, se2_next);
        se2.difference(se2_q, se2_next, se2_difference);
        expect(se2.nq() == 3 && se2.nv() == 3, "SE(2) dimensions");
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
        articulus::Workspace<float> workspace(direct_model);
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

    void test_frames_and_jacobians()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const int link = model.add_body("link", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity());
        const int tool = model.add_frame(
            "tool", link, articulus::SE3<T> { articulus::SO3<T>::identity(), { 1.0, 0.0, 0.0 } });
        const int sensor = model.add_frame(
            "sensor", 0, articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.0, 0.0, 0.5 } });
        expect(model.num_bodies() == 2 && model.num_frames() == 2, "frame counts");
        expect(model.frame_index("tool") == tool && model.frame_index("sensor") == sensor,
            "frame indices");
        expect(model.nq() == 1 && model.nv() == 1, "frames do not change state dimensions");

        const T q[] = { 1.5707963267948966 };
        articulus::Workspace<T> workspace(model);
        articulus::forward_kinematics(model, workspace, q);
        articulus::update_frames(model, workspace);
        expect_near(workspace.frame_pose[tool].translation.x, 0.0, 1e-12, "tool pose x");
        expect_near(workspace.frame_pose[tool].translation.y, 1.0, 1e-12, "tool pose y");
        expect_near(workspace.frame_pose[sensor].translation.z, 0.5, 1e-12, "sensor pose z");

        articulus::SE3<T> body_poses[2] { };
        articulus::SE3<T> frame_poses[2] { };
        articulus::forward_frame_kinematics(model, workspace, q, body_poses, frame_poses);
        expect_near(frame_poses[tool].translation.y, 1.0, 1e-12, "combined tool pose y");

        const articulus::Model<float> float_model = model.cast<float>();
        expect(float_model.num_frames() == 2 && float_model.frame_index("tool") == tool,
            "cast preserves frames");

        T body_jacobian[6] { };
        articulus::body_jacobian(model, workspace, q, link, body_jacobian);
        expect_near(body_jacobian[0], 0.0, 1e-12, "body Jacobian angular x");
        expect_near(body_jacobian[1], 0.0, 1e-12, "body Jacobian angular y");
        expect_near(body_jacobian[2], 1.0, 1e-12, "body Jacobian angular z");
        expect_near(body_jacobian[3], 0.0, 1e-12, "body Jacobian linear x");
        expect_near(body_jacobian[4], 0.0, 1e-12, "body Jacobian linear y");
        expect_near(body_jacobian[5], 0.0, 1e-12, "body Jacobian linear z");

        T frame_jacobian[6] { };
        articulus::frame_jacobian(model, workspace, q, tool, frame_jacobian);
        expect_near(frame_jacobian[0], 0.0, 1e-12, "frame Jacobian angular x");
        expect_near(frame_jacobian[1], 0.0, 1e-12, "frame Jacobian angular y");
        expect_near(frame_jacobian[2], 1.0, 1e-12, "frame Jacobian angular z");
        expect_near(frame_jacobian[3], 0.0, 1e-12, "frame Jacobian linear x");
        expect_near(frame_jacobian[4], 1.0, 1e-12, "frame Jacobian linear y");
        expect_near(frame_jacobian[5], 0.0, 1e-12, "frame Jacobian linear z");

        T world_frame_jacobian[6] { };
        articulus::frame_jacobian(
            model, workspace, q, tool, world_frame_jacobian, articulus::ReferenceFrame::World);
        expect_near(world_frame_jacobian[2], 1.0, 1e-12, "world frame Jacobian angular z");
        expect_near(world_frame_jacobian[3], -1.0, 1e-12, "world frame Jacobian linear x");
        expect_near(world_frame_jacobian[4], 0.0, 1e-12, "world frame Jacobian linear y");

        T joint_jacobian[6] { };
        model.joint_models()[link].jacobian(joint_jacobian);
        expect_near(joint_jacobian[2], 1.0, 1e-12, "joint Jacobian angular z");
        expect_near(joint_jacobian[3], 0.0, 1e-12, "joint Jacobian linear x");
    }

    void test_velocities_accelerations_and_aba()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(2.0, { 0.1, -0.05, 0.2 },
            articulus::Mat3<T> { 0.8, 0.02, 0.01, 0.02, 0.9, 0.03, 0.01, 0.03, 1.1 });
        const int hinge
            = model.add_body("hinge", 0, articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.1 } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> { articulus::SO3<T>::exp({ 0.1, -0.2, 0.05 }), { 0.4, 0.1, 0.0 } },
            inertia);
        const int free = model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> { articulus::SO3<T>::exp({ -0.15, 0.1, 0.2 }), { 0.2, -0.1, 0.3 } },
            inertia);
        const int tool = model.add_frame("tool", free,
            articulus::SE3<T> { articulus::SO3<T>::exp({ 0.0, 0.2, -0.1 }), { 0.25, 0.0, 0.1 } });
        model.add_frame("base_sensor", 0,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.0, 0.0, 0.5 } });
        model.set_gravity({ 0.7, -1.1, -9.2 });

        const articulus::Quaternion<T> ball_rotation
            = articulus::Quaternion<T>::exp({ 0.2, -0.1, 0.3 });
        const articulus::Quaternion<T> free_rotation
            = articulus::Quaternion<T>::exp({ -0.1, 0.15, 0.05 });
        const T q[] = { 0.4, ball_rotation.w, ball_rotation.x, ball_rotation.y, ball_rotation.z,
            free_rotation.w, free_rotation.x, free_rotation.y, free_rotation.z, 0.3, -0.2, 0.1 };
        const T v[] = { 0.6, -0.4, 0.2, 0.3, -0.1, 0.5, -0.2, 0.4, 0.7, -0.3 };
        const T a[] = { -0.2, 0.3, -0.1, 0.4, -0.5, 0.2, 0.1, -0.3, 0.6, -0.4 };
        articulus::Workspace<T> workspace(model);
        std::vector<articulus::SpatialMotion<T>> body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> frame_velocities(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> body_accelerations(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> frame_accelerations(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> world_body_velocities(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> world_frame_velocities(model.num_frames());
        std::vector<articulus::SpatialMotion<T>> world_body_accelerations(model.num_bodies());
        std::vector<articulus::SpatialMotion<T>> world_frame_accelerations(model.num_frames());

        articulus::forward_frame_velocities(model, workspace, q, v, body_velocities.data(),
            frame_velocities.data(), articulus::ReferenceFrame::Local);
        articulus::forward_frame_accelerations(model, workspace, q, v, a, body_accelerations.data(),
            frame_accelerations.data(), articulus::ReferenceFrame::Local);
        articulus::forward_frame_velocities(model, workspace, q, v, world_body_velocities.data(),
            world_frame_velocities.data(), articulus::ReferenceFrame::World);
        articulus::forward_frame_accelerations(model, workspace, q, v, a,
            world_body_accelerations.data(), world_frame_accelerations.data(),
            articulus::ReferenceFrame::World);
        expect_near(workspace.v[0].angular.norm(), 0.0, 1e-12, "root velocity");
        expect_near(workspace.a[0].angular.norm(), 0.0, 1e-12, "root acceleration");
        for (int body = 0; body < model.num_bodies(); ++body) {
            expect_near((body_velocities[body].angular - workspace.v[body].angular).norm(), 0.0,
                1e-12, "body velocity output");
            expect_near((body_accelerations[body].linear - workspace.a[body].linear).norm(), 0.0,
                1e-12, "body acceleration output");
        }
        expect_near((frame_velocities[tool].linear - workspace.frame_v[tool].linear).norm(), 0.0,
            1e-12, "frame velocity output");
        expect_near((frame_accelerations[tool].angular - workspace.frame_a[tool].angular).norm(),
            0.0, 1e-12, "frame acceleration output");
        expect_near((world_body_velocities[free].angular
                        - workspace.pose[free].rotation.act(workspace.v[free].angular))
                        .norm(),
            0.0, 1e-12, "world body velocity output");
        const auto tool_rotation
            = workspace.pose[free].rotation * model.frames()[tool].Xframe.to_pose().rotation;
        expect_near((world_frame_velocities[tool].linear
                        - tool_rotation.act(workspace.frame_v[tool].linear))
                        .norm(),
            0.0, 1e-12, "world frame velocity output");
        expect_near((world_body_accelerations[free].linear
                        - workspace.pose[free].rotation.act(workspace.a[free].linear))
                        .norm(),
            0.0, 1e-12, "world body acceleration output");
        expect_near((world_frame_accelerations[tool].angular
                        - tool_rotation.act(workspace.frame_a[tool].angular))
                        .norm(),
            0.0, 1e-12, "world frame acceleration output");

        std::vector<T> local_body_jacobian(6 * model.nv());
        std::vector<T> local_frame_jacobian(6 * model.nv());
        articulus::body_jacobian(model, workspace, q, free, local_body_jacobian.data());
        articulus::frame_jacobian(model, workspace, q, tool, local_frame_jacobian.data());
        articulus::SpatialMotion<T> expected_body_velocity;
        articulus::SpatialMotion<T> expected_frame_velocity;
        for (int column = 0; column < model.nv(); ++column) {
            expected_body_velocity.angular.x += local_body_jacobian[6 * column] * v[column];
            expected_body_velocity.angular.y += local_body_jacobian[6 * column + 1] * v[column];
            expected_body_velocity.angular.z += local_body_jacobian[6 * column + 2] * v[column];
            expected_body_velocity.linear.x += local_body_jacobian[6 * column + 3] * v[column];
            expected_body_velocity.linear.y += local_body_jacobian[6 * column + 4] * v[column];
            expected_body_velocity.linear.z += local_body_jacobian[6 * column + 5] * v[column];
            expected_frame_velocity.angular.x += local_frame_jacobian[6 * column] * v[column];
            expected_frame_velocity.angular.y += local_frame_jacobian[6 * column + 1] * v[column];
            expected_frame_velocity.angular.z += local_frame_jacobian[6 * column + 2] * v[column];
            expected_frame_velocity.linear.x += local_frame_jacobian[6 * column + 3] * v[column];
            expected_frame_velocity.linear.y += local_frame_jacobian[6 * column + 4] * v[column];
            expected_frame_velocity.linear.z += local_frame_jacobian[6 * column + 5] * v[column];
        }
        expect_near((expected_body_velocity.angular - body_velocities[free].angular).norm(), 0.0,
            1e-11, "body velocity/Jacobian consistency");
        expect_near((expected_frame_velocity.linear - frame_velocities[tool].linear).norm(), 0.0,
            1e-11, "frame velocity/Jacobian consistency");

        std::vector<T> tau(model.nv());
        std::vector<T> recovered_acceleration(model.nv());
        articulus::rnea(model, workspace, q, v, a, tau.data());
        articulus::aba(model, workspace, q, v, tau.data(), recovered_acceleration.data());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(recovered_acceleration[coordinate], a[coordinate], 2e-10,
                "ABA does not invert RNEA");
        }

        std::vector<articulus::SpatialForce<T>> external_forces(model.num_bodies());
        external_forces[ball] = { { 0.2, -0.1, 0.3 }, { -0.4, 0.5, 0.1 } };
        external_forces[free] = { { -0.3, 0.25, 0.15 }, { 0.1, -0.2, 0.6 } };
        articulus::rnea(model, workspace, q, v, a, external_forces.data(), tau.data());
        articulus::aba(model, workspace, q, v, tau.data(), external_forces.data(),
            recovered_acceleration.data());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(recovered_acceleration[coordinate], a[coordinate], 2e-10,
                "ABA external-force inversion");
        }

        articulus::Model<T> empty;
        articulus::Workspace<T> empty_workspace(empty);
        articulus::aba(empty, empty_workspace, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<T*>(nullptr));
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

    void test_aba_positive_definite_edge_cases()
    {
        using T = double;

        const auto run_aba = [](const articulus::Model<T>& model) {
            articulus::Workspace<T> workspace(model);
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            std::vector<T> v(static_cast<std::size_t>(model.nv()));
            std::vector<T> tau(static_cast<std::size_t>(model.nv()));
            std::vector<T> a(static_cast<std::size_t>(model.nv()));
            articulus::zero(model, q.data());
            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
            return a;
        };

        // A small but still positive-definite joint-space block should remain
        // usable. This exercises the factorization near its scale-aware
        // rejection threshold without relying on a well-conditioned inertia.
        {
            articulus::Model<T> model;
            model.add_root();
            const T small_mass = articulus::math::constants<T>::epsilon * T(1024);
            model.add_body("small_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    small_mass, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            const std::vector<T> acceleration = run_aba(model);
            expect(acceleration.size() == 3, "small positive-definite ABA dimension");
            for (const T value : acceleration) {
                expect(std::isfinite(value), "small positive-definite ABA returned non-finite");
            }
        }

        // A positive-definite rotational block with one very small principal
        // inertia should also be accepted when it remains above the common
        // numerical threshold.
        {
            articulus::Model<T> model;
            model.add_root();
            const T small_inertia = articulus::math::constants<T>::epsilon * T(1024);
            model.add_body("ill_conditioned_rotation", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(
                        small_inertia, T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(2))));
            const std::vector<T> acceleration = run_aba(model);
            for (const T value : acceleration) {
                expect(std::isfinite(value), "ill-conditioned ABA returned non-finite");
            }
        }

        // The previous generic inverse could accept an indefinite block. ABA
        // must reject it because the articulated-body elimination assumes an
        // SPD joint-space inertia.
        {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("negative_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    T(-1), { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            expect_throws([&] { run_aba(model); }, "indefinite translation inertia accepted");
        }

        // Check the specialized one-DoF path as well; positivity, not merely
        // invertibility, is required there too.
        {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("negative_rotation", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))));
            expect_throws([&] { run_aba(model); }, "negative one-DoF inertia accepted");
        }

        // A block below the scale-aware threshold is treated as numerically
        // singular rather than allowing a huge, meaningless acceleration.
        {
            articulus::Model<T> model;
            model.add_root();
            const T tiny_mass = articulus::math::constants<T>::epsilon * T(64);
            model.add_body("tiny_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    tiny_mass, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            expect_throws([&] { run_aba(model); }, "near-singular joint inertia accepted");
        }
    }

    void test_configuration_algorithms()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();

        articulus::JointInfo<T> bounded_revolute;
        bounded_revolute.limits.has_position_limits = true;
        bounded_revolute.limits.position_lower = -0.5;
        bounded_revolute.limits.position_upper = 0.75;
        int parent = 0;
        const int revolute = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T> { }, bounded_revolute);
        parent = revolute;
        const int prismatic = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ 1.0, 0.0, 0.0 }), articulus::SE3<T>::identity());
        parent = prismatic;
        const int continuous = model.add_body("continuous", parent,
            articulus::JointModel<T>::continuous_rotation({ 0.0, 1.0, 0.0 }),
            articulus::SE3<T>::identity());
        parent = continuous;
        const int so2 = model.add_body(
            "so2", parent, articulus::JointModel<T>::so2(), articulus::SE3<T>::identity());
        parent = so2;
        const int so3 = model.add_body(
            "so3", parent, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        parent = so3;
        const int se2 = model.add_body(
            "se2", parent, articulus::JointModel<T>::se2(), articulus::SE3<T>::identity());
        parent = se2;
        const int se3 = model.add_body(
            "se3", parent, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        (void)se3;

        std::mt19937_64 generator(0x5a17c9e3ULL);
        std::vector<T> q(model.nq());
        std::vector<T> next(model.nq());
        std::vector<T> midpoint(model.nq());
        std::vector<T> delta(model.nv());
        std::vector<T> half_delta(model.nv());
        std::vector<T> v(model.nv());

        articulus::neutral(model, q.data());
        expect(
            articulus::is_configuration_valid(model, q.data()), "neutral configuration is invalid");
        expect_near(q[model.q_index()[revolute]], 0.125, 1e-14, "neutral revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "neutral SO(3) configuration");

        articulus::zero(model, q.data());
        expect_near(q[model.q_index()[revolute]], 0.0, 1e-14, "zero revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "zero SO(3) configuration");
        expect(articulus::is_configuration_valid(model, q.data()),
            "zero configuration is invalid as a manifold value");

        model.zero_configuration(q.data());
        expect_near(q[model.q_index()[revolute]], 0.0, 1e-14, "Model zero revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "Model zero SO(3) configuration");

        model.neutral_configuration(q.data());
        expect(articulus::is_configuration_valid(model, q.data()),
            "Model neutral configuration is invalid");
        expect_near(
            q[model.q_index()[revolute]], 0.125, 1e-14, "Model neutral revolute configuration");

        const auto check_one_sided_neutral
            = [](T bound, bool lower_bound, T expected, const char* message) {
                  articulus::Model<T> one_sided_model;
                  one_sided_model.add_root();
                  articulus::JointInfo<T> limit;
                  limit.limits.has_position_limits = true;
                  const T unbounded = std::numeric_limits<T>::max();
                  if (lower_bound) {
                      limit.limits.position_lower = bound;
                      limit.limits.position_upper = unbounded;
                  } else {
                      limit.limits.position_lower = -unbounded;
                      limit.limits.position_upper = bound;
                  }
                  one_sided_model.add_body("one_sided", 0,
                      articulus::JointModel<T>::prismatic({ 1.0, 0.0, 0.0 }),
                      articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { }, limit);
                  T one_sided_q[1] { };
                  articulus::neutral(one_sided_model, one_sided_q);
                  expect_near(one_sided_q[0], expected, 1e-14, message);
              };
        check_one_sided_neutral(0.4, true, 0.4, "one-sided lower neutral endpoint");
        check_one_sided_neutral(-0.4, false, -0.4, "one-sided upper neutral endpoint");
        check_one_sided_neutral(-0.4, true, 0.0, "one-sided lower neutral zero");
        check_one_sided_neutral(0.4, false, 0.0, "one-sided upper neutral zero");

        for (int iteration = 0; iteration < 128; ++iteration) {
            articulus::random_configuration(model, generator, q.data(), 2.0);
            expect(articulus::is_configuration_valid(model, q.data()),
                "random configuration is invalid");
            expect(q[model.q_index()[revolute]] >= -0.5 && q[model.q_index()[revolute]] <= 0.75,
                "random configuration violates scalar position limits");
            expect(std::abs(q[model.q_index()[continuous]]) <= articulus::math::constants<T>::pi,
                "random continuous configuration is not principal");
            expect(std::abs(q[model.q_index()[so2]]) <= articulus::math::constants<T>::pi,
                "random SO(2) configuration is not principal");

            // Integration is geometric and does not clamp informational joint
            // limits. Start the bounded joint in its interior for this round-trip.
            q[model.q_index()[revolute]] = 0.0;
            for (T& value : v) {
                value = std::uniform_real_distribution<T>(-0.2, 0.2)(generator);
            }
            const T dt = 0.03;
            articulus::integrate(model, q.data(), v.data(), dt, next.data());
            expect(articulus::is_configuration_valid(model, next.data()),
                "integrated configuration is invalid");
            articulus::difference(model, q.data(), next.data(), delta.data());
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(delta[coordinate], dt * v[coordinate], 3e-10,
                    "configuration integrate/difference mismatch");
            }
            expect_near(articulus::distance(model, q.data(), next.data()),
                std::sqrt(std::inner_product(delta.begin(), delta.end(), delta.begin(), T(0))),
                3e-12, "configuration distance mismatch");

            articulus::interpolate(model, q.data(), next.data(), T(0.5), midpoint.data());
            articulus::difference(model, q.data(), midpoint.data(), half_delta.data());
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(half_delta[coordinate], T(0.5) * delta[coordinate], 3e-10,
                    "configuration interpolate mismatch");
            }
            expect_near(articulus::distance(model, q.data(), q.data()), 0.0, 1e-14,
                "configuration self-distance");
        }

        const int so3_q = model.q_index()[so3];
        q[so3_q] = 0.0;
        q[so3_q + 1] = 0.0;
        q[so3_q + 2] = 0.0;
        q[so3_q + 3] = 0.0;
        expect(!articulus::is_configuration_valid(model, q.data()),
            "zero quaternion accepted as a configuration");

        expect_throws([&] { articulus::random_configuration(model, generator, q.data(), T(0)); },
            "non-positive unbounded random range accepted");

        articulus::Model<T> empty;
        std::mt19937_64 empty_generator(7);
        articulus::random_configuration(empty, empty_generator, static_cast<T*>(nullptr));
        articulus::neutral(empty, static_cast<T*>(nullptr));
        expect(articulus::is_configuration_valid(empty, static_cast<const T*>(nullptr)),
            "empty configuration is invalid");
        expect_near(articulus::distance(
                        empty, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr)),
            0.0, 0.0, "empty configuration distance");
    }

} // namespace

int main()
{
    try {
        test_math_constants();
        test_batch_state_layout();
        test_spatial_math();
        test_one_link_rnea();
        test_static_joint_collection();
        test_float_and_batch_types();
        test_joint_models_and_variable_dimensions();
        test_frames_and_jacobians();
        test_velocities_accelerations_and_aba();
        test_free_floating_base_construction();
        test_aba_positive_definite_edge_cases();
        test_configuration_algorithms();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus core tests passed\n";
    return EXIT_SUCCESS;
}
