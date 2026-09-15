#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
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
        model.add_body("link", 0, articulus::JointType::Revolute,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.0 } },
            { 0.0, 1.0, 0.0 }, inertia);
        articulus::SingleWorkspace<T> workspace(model);

        const T q[] = { 0.0 };
        const T v[] = { 0.0 };
        const T a[] = { 0.0 };
        T tau[] = { 0.0 };
        articulus::rnea(model, q, v, a, tau, workspace);

        // The joint origin and COM together place the COM one metre along +X,
        // so gravity produces a +Y torque and the required actuator torque is
        // -Y.
        expect_near(tau[0], -19.62, 1e-10, "one-link gravity torque");
    }

    void test_float_and_batch_types()
    {
        articulus::Model<double> double_model;
        double_model.add_root();
        double_model.add_body("link", 0, articulus::JointType::Revolute,
            articulus::SE3<double>::identity(), { 0.0, 0.0, 1.0 });
        const articulus::Model<float> model = double_model.cast<float>();
        model.view();

        articulus::Model<float> direct_model;
        direct_model.add_root();
        direct_model.add_body("link", 0, articulus::JointType::Revolute,
            articulus::SE3<float>::identity(), { 0.0F, 0.0F, 1.0F });
        articulus::BatchState<float> state(direct_model, 4);
        state.q_at(0)[2] = 0.25F;
        articulus::SingleWorkspace<float> workspace(direct_model);
        const float q[] = { 0.25F };
        const float v[] = { 0.0F };
        const float a[] = { 0.0F };
        float tau[] = { 0.0F };
        articulus::rnea(model, q, v, a, tau, workspace);
        expect(std::isfinite(tau[0]), "float RNEA");
    }

    void test_joint_models_and_variable_dimensions()
    {
        using T = double;
        const auto spherical = articulus::JointModel<T>::spherical().view();
        const auto free_joint = articulus::JointModel<T>::free().view();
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
            0.5,
            -0.2,
            0.7,
            free_quaternion.w,
            free_quaternion.x,
            free_quaternion.y,
            free_quaternion.z,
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
        model.add_body(
            "ball", 0, articulus::JointModel<T>::spherical(), articulus::SE3<T>::identity());
        model.add_body("floating", 1, articulus::JointModel<T>::free(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.0 } });
        expect(model.nq() == 11 && model.nv() == 9, "model variable dimensions");
        expect(model.q_index()[1] == 0 && model.v_index()[1] == 0, "spherical offsets");
        expect(model.q_index()[2] == 4 && model.v_index()[2] == 3, "free-joint offsets");

        T q[11] { };
        model.neutral_configuration(q);
        expect_near(q[0], 1.0, 1e-12, "spherical neutral quaternion");
        expect_near(q[7], 1.0, 1e-12, "free-joint neutral quaternion");
        for (int i = 0; i < 4; ++i) {
            q[i] = spherical_q[i];
        }
        q[4] = 0.2;
        q[5] = -0.1;
        q[6] = 0.4;
        for (int i = 0; i < 4; ++i) {
            q[7 + i] = spherical_q[i];
        }
        const T v[9] = { 0.1, -0.2, 0.3, 0.2, -0.1, 0.4, -0.3, 0.2, 0.1 };
        const T a[9] = { -0.2, 0.1, 0.3, 0.1, 0.2, -0.2, 0.3, -0.1, 0.2 };
        T tau[9] { };
        articulus::SingleWorkspace<T> workspace(model);
        articulus::rnea(model, q, v, a, tau, workspace);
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
        articulus::SingleWorkspace<T> workspace(model);
        articulus::forward_kinematics(model, q, workspace);
        articulus::update_frames(model, workspace);
        expect_near(workspace.frame_pose[tool].translation.x, 0.0, 1e-12, "tool pose x");
        expect_near(workspace.frame_pose[tool].translation.y, 1.0, 1e-12, "tool pose y");
        expect_near(workspace.frame_pose[sensor].translation.z, 0.5, 1e-12, "sensor pose z");

        articulus::SE3<T> body_poses[2] { };
        articulus::SE3<T> frame_poses[2] { };
        articulus::forward_frame_kinematics(model, q, workspace, body_poses, frame_poses);
        expect_near(frame_poses[tool].translation.y, 1.0, 1e-12, "combined tool pose y");

        const articulus::Model<float> float_model = model.cast<float>();
        expect(float_model.num_frames() == 2 && float_model.frame_index("tool") == tool,
            "cast preserves frames");

        articulus::JacobianWorkspace<T> jacobians(model);
        T body_jacobian[6] { };
        articulus::body_jacobian(model, q, link, workspace, jacobians, body_jacobian);
        expect_near(body_jacobian[0], 0.0, 1e-12, "body Jacobian angular x");
        expect_near(body_jacobian[1], 0.0, 1e-12, "body Jacobian angular y");
        expect_near(body_jacobian[2], 1.0, 1e-12, "body Jacobian angular z");
        expect_near(body_jacobian[3], 0.0, 1e-12, "body Jacobian linear x");
        expect_near(body_jacobian[4], 0.0, 1e-12, "body Jacobian linear y");
        expect_near(body_jacobian[5], 0.0, 1e-12, "body Jacobian linear z");

        T frame_jacobian[6] { };
        articulus::frame_jacobian(model, q, tool, workspace, jacobians, frame_jacobian);
        expect_near(frame_jacobian[0], 0.0, 1e-12, "frame Jacobian angular x");
        expect_near(frame_jacobian[1], 0.0, 1e-12, "frame Jacobian angular y");
        expect_near(frame_jacobian[2], 1.0, 1e-12, "frame Jacobian angular z");
        expect_near(frame_jacobian[3], 0.0, 1e-12, "frame Jacobian linear x");
        expect_near(frame_jacobian[4], 1.0, 1e-12, "frame Jacobian linear y");
        expect_near(frame_jacobian[5], 0.0, 1e-12, "frame Jacobian linear z");

        T world_frame_jacobian[6] { };
        articulus::frame_jacobian(model, q, tool, workspace, jacobians, world_frame_jacobian,
            articulus::ReferenceFrame::World);
        expect_near(world_frame_jacobian[2], 1.0, 1e-12, "world frame Jacobian angular z");
        expect_near(world_frame_jacobian[3], -1.0, 1e-12, "world frame Jacobian linear x");
        expect_near(world_frame_jacobian[4], 0.0, 1e-12, "world frame Jacobian linear y");

        T joint_jacobian[6] { };
        model.joint_models()[link].jacobian(joint_jacobian);
        expect_near(joint_jacobian[2], 1.0, 1e-12, "joint Jacobian angular z");
        expect_near(joint_jacobian[3], 0.0, 1e-12, "joint Jacobian linear x");
    }

} // namespace

int main()
{
    try {
        test_spatial_math();
        test_one_link_rnea();
        test_float_and_batch_types();
        test_joint_models_and_variable_dimensions();
        test_frames_and_jacobians();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus core tests passed\n";
    return EXIT_SUCCESS;
}
