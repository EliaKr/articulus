#pragma once

// A spherical (SO(3)) joint carrying a free (SE(3)) body, built directly in Articulus and in
// Pinocchio, and one fixed (q, v, a) in both layouts: Pinocchio stores quaternions xyzw and
// position first, and the free joint's tangent [linear; angular].

#include <articulus/articulus.hpp>

#include <pinocchio/multibody.hpp>

#include <array>

namespace articulus_test::pinocchio_manifold
{

    struct Comparison
    {
        articulus::Model<double> model;
        pinocchio::Model pin_model;
        pinocchio::JointIndex pin_ball;
        pinocchio::JointIndex pin_free;
        std::array<double, 11> q;
        std::array<double, 9> v;
        std::array<double, 9> a;
        Eigen::VectorXd pin_q;
        Eigen::VectorXd pin_v;
        Eigen::VectorXd pin_a;
    };

    inline Comparison make_comparison()
    {
        using T = double;
        Comparison c;
        c.model.add_root();
        const auto ball_inertia = articulus::SpatialInertia<T>::from_com(
            2.0, { 0.1, -0.2, 0.3 }, articulus::Mat3<T>::identity());
        const articulus::Mat3<T> free_inertia_com = articulus::Mat3<T>::rotation_z(0.2)
            * articulus::Mat3<T>(0.4, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.6)
            * articulus::Mat3<T>::rotation_z(0.2).transpose();
        const auto free_inertia
            = articulus::SpatialInertia<T>::from_com(1.5, { -0.2, 0.15, 0.25 }, free_inertia_com);
        c.model.add_body("ball", 0, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity(),
            ball_inertia);
        c.model.add_body("free", 1, articulus::JointModel<T>::se3(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.4, -0.1, 0.2 } }, free_inertia);

        const articulus::Quaternion<T> ball_rotation
            = articulus::Quaternion<T>::exp({ 0.2, -0.1, 0.3 });
        const articulus::Quaternion<T> free_rotation
            = articulus::Quaternion<T>::exp({ -0.15, 0.25, 0.1 });
        c.q = { ball_rotation.w, ball_rotation.x, ball_rotation.y, ball_rotation.z, free_rotation.w,
            free_rotation.x, free_rotation.y, free_rotation.z, 0.6, -0.3, 0.8 };
        c.v = { 0.3, -0.2, 0.1, 0.4, -0.1, 0.2, 0.15, 0.25, -0.35 };
        c.a = { -0.2, 0.1, 0.25, -0.3, 0.2, -0.15, 0.1, -0.25, 0.2 };

        c.pin_ball = c.pin_model.addJoint(
            0, pinocchio::JointModelSpherical(), pinocchio::SE3::Identity(), "ball");
        c.pin_model.appendBodyToJoint(c.pin_ball,
            pinocchio::Inertia(2.0, Eigen::Vector3d(0.1, -0.2, 0.3), Eigen::Matrix3d::Identity()));
        c.pin_free = c.pin_model.addJoint(c.pin_ball, pinocchio::JointModelFreeFlyer(),
            pinocchio::SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.4, -0.1, 0.2)), "free");
        c.pin_model.appendBodyToJoint(c.pin_free,
            pinocchio::Inertia(1.5, Eigen::Vector3d(-0.2, 0.15, 0.25),
                Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix()
                    * Eigen::DiagonalMatrix<double, 3>(0.4, 0.5, 0.6)
                    * Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ())
                        .toRotationMatrix()
                        .transpose()));

        c.pin_q.resize(11);
        c.pin_q << ball_rotation.x, ball_rotation.y, ball_rotation.z, ball_rotation.w, 0.6, -0.3,
            0.8, free_rotation.x, free_rotation.y, free_rotation.z, free_rotation.w;
        c.pin_v.resize(9);
        c.pin_v << c.v[0], c.v[1], c.v[2], c.v[6], c.v[7], c.v[8], c.v[3], c.v[4], c.v[5];
        c.pin_a.resize(9);
        c.pin_a << c.a[0], c.a[1], c.a[2], c.a[6], c.a[7], c.a[8], c.a[3], c.a[4], c.a[5];
        return c;
    }

    inline std::array<double, 11> q_from_pinocchio(const Eigen::VectorXd& value)
    {
        return { value[3], value[0], value[1], value[2], value[10], value[7], value[8], value[9],
            value[4], value[5], value[6] };
    }

    inline std::array<double, 9> v_from_pinocchio(const Eigen::VectorXd& value)
    {
        return { value[0], value[1], value[2], value[6], value[7], value[8], value[3], value[4],
            value[5] };
    }

} // namespace articulus_test::pinocchio_manifold
