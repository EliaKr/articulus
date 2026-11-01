#pragma once

// A small synthetic, branching robot -- torso with a head, two arms and two legs -- whose left
// and right hip joints are coupled the way some real humanoid grippers/hips are: a single motor
// drives both, so the right hip is a *mimic* of the left one. Unlike the panda gripper finger
// (the only mimic joint in the asset test suite), this mimic joint sits in the *middle* of a
// branch: the whole right knee/ankle chain hangs off it. That exercises FK/FV/FA/RNEA/CRBA
// propagation through a subtree rooted at a mimic joint, and CRBA folding a whole subtree's
// composite inertia back onto the source's row/column through the gear ratio -- neither of which
// panda's leaf-only mimic joint can exercise.
//
// Built directly (no URDF) in both Articulus and Pinocchio so the mimic joint's index ordering
// is under our control: the source (left hip) is added to `pin_model` before the joint that
// mimics it, which is what `pinocchio::JointModelMimic` requires (see
// `pinocchio_algorithm_tests.cpp`'s comment on why talos can't use Pinocchio's real mimic
// support). The (body, pin_joint) mapping is recorded directly as each joint is built, rather
// than matched up afterwards by name: `Model::add_body`'s leading `name` only registers the body
// for name lookup, it does not populate `joint_info().name` (that comes from the trailing,
// unused-here `JointInfo` argument), so a post-hoc name match would silently find nothing.

#include <articulus/articulus.hpp>

#include <pinocchio/multibody.hpp>
#include <pinocchio/multibody/joint.hpp>

#include <string>
#include <utility>
#include <vector>

#include "pinocchio_mimic_dynamics.hpp"

namespace articulus_test::pinocchio_mimic
{

    struct SyntheticMimicModel
    {
        articulus::Model<double> model;
        pinocchio::Model pin_model;
        std::vector<JointMap> mapping;
    };

    inline SyntheticMimicModel build_branching_mimic_model()
    {
        using T = double;
        using articulus::JointModel;
        using articulus::Mat3;
        using articulus::SE3;
        using articulus::SO3;
        using articulus::SpatialInertia;
        using articulus::Vec3;

        auto place
            = [](T x, T y, T z) { return SE3<T> { SO3<T>::identity(), Vec3<T> { x, y, z } }; };
        auto link = [](T mass, T cx, T cy, T cz) {
            return SpatialInertia<T>::from_com(mass, { cx, cy, cz }, Mat3<T>::identity() * 0.01);
        };
        auto pin_place = [](T x, T y, T z) {
            return pinocchio::SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(x, y, z));
        };
        auto pin_inertia = [](T mass, T cx, T cy, T cz) {
            return pinocchio::Inertia(
                mass, Eigen::Vector3d(cx, cy, cz), 0.01 * Eigen::Matrix3d::Identity());
        };

        SyntheticMimicModel result;
        articulus::Model<T>& model = result.model;
        pinocchio::Model& pin_model = result.pin_model;
        model.add_root();
        model = model.with_gravity({ 0.0, 0.0, -9.81 });
        pin_model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);

        auto add_joint = [&](const char* name, int parent, pinocchio::JointIndex pin_parent,
                             const Vec3<T>& axis, const Eigen::Vector3d& pin_axis, T x, T y, T z,
                             T mass) -> std::pair<int, pinocchio::JointIndex> {
            const int body = model.add_body(name, parent, JointModel<T>::revolute(axis),
                place(x, y, z), link(mass, 0, 0, -0.05));
            pinocchio::JointModelRevoluteUnaligned pin_joint_model(pin_axis);
            const pinocchio::JointIndex pin_joint
                = pin_model.addJoint(pin_parent, pin_joint_model, pin_place(x, y, z), name);
            pin_model.appendBodyToJoint(pin_joint, pin_inertia(mass, 0, 0, -0.05));
            result.mapping.push_back({ body, pin_joint });
            return { body, pin_joint };
        };

        const Eigen::Vector3d z_axis = Eigen::Vector3d::UnitZ();
        const Eigen::Vector3d y_axis = Eigen::Vector3d::UnitY();

        const auto [torso, pin_torso]
            = add_joint("torso", 0, 0, { 0, 0, 1 }, z_axis, 0.0, 0.0, 0.0, 8.0);
        add_joint("head", torso, pin_torso, { 0, 1, 0 }, y_axis, 0.0, 0.0, 0.3, 1.0);

        const auto [left_hip, pin_left_hip]
            = add_joint("left_hip", torso, pin_torso, { 0, 1, 0 }, y_axis, 0.0, 0.1, -0.4, 2.0);
        const auto [left_knee, pin_left_knee] = add_joint(
            "left_knee", left_hip, pin_left_hip, { 0, 1, 0 }, y_axis, 0.0, 0.0, -0.35, 1.5);
        add_joint(
            "left_ankle", left_knee, pin_left_knee, { 0, 1, 0 }, y_axis, 0.0, 0.0, -0.35, 0.8);

        // The right hip mimics the left hip: one motor, two coupled joints.
        const T multiplier = 1.0;
        const T offset = 0.0;
        const int right_hip
            = model.add_mimic_body("right_hip", torso, JointModel<T>::revolute({ 0, 1, 0 }),
                place(0.0, -0.1, -0.4), left_hip, multiplier, offset, link(2.0, 0, 0, -0.05));
        pinocchio::JointModelRevoluteUnaligned right_hip_inner(y_axis);
        const pinocchio::JointIndex pin_right_hip = pin_model.addJoint(pin_torso,
            pinocchio::JointModelMimic(
                right_hip_inner, pin_model.joints[pin_left_hip], multiplier, offset),
            pin_place(0.0, -0.1, -0.4), "right_hip");
        pin_model.appendBodyToJoint(pin_right_hip, pin_inertia(2.0, 0, 0, -0.05));
        result.mapping.push_back({ right_hip, pin_right_hip });

        const auto [right_knee, pin_right_knee] = add_joint(
            "right_knee", right_hip, pin_right_hip, { 0, 1, 0 }, y_axis, 0.0, 0.0, -0.35, 1.5);
        add_joint(
            "right_ankle", right_knee, pin_right_knee, { 0, 1, 0 }, y_axis, 0.0, 0.0, -0.35, 0.8);

        const auto [left_shoulder, pin_left_shoulder] = add_joint(
            "left_shoulder", torso, pin_torso, { 0, 0, 1 }, z_axis, 0.0, 0.2, 0.15, 1.0);
        add_joint("left_elbow", left_shoulder, pin_left_shoulder, { 0, 1, 0 }, y_axis, 0.0, 0.0,
            -0.25, 0.6);

        const auto [right_shoulder, pin_right_shoulder] = add_joint(
            "right_shoulder", torso, pin_torso, { 0, 0, 1 }, z_axis, 0.0, -0.2, 0.15, 1.0);
        add_joint("right_elbow", right_shoulder, pin_right_shoulder, { 0, 1, 0 }, y_axis, 0.0, 0.0,
            -0.25, 0.6);

        return result;
    }

} // namespace articulus_test::pinocchio_mimic
