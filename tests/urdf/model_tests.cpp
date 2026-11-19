#include "../support/go2_fixture.hpp"
#include <articulus/articulus.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::urdf_model
{

    const char* robot_xml = R"xml(
<robot name="articulus_test">
  <link name="base"/>
  <link name="link1">
    <inertial>
      <origin xyz="1 0 0" rpy="0 0 0"/>
      <mass value="2"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <mass value="1"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="joint2" type="prismatic">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
  </joint>
</robot>
)xml";

    const char* floating_robot_xml = R"xml(
<robot name="articulus_floating_test">
  <link name="base"/>
  <link name="body"/>
  <joint name="floating" type="floating">
    <parent link="base"/>
    <child link="body"/>
    <origin xyz="0.1 0.2 0.3" rpy="0 0 0"/>
  </joint>
</robot>
)xml";

    const char* metadata_robot_xml = R"xml(
<robot name="articulus_metadata_test">
  <link name="base"/>
  <link name="revolute_link"/>
  <link name="continuous_link"/>
  <link name="prismatic_link"/>
  <link name="planar_link"/>
  <link name="floating_link"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="revolute_link"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.3" effort="7.5" velocity="2.2"/>
    <dynamics damping="0.15" friction="0.03"/>
  </joint>
  <joint name="wheel" type="continuous">
    <parent link="revolute_link"/>
    <child link="continuous_link"/>
    <axis xyz="0 0 1"/>
    <limit effort="8.0" velocity="4.0"/>
  </joint>
  <joint name="slider" type="prismatic">
    <parent link="continuous_link"/>
    <child link="prismatic_link"/>
    <axis xyz="1 0 0"/>
    <limit lower="0.1" upper="0.9" effort="12.0" velocity="1.5"/>
  </joint>
  <joint name="platform" type="planar">
    <parent link="prismatic_link"/>
    <child link="planar_link"/>
    <axis xyz="0 1 0"/>
  </joint>
  <joint name="floating" type="floating">
    <parent link="planar_link"/>
    <child link="floating_link"/>
  </joint>
</robot>
)xml";

    const char* fixed_component_robot_xml = R"xml(
<robot name="articulus_fixed_component_test">
  <link name="base">
    <inertial>
      <mass value="1"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  <link name="fixed_link">
    <inertial>
      <mass value="2"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
    <visual name="mesh">
      <origin xyz="0 0 1" rpy="0 0 0"/>
      <geometry><box size="1 1 1"/></geometry>
    </visual>
    <collision>
      <geometry><box size="1 1 1"/></geometry>
    </collision>
  </link>
  <link name="tip"/>
  <joint name="fixed_mount" type="fixed">
    <parent link="base"/>
    <child link="fixed_link"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="hinge" type="revolute">
    <parent link="fixed_link"/>
    <child link="tip"/>
    <origin xyz="0 2 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
</robot>
)xml";

    void test_urdf_model_and_metadata()
    {
        const auto model = articulus::urdf::parse(robot_xml);
        expect(model.num_bodies() == 3, "URDF body count");
        expect(model.nq() == 2 && model.nv() == 2, "URDF dof count");
        expect(model.body_index("link1") == 1, "URDF link1 index");
        expect(model.body_index("link2") == 2, "URDF link2 index");

        articulus::Workspace<double> workspace(model);
        const double q[] = { 1.5707963267948966, 0.25 };
        articulus::SE3<double> poses[3];
        articulus::forward_kinematics(model, workspace, q, poses);

        expect_near(poses[1].translation.x, 0.0, 1e-12, "URDF FK link1 x");
        expect_near(poses[1].translation.y, 0.0, 1e-12, "URDF FK link1 y");
        expect_near(poses[1].translation.z, 0.5, 1e-12, "URDF FK link1 z");
        expect_near(poses[2].translation.x, 0.0, 1e-12, "URDF FK link2 x");
        expect_near(poses[2].translation.y, 1.25, 1e-12, "URDF FK link2 y");
        expect_near(poses[2].translation.z, 0.5, 1e-12, "URDF FK link2 z");

        // The floating, metadata and fixed-component fixtures have massless moving links
        // (kinematics only).
        articulus::urdf::UrdfOptions kinematics_only;
        kinematics_only.check_inertia = false;
        const auto floating_model = articulus::urdf::parse(floating_robot_xml, kinematics_only);
        expect(
            floating_model.nq() == 7 && floating_model.nv() == 6, "URDF floating joint dimensions");
        expect(floating_model.joint_models()[1].nq() == 7
                && floating_model.joint_models()[1].nv() == 6,
            "URDF floating joint dimensions");
        const auto rotation = articulus::Quaternion<double>::exp({ 0.1, -0.2, 0.3 });
        const double floating_q[]
            = { rotation.w, rotation.x, rotation.y, rotation.z, 0.4, -0.5, 0.6 };
        articulus::Workspace<double> floating_workspace(floating_model);
        articulus::SE3<double> floating_pose[2];
        articulus::forward_kinematics(
            floating_model, floating_workspace, floating_q, floating_pose);
        expect_near(floating_pose[1].translation.x, 0.5, 1e-12, "URDF floating FK x");
        expect_near(floating_pose[1].translation.y, -0.3, 1e-12, "URDF floating FK y");
        expect_near(floating_pose[1].translation.z, 0.9, 1e-12, "URDF floating FK z");

        articulus::urdf::UrdfOptions synthesized_floating_options;
        synthesized_floating_options.free_floating_base = true;
        synthesized_floating_options.add_visual_frames = false;
        synthesized_floating_options.add_collision_frames = false;
        synthesized_floating_options.check_inertia = false;
        const auto synthesized_floating_model
            = articulus::urdf::parse(robot_xml, synthesized_floating_options);
        expect(synthesized_floating_model.num_bodies() == 4 && synthesized_floating_model.nq() == 9
                && synthesized_floating_model.nv() == 8,
            "URDF synthesized floating base dimensions");
        expect(synthesized_floating_model.body_index("base") == 1
                && synthesized_floating_model.parent()[1] == 0
                && synthesized_floating_model.joint_models()[1].nq() == 7
                && synthesized_floating_model.joint_models()[1].nv() == 6,
            "URDF synthesized floating base topology");
        expect(synthesized_floating_model.joint_info()[1].name == "root_joint",
            "URDF synthesized floating base joint name");
        std::vector<double> synthesized_q(
            static_cast<std::size_t>(synthesized_floating_model.nq()));
        articulus::zero(synthesized_floating_model, synthesized_q.data());
        synthesized_q[4] = 0.4;
        synthesized_q[5] = -0.5;
        synthesized_q[6] = 0.6;
        std::vector<articulus::SE3<double>> synthesized_poses(
            static_cast<std::size_t>(synthesized_floating_model.num_bodies()));
        articulus::Workspace<double> synthesized_workspace(synthesized_floating_model);
        articulus::forward_kinematics(synthesized_floating_model, synthesized_workspace,
            synthesized_q.data(), synthesized_poses.data());
        expect_near(
            synthesized_poses[1].translation.x, 0.4, 1e-12, "URDF synthesized floating FK x");
        expect_near(
            synthesized_poses[1].translation.y, -0.5, 1e-12, "URDF synthesized floating FK y");
        expect_near(
            synthesized_poses[1].translation.z, 0.6, 1e-12, "URDF synthesized floating FK z");

        const auto explicit_floating_with_option
            = articulus::urdf::parse(floating_robot_xml, synthesized_floating_options);
        expect(explicit_floating_with_option.num_bodies() == 2
                && explicit_floating_with_option.nq() == 7
                && explicit_floating_with_option.nv() == 6,
            "URDF explicit floating base was duplicated");

        const auto metadata_model = articulus::urdf::parse(metadata_robot_xml, kinematics_only);
        expect(metadata_model.nq() == 13 && metadata_model.nv() == 12,
            "URDF metadata model dimensions");
        const int revolute = metadata_model.body_index("revolute_link");
        const int continuous = metadata_model.body_index("continuous_link");
        const int prismatic = metadata_model.body_index("prismatic_link");
        const int planar = metadata_model.body_index("planar_link");
        const int floating = metadata_model.body_index("floating_link");

        expect(std::holds_alternative<articulus::RevoluteJoint<double>>(
                   metadata_model.joint_models()[revolute].model),
            "URDF revolute joint family");
        expect(std::holds_alternative<articulus::ContinuousRotationJoint<double>>(
                   metadata_model.joint_models()[continuous].model),
            "URDF continuous joint family");
        expect(std::holds_alternative<articulus::PrismaticJoint<double>>(
                   metadata_model.joint_models()[prismatic].model),
            "URDF prismatic joint family");
        expect(std::holds_alternative<articulus::SE2Joint<double>>(
                   metadata_model.joint_models()[planar].model),
            "URDF planar joint family");
        expect(std::holds_alternative<articulus::SE3Joint<double>>(
                   metadata_model.joint_models()[floating].model),
            "URDF floating joint family");

        const auto& shoulder = metadata_model.joint_info()[revolute];
        expect(shoulder.name == "shoulder", "URDF joint name metadata");
        expect(shoulder.limits.has_position_limits && shoulder.limits.has_velocity_limit
                && shoulder.limits.has_effort_limit,
            "URDF revolute limit presence");
        expect_near(shoulder.limits.position_lower, -1.2, 1e-12, "URDF lower limit");
        expect_near(shoulder.limits.position_upper, 1.3, 1e-12, "URDF upper limit");
        expect_near(shoulder.limits.velocity, 2.2, 1e-12, "URDF velocity limit");
        expect_near(shoulder.limits.effort, 7.5, 1e-12, "URDF effort limit");
        expect(shoulder.has_damping && shoulder.has_friction, "URDF dynamics presence");
        expect_near(shoulder.damping, 0.15, 1e-12, "URDF damping");
        expect_near(shoulder.friction, 0.03, 1e-12, "URDF friction");

        const auto& wheel = metadata_model.joint_info()[continuous];
        expect(wheel.name == "wheel" && !wheel.limits.has_position_limits
                && wheel.limits.has_velocity_limit && wheel.limits.has_effort_limit,
            "URDF continuous limits");
        expect_near(wheel.limits.velocity, 4.0, 1e-12, "URDF continuous velocity limit");
        expect_near(wheel.limits.effort, 8.0, 1e-12, "URDF continuous effort limit");

        const auto& slider = metadata_model.joint_info()[prismatic];
        expect(slider.limits.has_position_limits, "URDF prismatic position limits");
        expect_near(slider.limits.position_lower, 0.1, 1e-12, "URDF prismatic lower limit");
        expect_near(slider.limits.position_upper, 0.9, 1e-12, "URDF prismatic upper limit");

        const double unbounded = std::numeric_limits<double>::max();
        expect(metadata_model.lower_q_limits().size() == 13
                && metadata_model.upper_q_limits().size() == 13
                && metadata_model.velocity_limits().size() == 12
                && metadata_model.effort_limits().size() == 12,
            "URDF expanded limit dimensions");
        expect_near(metadata_model.lower_q_limits()[0], -1.2, 1e-12, "URDF expanded lower q limit");
        expect_near(metadata_model.upper_q_limits()[0], 1.3, 1e-12, "URDF expanded upper q limit");
        expect(metadata_model.lower_q_limits()[1] == -unbounded
                && metadata_model.upper_q_limits()[1] == unbounded,
            "URDF continuous q limits");
        expect_near(
            metadata_model.velocity_limits()[0], 2.2, 1e-12, "URDF expanded velocity limit");
        expect_near(metadata_model.effort_limits()[0], 7.5, 1e-12, "URDF expanded effort limit");
        expect(metadata_model.velocity_limits()[3] == unbounded
                && metadata_model.effort_limits()[3] == unbounded,
            "URDF multidof limits");

        const double planar_velocity[6] = { 1.0, 2.0, 3.0 };
        const auto planar_motion = metadata_model.joint_models()[planar].motion(planar_velocity);
        expect_near(planar_motion.angular.x, 0.0, 1e-12, "URDF planar angular x");
        expect_near(planar_motion.angular.y, 1.0, 1e-12, "URDF planar angular axis");
        expect_near(planar_motion.angular.z, 0.0, 1e-12, "URDF planar angular z");

        const auto cast_metadata_model = metadata_model.cast<float>();
        expect(cast_metadata_model.joint_info()[revolute].name == "shoulder"
                && cast_metadata_model.joint_info()[revolute].limits.has_position_limits,
            "URDF metadata cast");

        const auto merged_model
            = articulus::urdf::parse(fixed_component_robot_xml, kinematics_only);
        expect(merged_model.num_bodies() == 2 && merged_model.nq() == 1 && merged_model.nv() == 1,
            "URDF fixed-joint merge dimensions");
        expect(merged_model.body_index("tip") == 1, "URDF merged tip body index");
        expect(merged_model.frame_index("fixed_link") >= 0, "URDF merged link frame");
        expect(merged_model.frame_index("fixed_link::visual::mesh") >= 0, "URDF visual frame");
        expect(merged_model.frame_index("fixed_link::collision[0]") >= 0, "URDF collision frame");
        expect_near(merged_model.inertia()[0].mass, 3.0, 1e-12, "URDF merged mass");
        expect_near(
            merged_model.inertia()[0].center.x, 2.0 / 3.0, 1e-12, "URDF merged center of mass");
        expect_near(
            merged_model.inertia()[0].inertia_com(1, 1), 8.0 / 3.0, 1e-12, "URDF merged inertia");

        articulus::Workspace<double> merged_workspace(merged_model);
        const double merged_q[] = { 0.0 };
        std::vector<articulus::SE3<double>> merged_body_poses(merged_model.num_bodies());
        std::vector<articulus::SE3<double>> merged_frame_poses(merged_model.num_frames());
        articulus::forward_frame_kinematics(merged_model, merged_workspace, merged_q,
            merged_body_poses.data(), merged_frame_poses.data());
        expect_near(merged_body_poses[1].translation.x, 1.0, 1e-12, "URDF merged body x");
        expect_near(merged_body_poses[1].translation.y, 2.0, 1e-12, "URDF merged body y");
        expect_near(merged_frame_poses[merged_model.frame_index("fixed_link")].translation.x, 1.0,
            1e-12, "URDF merged link frame x");
        expect_near(
            merged_frame_poses[merged_model.frame_index("fixed_link::visual::mesh")].translation.z,
            1.0, 1e-12, "URDF visual frame z");

        articulus::urdf::UrdfOptions unmerged_options;
        unmerged_options.merge_fixed_joints = false;
        unmerged_options.add_visual_frames = false;
        unmerged_options.add_collision_frames = false;
        unmerged_options.check_inertia = false;
        const auto unmerged_model
            = articulus::urdf::parse(fixed_component_robot_xml, unmerged_options);
        expect(unmerged_model.num_bodies() == 3, "URDF fixed-joint opt-out");
        expect(unmerged_model.body_index("fixed_link") == 1, "URDF unmerged link body");
        expect(unmerged_model.num_frames() == 0, "URDF geometry frame opt-out");

        articulus::urdf::UrdfOptions inertial_frame_options;
        inertial_frame_options.add_inertial_frames = true;
        inertial_frame_options.check_inertia = false;
        const auto inertial_frame_model
            = articulus::urdf::parse(fixed_component_robot_xml, inertial_frame_options);
        expect(inertial_frame_model.frame_index("base::inertial[0]") >= 0,
            "URDF inertial frame option");
    }

    // A fixed-joint component's body frame must be the frame of the link its
    // incoming (non-fixed) joint names as child, whatever order the links are
    // declared in: the joint rotates about that frame's origin. "decoration"
    // is declared before "real_link" although "real_link" is hinge's actual
    // child, and hangs 0.3 m off real_link along x. The body must still be
    // real_link, the merged inertia must be expressed in real_link's frame, and
    // rotating the hinge must swing the decoration around real_link's origin.
    const char* anchor_reorder_robot_xml = R"xml(
<robot name="articulus_anchor_reorder_test">
  <link name="base"/>
  <link name="decoration">
    <inertial><mass value="0.5"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
  </link>
  <link name="real_link">
    <inertial><mass value="1"/><inertia ixx="0.2" ixy="0" ixz="0" iyy="0.2" iyz="0" izz="0.2"/></inertial>
  </link>
  <joint name="decoration_mount" type="fixed">
    <parent link="real_link"/>
    <child link="decoration"/>
    <origin xyz="0.3 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="hinge" type="revolute">
    <parent link="base"/>
    <child link="real_link"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
</robot>
)xml";

    void test_fixed_component_anchor_reordering()
    {
        const auto model = articulus::urdf::parse(anchor_reorder_robot_xml);
        expect(model.num_bodies() == 2, "URDF anchor reorder body count");
        expect(model.body_index("real_link") == 1, "URDF anchor reorder body is the joint child");
        expect(model.frame_index("decoration") >= 0, "URDF anchor reorder merged-away frame");

        // Merged inertia in real_link's frame: mass 1.5, centre of mass at
        // (0.5 * 0.3) / 1.5 = 0.1 along x.
        const auto& inertia = model.inertia()[1];
        expect_near(inertia.mass, 1.5, 1e-12, "URDF anchor reorder merged mass");
        expect_near(inertia.center.x, 0.1, 1e-12, "URDF anchor reorder merged com x");
        expect_near(inertia.center.y, 0.0, 1e-12, "URDF anchor reorder merged com y");
        expect_near(inertia.center.z, 0.0, 1e-12, "URDF anchor reorder merged com z");

        articulus::Workspace<double> workspace(model);
        std::vector<articulus::SE3<double>> body_poses(model.num_bodies());
        std::vector<articulus::SE3<double>> frame_poses(model.num_frames());

        // At q = 0: real_link (the body) sits at hinge's origin (1, 0, 0) and
        // the decoration frame 0.3 further out.
        const double q_zero[] = { 0.0 };
        articulus::forward_frame_kinematics(
            model, workspace, q_zero, body_poses.data(), frame_poses.data());
        expect_near(body_poses[1].translation.x, 1.0, 1e-12, "URDF anchor reorder body x");
        expect_near(body_poses[1].translation.y, 0.0, 1e-12, "URDF anchor reorder body y");
        const auto& decoration = frame_poses[model.frame_index("decoration")];
        expect_near(decoration.translation.x, 1.3, 1e-12, "URDF anchor reorder frame x at zero");
        expect_near(decoration.translation.y, 0.0, 1e-12, "URDF anchor reorder frame y at zero");

        // At q = pi/2 about z through real_link's origin (1, 0, 0): the body
        // stays put and the decoration swings to (1, 0.3, 0). Rotating about
        // the decoration's own origin instead (the old behaviour) would leave
        // the decoration at (1.3, 0, 0) and move the body.
        const double q_quarter[] = { 1.5707963267948966 };
        articulus::forward_frame_kinematics(
            model, workspace, q_quarter, body_poses.data(), frame_poses.data());
        expect_near(body_poses[1].translation.x, 1.0, 1e-12, "URDF anchor reorder body x rotated");
        expect_near(body_poses[1].translation.y, 0.0, 1e-12, "URDF anchor reorder body y rotated");
        const auto& swung = frame_poses[model.frame_index("decoration")];
        expect_near(swung.translation.x, 1.0, 1e-12, "URDF anchor reorder frame x rotated");
        expect_near(swung.translation.y, 0.3, 1e-12, "URDF anchor reorder frame y rotated");
    }

    TestCases cases()
    {
        return {
            { "urdf_model_and_metadata", [] { test_urdf_model_and_metadata(); } },
            { "fixed_component_anchor_reordering",
                [] { test_fixed_component_anchor_reordering(); } },
        };
    }

} // namespace articulus_test::urdf_model
