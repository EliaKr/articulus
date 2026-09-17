#include "go2_fixture.hpp"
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

    template <class Function> void expect_parse_failure(Function&& function, const char* message)
    {
        bool failed = false;
        try {
            function();
        } catch (const std::exception&) {
            failed = true;
        }
        expect(failed, message);
    }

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

    void test_invalid_urdf_inputs()
    {
        expect_parse_failure([] { articulus::urdf::parse("<robot><link name=\"base\"></robot>"); },
            "malformed XML must fail");
        expect_parse_failure(
            [] { articulus::urdf::parse("<not_robot/>"); }, "missing robot must fail");
        expect_parse_failure([] { articulus::urdf::parse("<robot name=\"empty\"/>"); },
            "robot without links must fail");
        expect_parse_failure(
            [] { articulus::urdf::parse("<robot><link/></robot>"); }, "unnamed link must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse("<robot><link name=\"base\"/><link name=\"base\"/></robot>");
            },
            "duplicate links must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"revolute\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><axis xyz=\"0 0 0\"/></joint></robot>");
            },
            "zero joint axis must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"revolute\"><parent link=\"missing\"/>"
                    "<child link=\"tip\"/></joint></robot>");
            },
            "unknown joint link must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"unsupported\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/></joint></robot>");
            },
            "unsupported joint type must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"revolute\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><limit lower=\"1\" upper=\"0\"/></joint></robot>");
            },
            "inverted joint limits must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"revolute\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><limit lower=\"0\" upper=\"1\" velocity=\"bad\"/>"
                    "</joint></robot>");
            },
            "malformed joint limits must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"continuous\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><limit lower=\"0\" upper=\"1\"/></joint></robot>");
            },
            "continuous position limits must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"revolute\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><mimic joint=\"other\"/></joint></robot>");
            },
            "mimic joints must fail explicitly");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"revolute\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><origin xyz=\"0 1 2 extra\"/></joint></robot>");
            },
            "vector attributes with extra values must fail");
        expect_parse_failure(
            [] { articulus::urdf::parse("<robot><link name=\"a\"/><link name=\"b\"/></robot>"); },
            "multiple roots must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse("<robot><link name=\"a\"/><link name=\"b\"/>"
                                       "<joint name=\"ab\" type=\"fixed\"><parent link=\"a\"/>"
                                       "<child link=\"b\"/></joint>"
                                       "<joint name=\"ba\" type=\"fixed\"><parent link=\"b\"/>"
                                       "<child link=\"a\"/></joint></robot>");
            },
            "cyclic graph must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse("<robot><link name=\"base\"/><link name=\"tip\">"
                                       "<inertial><mass value=\"1\"/></inertial></link></robot>");
            },
            "inertial tensor without required structure must fail");
        expect_parse_failure(
            [] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"fixed\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><origin xyz=\"0 1\"/></joint></robot>");
            },
            "malformed vector attribute must fail");
        expect_parse_failure(
            [] { articulus::urdf::load_file("/articulus/path/that/does/not/exist.urdf"); },
            "missing URDF file must fail");
    }

    void test_go2_fk_and_rnea()
    {
        using T = double;
        const auto merged_model = articulus::urdf::load_file(articulus_test::go2_urdf_path());
        articulus::urdf::UrdfOptions unmerged_options;
        unmerged_options.merge_fixed_joints = false;
        unmerged_options.add_visual_frames = false;
        unmerged_options.add_collision_frames = false;
        const auto unmerged_model
            = articulus::urdf::load_file(articulus_test::go2_urdf_path(), unmerged_options);

        expect(
            merged_model.num_bodies() == 13 && merged_model.nq() == 12 && merged_model.nv() == 12,
            "Go2 merged model dimensions");
        expect(unmerged_model.num_bodies() == 29 && unmerged_model.nq() == 12
                && unmerged_model.nv() == 12 && unmerged_model.num_frames() == 0,
            "Go2 unmerged model dimensions");

        for (const char* link : articulus_test::go2_actuated_links) {
            const int body = merged_model.body_index(link);
            const auto& info = merged_model.joint_info()[body];
            expect(info.name == std::string(link) + "_joint" && info.limits.has_position_limits
                    && info.limits.has_velocity_limit && info.limits.has_effort_limit,
                "Go2 joint metadata");
        }
        expect(merged_model.frame_index("Head_upper") >= 0
                && merged_model.frame_index("FL_foot") >= 0 && merged_model.frame_index("imu") >= 0,
            "Go2 fixed-link frames");

        articulus::Workspace<T> merged_workspace(merged_model);
        articulus::Workspace<T> unmerged_workspace(unmerged_model);
        std::vector<articulus::SE3<T>> merged_bodies(merged_model.num_bodies());
        std::vector<articulus::SE3<T>> merged_frames(merged_model.num_frames());
        std::vector<articulus::SE3<T>> unmerged_bodies(unmerged_model.num_bodies());
        std::vector<T> merged_q(merged_model.nq());
        std::vector<T> unmerged_q(unmerged_model.nq());
        std::vector<T> merged_v(merged_model.nv());
        std::vector<T> unmerged_v(unmerged_model.nv());
        std::vector<T> merged_a(merged_model.nv());
        std::vector<T> unmerged_a(unmerged_model.nv());
        std::vector<T> merged_tau(merged_model.nv());
        std::vector<T> unmerged_tau(unmerged_model.nv());
        std::vector<articulus::SpatialForce<T>> merged_external(merged_model.num_bodies());
        std::vector<articulus::SpatialForce<T>> unmerged_external(unmerged_model.num_bodies());

        auto merged_link_pose = [&](const char* link) {
            try {
                return merged_bodies[merged_model.body_index(link)];
            } catch (const std::out_of_range&) {
                return merged_frames[merged_model.frame_index(link)];
            }
        };

        auto set_state = [&](const std::array<T, 12>& q_values, std::mt19937_64& generator) {
            std::uniform_real_distribution<T> velocity_distribution(-2.0, 2.0);
            std::uniform_real_distribution<T> acceleration_distribution(-3.0, 3.0);
            std::fill(merged_q.begin(), merged_q.end(), T { });
            std::fill(unmerged_q.begin(), unmerged_q.end(), T { });
            std::fill(merged_v.begin(), merged_v.end(), T { });
            std::fill(unmerged_v.begin(), unmerged_v.end(), T { });
            std::fill(merged_a.begin(), merged_a.end(), T { });
            std::fill(unmerged_a.begin(), unmerged_a.end(), T { });
            std::fill(
                merged_external.begin(), merged_external.end(), articulus::SpatialForce<T> { });
            std::fill(
                unmerged_external.begin(), unmerged_external.end(), articulus::SpatialForce<T> { });

            for (std::size_t i = 0; i < articulus_test::go2_actuated_links.size(); ++i) {
                const char* link = articulus_test::go2_actuated_links[i];
                const int merged_body = merged_model.body_index(link);
                const int unmerged_body = unmerged_model.body_index(link);
                const T q_value = q_values[i];
                const T v_value = velocity_distribution(generator);
                const T a_value = acceleration_distribution(generator);
                merged_q[merged_model.q_index()[merged_body]] = q_value;
                unmerged_q[unmerged_model.q_index()[unmerged_body]] = q_value;
                merged_v[merged_model.v_index()[merged_body]] = v_value;
                unmerged_v[unmerged_model.v_index()[unmerged_body]] = v_value;
                merged_a[merged_model.v_index()[merged_body]] = a_value;
                unmerged_a[unmerged_model.v_index()[unmerged_body]] = a_value;

                const articulus::SpatialForce<T> force {
                    { 0.01 * static_cast<T>(i + 1), -0.02 * q_value, 0.03 * v_value },
                    { -0.04 * a_value, 0.05 * static_cast<T>(i), 0.06 * q_value },
                };
                merged_external[merged_body] = force;
                unmerged_external[unmerged_body] = force;
            }
        };

        std::mt19937_64 generator(0x8f4a2d19ULL);
        for (int iteration = 0; iteration < 32; ++iteration) {
            std::array<T, 12> q_values
                = { 0.0, -0.4, -1.2, 0.15, -0.5, -1.3, 0.2, -0.35, -1.1, -0.25, -0.45, -1.0 };
            if (iteration > 0) {
                std::uniform_real_distribution<T> q_distribution(-0.8, 0.8);
                for (T& value : q_values) {
                    value = q_distribution(generator);
                }
            }
            set_state(q_values, generator);

            articulus::forward_frame_kinematics(merged_model, merged_workspace, merged_q.data(),
                merged_bodies.data(), merged_frames.data());
            articulus::forward_kinematics(
                unmerged_model, unmerged_workspace, unmerged_q.data(), unmerged_bodies.data());
            for (const char* link : articulus_test::go2_links) {
                const articulus::SE3<T> actual = merged_link_pose(link);
                const articulus::SE3<T>& expected
                    = unmerged_bodies[unmerged_model.body_index(link)];
                for (int row = 0; row < 3; ++row) {
                    for (int column = 0; column < 3; ++column) {
                        expect_near(actual.rotation.matrix()(row, column),
                            expected.rotation.matrix()(row, column), 2e-12,
                            "Go2 merged/unmerged FK rotation mismatch");
                    }
                    expect_near(actual.translation[row], expected.translation[row], 2e-12,
                        "Go2 merged/unmerged FK translation mismatch");
                }
            }

            articulus::rnea(merged_model, merged_workspace, merged_q.data(), merged_v.data(),
                merged_a.data(), merged_external.data(), merged_tau.data());
            articulus::rnea(unmerged_model, unmerged_workspace, unmerged_q.data(),
                unmerged_v.data(), unmerged_a.data(), unmerged_external.data(),
                unmerged_tau.data());
            for (const char* link : articulus_test::go2_actuated_links) {
                const int merged_body = merged_model.body_index(link);
                const int unmerged_body = unmerged_model.body_index(link);
                expect_near(merged_tau[merged_model.v_index()[merged_body]],
                    unmerged_tau[unmerged_model.v_index()[unmerged_body]], 3e-10,
                    "Go2 merged/unmerged RNEA mismatch");
            }
        }
    }

} // namespace

int main()
{
    try {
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

        const auto floating_model = articulus::urdf::parse(floating_robot_xml);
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

        const auto metadata_model = articulus::urdf::parse(metadata_robot_xml);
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

        const double planar_velocity[] = { 1.0, 2.0, 3.0 };
        const auto planar_motion = metadata_model.joint_models()[planar].motion(planar_velocity);
        expect_near(planar_motion.angular.x, 0.0, 1e-12, "URDF planar angular x");
        expect_near(planar_motion.angular.y, 1.0, 1e-12, "URDF planar angular axis");
        expect_near(planar_motion.angular.z, 0.0, 1e-12, "URDF planar angular z");

        const auto cast_metadata_model = metadata_model.cast<float>();
        expect(cast_metadata_model.joint_info()[revolute].name == "shoulder"
                && cast_metadata_model.joint_info()[revolute].limits.has_position_limits,
            "URDF metadata cast");

        const auto merged_model = articulus::urdf::parse(fixed_component_robot_xml);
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
        const auto unmerged_model
            = articulus::urdf::parse(fixed_component_robot_xml, unmerged_options);
        expect(unmerged_model.num_bodies() == 3, "URDF fixed-joint opt-out");
        expect(unmerged_model.body_index("fixed_link") == 1, "URDF unmerged link body");
        expect(unmerged_model.num_frames() == 0, "URDF geometry frame opt-out");

        articulus::urdf::UrdfOptions inertial_frame_options;
        inertial_frame_options.add_inertial_frames = true;
        const auto inertial_frame_model
            = articulus::urdf::parse(fixed_component_robot_xml, inertial_frame_options);
        expect(inertial_frame_model.frame_index("base::inertial[0]") >= 0,
            "URDF inertial frame option");

        test_go2_fk_and_rnea();
        test_invalid_urdf_inputs();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus URDF tests passed\n";
    return EXIT_SUCCESS;
}
