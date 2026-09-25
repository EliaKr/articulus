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

namespace articulus_test::urdf_parser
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
        expect_throws_as<std::invalid_argument>(
            [] { articulus::urdf::parse("<robot><link name=\"base\""); },
            "malformed URDF content must use invalid_argument");
        expect_throws_as<std::runtime_error>(
            [] { articulus::urdf::load_file("/articulus/path/that/does/not/exist.urdf"); },
            "URDF file I/O failures must use runtime_error");
    }

    void test_mimic_joints()
    {
        // The mimic joint is declared *before* its source: the loader must
        // still add the source's body first.
        const char* xml = R"xml(
<robot name="gripper">
  <link name="base"><inertial><mass value="1"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="finger_b"><inertial><origin xyz="0 0 0.05"/><mass value="0.2"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="finger_a"><inertial><origin xyz="0 0 0.05"/><mass value="0.2"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="joint_b" type="prismatic"><parent link="base"/><child link="finger_b"/>
    <origin xyz="0 -0.1 0"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="joint_a" multiplier="-1.5" offset="0.05"/></joint>
  <joint name="joint_a" type="prismatic"><parent link="base"/><child link="finger_a"/>
    <origin xyz="0 0.1 0"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>)xml";
        articulus::urdf::UrdfOptions constrained;
        constrained.constrain_mimic_joints = true;
        constrained.merge_fixed_joints = false;
        const auto model = articulus::urdf::parse(xml, constrained);
        expect(model.nq() == 1 && model.nv() == 1, "mimic joint has no public coordinate");
        expect(model.num_mimic_joints() == 1, "one mimic joint");
        const auto& mimic = model.mimic_joints()[0];
        expect(model.body_index("finger_b") == mimic.body, "mimic body");
        expect(model.body_index("finger_a") == mimic.source_body, "mimic source body");
        expect(mimic.multiplier == -1.5 && mimic.offset == 0.05, "multiplier and offset");
        expect(mimic.source_body < mimic.body, "source precedes mimic");

        articulus::urdf::UrdfOptions independent;
        independent.allow_mimic_joints = true;
        independent.merge_fixed_joints = false;
        const auto reference = articulus::urdf::parse(xml, independent);
        expect(reference.nq() == 2 && reference.num_mimic_joints() == 0, "independent reference");

        articulus::Workspace<double> ws(model), wr(reference);
        const double q[] = { 0.3 };
        const double v[] = { 0.4 };
        const double a[] = { -0.2 };
        // Reference coordinates follow body order: finger_a, finger_b.
        const double qr[] = { q[0], -1.5 * q[0] + 0.05 };
        const double vr[] = { v[0], -1.5 * v[0] };
        const double ar[] = { a[0], -1.5 * a[0] };
        double tau[1] { }, tau_reference[2] { };
        articulus::rnea(model, ws, q, v, a, tau);
        articulus::rnea(reference, wr, qr, vr, ar, tau_reference);
        expect_near(tau[0], tau_reference[0] - 1.5 * tau_reference[1], 1e-12, "mimic RNEA");

        expect_parse_failure(
            [&] {
                articulus::urdf::parse(
                    "<robot><link name=\"base\"/><link name=\"tip\"/>"
                    "<joint name=\"j\" type=\"revolute\"><parent link=\"base\"/>"
                    "<child link=\"tip\"/><mimic joint=\"other\"/></joint></robot>",
                    constrained);
            },
            "unknown mimic source must fail");
    }

    void run()
    {
        test_invalid_urdf_inputs();
        test_mimic_joints();
    }

} // namespace articulus_test::urdf_parser
