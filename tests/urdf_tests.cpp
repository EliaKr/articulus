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
                articulus::urdf::parse("<robot><link name=\"base\"/><link name=\"tip\"/>"
                                       "<joint name=\"j\" type=\"planar\"><parent link=\"base\"/>"
                                       "<child link=\"tip\"/></joint></robot>");
            },
            "unsupported joint type must fail");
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
            = { 0.4, -0.5, 0.6, rotation.w, rotation.x, rotation.y, rotation.z };
        articulus::Workspace<double> floating_workspace(floating_model);
        articulus::SE3<double> floating_pose[2];
        articulus::forward_kinematics(
            floating_model, floating_workspace, floating_q, floating_pose);
        expect_near(floating_pose[1].translation.x, 0.5, 1e-12, "URDF floating FK x");
        expect_near(floating_pose[1].translation.y, -0.3, 1e-12, "URDF floating FK y");
        expect_near(floating_pose[1].translation.z, 0.9, 1e-12, "URDF floating FK z");

        test_invalid_urdf_inputs();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus URDF tests passed\n";
    return EXIT_SUCCESS;
}
