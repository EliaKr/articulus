#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void expect(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class T>
void expect_near(T actual, T expected, T tolerance, const char* message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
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

} // namespace

int main() {
    try {
        const auto model = articulus::urdf::parse(robot_xml);
        expect(model.num_bodies() == 3, "URDF body count");
        expect(model.nq() == 2 && model.nv() == 2, "URDF dof count");
        expect(model.body_index("link1") == 1, "URDF link1 index");
        expect(model.body_index("link2") == 2, "URDF link2 index");

        articulus::SingleWorkspace<double> workspace(model);
        const double q[] = {1.5707963267948966, 0.25};
        articulus::SE3<double> poses[3];
        articulus::forward_kinematics(model, q, workspace, poses);

        expect_near(poses[1].translation.x, 0.0, 1e-12, "URDF FK link1 x");
        expect_near(poses[1].translation.y, 0.0, 1e-12, "URDF FK link1 y");
        expect_near(poses[1].translation.z, 0.5, 1e-12, "URDF FK link1 z");
        expect_near(poses[2].translation.x, 0.0, 1e-12, "URDF FK link2 x");
        expect_near(poses[2].translation.y, 1.25, 1e-12, "URDF FK link2 y");
        expect_near(poses[2].translation.z, 0.5, 1e-12, "URDF FK link2 z");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus URDF tests passed\n";
    return EXIT_SUCCESS;
}
