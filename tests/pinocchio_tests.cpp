#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

const char* robot_xml = R"xml(
<robot name="articulus_pinocchio_test">
  <link name="base"/>
  <link name="link1">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="2"/>
      <inertia ixx="0.2" ixy="0" ixz="0" iyy="0.3" iyz="0" izz="0.4"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <origin xyz="0.4 0 0" rpy="0 0 0"/>
      <mass value="1"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.2" iyz="0" izz="0.3"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="10"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0.8 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="10"/>
  </joint>
</robot>
)xml";

void expect_near(double a, double b, double tolerance, const char* message) {
    if (std::abs(a - b) > tolerance) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    try {
        const auto articulus_model = articulus::urdf::parse(robot_xml);
        articulus::SingleWorkspace<double> workspace(articulus_model);
        const double q[] = {0.3, -0.4};
        const double qd[] = {0.7, -0.2};
        const double qdd[] = {-0.1, 0.5};
        double articulus_tau[] = {0.0, 0.0};
        articulus::rnea(
            articulus_model, q, qd, qdd, articulus_tau, workspace);

        pinocchio::Model pinocchio_model;
        pinocchio::urdf::buildModelFromXML(robot_xml, pinocchio_model);
        pinocchio::Data data(pinocchio_model);
        Eigen::VectorXd pin_q(2);
        Eigen::VectorXd pin_qd(2);
        Eigen::VectorXd pin_qdd(2);
        pin_q << q[0], q[1];
        pin_qd << qd[0], qd[1];
        pin_qdd << qdd[0], qdd[1];
        const Eigen::VectorXd pin_tau = pinocchio::rnea(
            pinocchio_model, data, pin_q, pin_qd, pin_qdd);

        for (int i = 0; i < 2; ++i) {
            expect_near(articulus_tau[i], pin_tau[i], 1e-9, "RNEA differs from Pinocchio");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus Pinocchio tests passed\n";
    return EXIT_SUCCESS;
}
