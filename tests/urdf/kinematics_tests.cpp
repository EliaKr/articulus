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

namespace articulus_test::urdf_kinematics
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

    void run() { test_go2_fk_and_rnea(); }

} // namespace articulus_test::urdf_kinematics
