#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

#include <articulus/articulus.hpp>
#include <articulus/io/mjcf.hpp>
#include <articulus/io/urdf.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace articulus_test::mjcf
{
    namespace
    {

        using namespace articulus;

        constexpr double kPi = 3.14159265358979323846;

        void test_urdf_mjcf_dynamics_parity()
        {
            const std::string urdf_xml = R"XML(
<robot name="two_link">
  <link name="base"/>
  <link name="link1">
    <inertial>
      <origin xyz="0.1 -0.05 0.2" rpy="0 0 0"/>
      <mass value="2.5"/>
      <inertia ixx="0.08" ixy="0.01" ixz="-0.005" iyy="0.06" iyz="0.004" izz="0.05"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <origin xyz="0.0 0.15 -0.1" rpy="0 0 0"/>
      <mass value="1.4"/>
      <inertia ixx="0.03" ixy="-0.002" ixz="0.003" iyy="0.04" iyz="-0.001" izz="0.02"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="50" velocity="5"/>
    <dynamics damping="0.2" friction="0.1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0.4 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="30" velocity="4"/>
    <dynamics damping="0.15" friction="0.05"/>
  </joint>
</robot>
)XML";

            // MuJoCo fullinertia order is: ixx iyy izz ixy ixz iyz
            const std::string mjcf_xml = R"XML(
<mujoco model="two_link">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 0.5">
      <inertial pos="0.1 -0.05 0.2" mass="2.5" fullinertia="0.08 0.06 0.05 0.01 -0.005 0.004"/>
      <joint name="j1" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.2" frictionloss="0.1"/>
      <body name="link2" pos="0.4 0 0">
        <inertial pos="0.0 0.15 -0.1" mass="1.4" fullinertia="0.03 0.04 0.02 -0.002 0.003 -0.001"/>
        <joint name="j2" type="hinge" axis="0 0 1" range="-2.0 2.0" damping="0.15" frictionloss="0.05"/>
        <site name="tip" pos="0.3 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j1" ctrlrange="-1 1" gear="50"/>
    <general joint="j2" forcerange="-30 30"/>
  </actuator>
</mujoco>
)XML";

            const Model<double> m_urdf = articulus::urdf::parse(urdf_xml);
            const Model<double> m_mjcf = articulus::mjcf::parse(mjcf_xml);

            expect(m_urdf.nq() == 2 && m_mjcf.nq() == 2, "nq parity");
            expect(m_urdf.nv() == 2 && m_mjcf.nv() == 2, "nv parity");
            expect(m_mjcf.frame_index("tip") >= 0, "site frame registered");

            // Check limits & descriptive joint dynamics
            const auto lo = m_mjcf.lower_q_limits();
            const auto hi = m_mjcf.upper_q_limits();
            const auto eff = m_mjcf.effort_limits();
            expect_near(lo[0], -1.5, 1e-12, "j1 lower limit");
            expect_near(hi[1], 2.0, 1e-12, "j2 upper limit");
            expect_near(eff[0], 50.0, 1e-12, "j1 effort limit from motor ctrlrange*gear");
            expect_near(eff[1], 30.0, 1e-12, "j2 effort limit from general forcerange");

            const double q[2] = { 0.4, -0.7 };
            const double v[2] = { -0.5, 0.9 };
            const double a[2] = { 1.2, -0.8 };
            double tau_u[2] { }, tau_m[2] { }, a_u[2] { }, a_m[2] { }, M_u[4] { }, M_m[4] { };
            Workspace<double> ws_u(m_urdf), ws_m(m_mjcf);
            rnea(m_urdf, ws_u, q, v, a, tau_u);
            rnea(m_mjcf, ws_m, q, v, a, tau_m);
            aba(m_urdf, ws_u, q, v, tau_u, a_u);
            aba(m_mjcf, ws_m, q, v, tau_m, a_m);
            crba(m_urdf, ws_u, q, M_u);
            crba(m_mjcf, ws_m, q, M_m);

            for (int i = 0; i < 2; ++i) {
                expect_near(tau_u[i], tau_m[i], 1e-13, "rnea parity");
                expect_near(a_u[i], a_m[i], 1e-13, "aba parity");
                expect_near(a_m[i], a[i], 1e-13, "aba inverts rnea");
            }
            for (int i = 0; i < 4; ++i) {
                expect_near(M_u[i], M_m[i], 1e-13, "crba parity");
            }
        }

        void test_orientations_defaults_and_joint_pos_ref()
        {
            const std::string xml = R"XML(
<mujoco model="orient_defaults">
  <compiler angle="degree" eulerseq="xyz"/>
  <option gravity="0 0 -10"/>
  <default>
    <joint damping="0.5" armature="0.1" range="-90 90"/>
    <default class="arm">
      <joint damping="0.25" frictionloss="0.3"/>
    </default>
  </default>
  <worldbody>
    <body name="b1" pos="0 0 1" euler="0 0 90" childclass="arm">
      <inertial pos="0 0 -0.2" mass="2.0" diaginertia="0.1 0.1 0.1"/>
      <joint name="j1" type="hinge" pos="0 0 -0.2" axis="0 0 1" ref="90"/>
      <site name="s_quat" pos="1 0 0" quat="0.70710678 0 0 0.70710678"/>
      <site name="s_aa" pos="0 1 0" axisangle="0 1 0 90"/>
      <site name="s_xy" pos="0 0 0" xyaxes="0 1 0 -1 0 0"/>
      <site name="s_z" pos="0 0 0" zaxis="1 0 0"/>
    </body>
  </worldbody>
</mujoco>
)XML";
            articulus::mjcf::MjcfOptions opts;
            opts.apply_joint_dynamics = true;
            const Model<double> model = articulus::mjcf::parse(xml, opts);

            expect_near(model.gravity().z, -10.0, 1e-14, "custom option gravity");
            expect_near(model.armature()[0], 0.1, 1e-14, "inherited armature from root default");
            expect_near(model.damping()[0], 0.25, 1e-14, "overridden damping from childclass");
            expect_near(model.friction()[0], 0.3, 1e-14, "frictionloss from childclass");
            expect_near(model.lower_q_limits()[0], -0.5 * kPi, 1e-12, "degree range converted");
            expect_near(model.upper_q_limits()[0], 0.5 * kPi, 1e-12, "degree range converted");

            // At q = ref = pi/2, the body's world pose should match XML (pos=(0,0,1), rot=Rz(90°)).
            // And s_quat is at (1,0,0) in b1's XML frame -> world (0, 1, 1).
            Workspace<double> ws(model);
            const double q_ref[1] = { 0.5 * kPi };
            std::vector<SE3<double>> frames(static_cast<std::size_t>(model.num_frames()));
            forward_frame_kinematics(
                model, ws, q_ref, static_cast<SE3<double>*>(nullptr), frames.data());

            const SE3<double>& f_quat = frames[model.frame_index("s_quat")];
            expect_near(f_quat.translation.x, 0.0, 1e-12, "s_quat world x at q=ref");
            expect_near(f_quat.translation.y, 1.0, 1e-12, "s_quat world y at q=ref");
            expect_near(f_quat.translation.z, 1.0, 1e-12, "s_quat world z at q=ref");

            // At q = 0 (rotated -90° from XML), b1 has identity world rotation, so s_z has z-axis =
            // (1,0,0)
            const double q0[1] = { 0.0 };
            forward_frame_kinematics(
                model, ws, q0, static_cast<SE3<double>*>(nullptr), frames.data());
            const Mat3<double>& Rz = frames[model.frame_index("s_z")].rotation.matrix();
            expect_near(Rz(0, 2), 1.0, 1e-12, "zaxis x");
            expect_near(Rz(1, 2), 0.0, 1e-12, "zaxis y");
            expect_near(Rz(2, 2), 0.0, 1e-12, "zaxis z");
        }

        void test_multi_joint_body_and_inertia_from_geom()
        {
            // Walker/HalfCheetah-style 3-joint planar root + capsule leg with fromto + sphere head
            const std::string xml = R"XML(
<mujoco model="planar_walker">
  <compiler angle="radian" inertiafromgeom="true"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="torso" pos="0 0 1.2">
      <joint name="rootx" type="slide" axis="1 0 0"/>
      <joint name="rootz" type="slide" axis="0 0 1"/>
      <joint name="rooty" type="hinge" axis="0 1 0"/>
      <geom name="torso_geom" type="capsule" fromto="0 0 -0.2 0 0 0.2" size="0.07" mass="4.0"/>
      <body name="head" pos="0 0 0.35">
        <!-- fixed body merged into torso -->
        <geom name="head_geom" type="sphere" size="0.1" mass="1.0"/>
      </body>
      <body name="thigh" pos="0 0 -0.2">
        <joint name="hip" type="ball"/>
        <geom name="thigh_geom" type="cylinder" size="0.05 0.2" density="1000"/>
      </body>
    </body>
  </worldbody>
</mujoco>
)XML";
            const Model<double> model = articulus::mjcf::parse(xml);
            // 2 slides (2) + 1 hinge (1) + 1 ball (nq=4, nv=3) -> nq=7, nv=6
            expect(model.nq() == 7 && model.nv() == 6, "multi-joint + ball dimensions");
            expect(model.frame_index("head") >= 0, "merged fixed body preserved as frame");

            // Torso mass = 4.0 (capsule) + 1.0 (merged head sphere) = 5.0 kg
            const int torso_b = model.body_index("torso");
            expect_near(model.inertia()[torso_b].mass, 5.0, 1e-12, "merged inertiafromgeom mass");
            // CoM of (4 kg at z=0) + (1 kg at z=0.35) = z=0.07
            expect_near(model.inertia()[torso_b].center.z, 0.07, 1e-12, "merged CoM");

            // Verify ABA inverts RNEA
            std::vector<double> q(model.nq(), 0.0), v(model.nv(), 0.2), a(model.nv(), -0.3);
            neutral(model, q.data());
            q[0] = 0.3;
            q[1] = -0.1;
            q[2] = 0.25;
            std::vector<double> tau(model.nv()), a_out(model.nv());
            Workspace<double> ws(model);
            rnea(model, ws, q.data(), v.data(), a.data(), tau.data());
            aba(model, ws, q.data(), v.data(), tau.data(), a_out.data());
            for (int i = 0; i < model.nv(); ++i) {
                expect_near(a_out[i], a[i], 1e-12, "multi-joint aba inverts rnea");
            }
        }

        void test_mimic_equality_and_free_floating_and_include()
        {
            const std::string xml = R"XML(
<mujoco model="gripper">
  <compiler angle="radian"/>
  <worldbody>
    <body name="palm" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <body name="left_finger" pos="0 0.04 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="j_left" type="slide" axis="0 1 0"/>
      </body>
      <body name="right_finger" pos="0 -0.04 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="j_right" type="slide" axis="0 1 0"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="j_right" joint2="j_left" polycoef="0 -1 0 0 0"/>
  </equality>
</mujoco>
)XML";
            // Default rejects equality joint without mimic flag
            expect_throws_as<std::invalid_argument>(
                [&] { (void)articulus::mjcf::parse(xml); }, "rejects unflagged equality joint");

            articulus::mjcf::MjcfOptions opts;
            opts.constrain_mimic_joints = true;
            opts.free_floating_base = true;
            const Model<double> model = articulus::mjcf::parse(xml, opts);
            // free base (nq=7, nv=6) + 1 independent finger (nq=1, nv=1)
            expect(model.nq() == 8 && model.nv() == 7, "free base + mimic gripper dims");
            expect(model.mimic_joints().size() == 1, "one mimic joint registered");

            // Test <include file="..."/> from disk
            const auto tmp_dir = std::filesystem::temp_directory_path() / "articulus_mjcf_test";
            std::filesystem::create_directories(tmp_dir);
            {
                std::ofstream f(tmp_dir / "part.xml");
                f << R"XML(<mujoco><worldbody><body name="pend" pos="0 0 1">
                    <inertial pos="0 0 -0.5" mass="1.5" diaginertia="0.05 0.05 0.05"/>
                    <joint name="j" type="hinge" axis="0 1 0"/>
                </body></worldbody></mujoco>)XML";
            }
            {
                std::ofstream f(tmp_dir / "main.xml");
                f << R"XML(<mujoco model="inc"><include file="part.xml"/></mujoco>)XML";
            }
            const Model<double> inc_model
                = articulus::mjcf::load_file((tmp_dir / "main.xml").string());
            expect(inc_model.nq() == 1 && inc_model.nv() == 1, "included file parsed");
            expect_near(inc_model.inertia()[inc_model.body_index("pend")].mass, 1.5, 1e-12,
                "included body mass");
            std::filesystem::remove_all(tmp_dir);
        }

        void test_include_order_and_security_and_validation()
        {
            const auto tmp_dir = std::filesystem::temp_directory_path() / "articulus_mjcf_sec_test";
            std::filesystem::remove_all(tmp_dir);
            std::filesystem::create_directories(tmp_dir / "sub");
            // 1. Include preserves child order (j1 before j2 before j3)
            {
                std::ofstream f(tmp_dir / "sub" / "joints.xml");
                f << R"XML(<mujoco>
                  <body name="b1" pos="0 0 1">
                    <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                    <joint name="j1" type="hinge" axis="0 0 1"/>
                  </body>
                  <body name="b2" pos="0 0 2">
                    <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                    <joint name="j2" type="hinge" axis="0 0 1"/>
                  </body>
                  <body name="b3" pos="0 0 3">
                    <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                    <joint name="j3" type="hinge" axis="0 0 1"/>
                  </body>
                </mujoco>)XML";
            }
            {
                std::ofstream f(tmp_dir / "ordered.xml");
                f << R"XML(<mujoco><worldbody><include file="sub/joints.xml"/></worldbody></mujoco>)XML";
            }
            const Model<double> ordered
                = articulus::mjcf::load_file((tmp_dir / "ordered.xml").string());
            expect(ordered.body_index("b1") < ordered.body_index("b2")
                    && ordered.body_index("b2") < ordered.body_index("b3"),
                "included children keep original XML order");

            // 2. String-only parse rejects <include>
            expect_throws_as<std::invalid_argument>(
                [] {
                    (void)articulus::mjcf::parse(
                        R"XML(<mujoco><include file="foo.xml"/></mujoco>)XML");
                },
                "string-only parse rejects <include>");

            // 3. Absolute path and parent-directory traversal rejected
            {
                std::ofstream f(tmp_dir / "abs.xml");
                f << "<mujoco><include file=\"" << (tmp_dir / "sub" / "joints.xml").string()
                  << "\"/></mujoco>";
            }
            expect_throws_as<std::invalid_argument>(
                [&] { (void)articulus::mjcf::load_file((tmp_dir / "abs.xml").string()); },
                "absolute <include> path rejected");
            {
                std::ofstream f(tmp_dir / "sub" / "escape.xml");
                f << R"XML(<mujoco><include file="../ordered.xml"/></mujoco>)XML";
            }
            expect_throws_as<std::invalid_argument>(
                [&] {
                    (void)articulus::mjcf::load_file((tmp_dir / "sub" / "escape.xml").string());
                },
                "escaping <include> path rejected");

            // 4. Root self-include cycle detected
            {
                std::ofstream f(tmp_dir / "self.xml");
                f << R"XML(<mujoco><include file="self.xml"/></mujoco>)XML";
            }
            expect_throws_as<std::invalid_argument>(
                [&] { (void)articulus::mjcf::load_file((tmp_dir / "self.xml").string()); },
                "self-include cycle rejected");
            std::filesystem::remove_all(tmp_dir);

            // 5. Element orientation overrides <default> orientation; <default class> merges
            const std::string def_override_xml = R"XML(
<mujoco>
  <compiler angle="degree"/>
  <default>
    <default class="c">
      <geom euler="0 0 90"/>
      <joint damping="0.5"/>
    </default>
    <default class="c">
      <joint armature="0.2"/>
    </default>
  </default>
  <worldbody>
    <body name="b" childclass="c">
      <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
      <joint name="j" type="hinge" axis="0 0 1"/>
      <geom name="g" type="capsule" fromto="0 0 0 0 0 2" size="0.1"/>
      <site name="s" pos="0 0 0" quat="1 0 0 0"/>
    </body>
  </worldbody>
</mujoco>)XML";
            articulus::mjcf::MjcfOptions opts;
            opts.apply_joint_dynamics = true;
            opts.add_geom_frames = true;
            const Model<double> dm = articulus::mjcf::parse(def_override_xml, opts);
            expect_near(dm.damping()[0], 0.5, 1e-12, "merged default class keeps damping");
            expect_near(dm.armature()[0], 0.2, 1e-12, "merged default class adds armature");
            const int g_idx = dm.frame_index("g");
            expect(g_idx >= 0, "geom frame exists");
            Workspace<double> dws(dm);
            const double q0[1] = { 0.0 };
            std::vector<SE3<double>> dframes(static_cast<std::size_t>(dm.num_frames()));
            forward_frame_kinematics(
                dm, dws, q0, static_cast<SE3<double>*>(nullptr), dframes.data());
            expect_near(dframes[static_cast<std::size_t>(g_idx)].translation.z, 1.0, 1e-12,
                "fromto geom frame preserves midpoint pose");

            // 6. Same-body mimic (j2 mimics earlier j1 on same body) succeeds
            const std::string same_body_mimic = R"XML(
<mujoco>
  <worldbody>
    <body name="b">
      <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
      <joint name="j1" type="slide" axis="1 0 0"/>
      <joint name="j2" type="slide" axis="0 1 0"/>
    </body>
  </worldbody>
  <equality><joint joint1="j2" joint2="j1" polycoef="0 1"/></equality>
</mujoco>)XML";
            articulus::mjcf::MjcfOptions mopts;
            mopts.constrain_mimic_joints = true;
            const Model<double> sm = articulus::mjcf::parse(same_body_mimic, mopts);
            expect(sm.nq() == 1 && sm.mimic_joints().size() == 1, "same-body mimic succeeds");

            // 7. Physical, equality, eulerseq, and zero-mass validation
            expect_throws_as<std::invalid_argument>(
                [] {
                    (void)articulus::mjcf::parse(R"XML(
<mujoco><compiler eulerseq="Xyz"/><worldbody>
  <body name="b" euler="0 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
</worldbody></mujoco>)XML");
                },
                "mixed-case eulerseq rejected");
            expect_throws_as<std::invalid_argument>(
                [] {
                    (void)articulus::mjcf::parse(R"XML(
<mujoco><worldbody>
  <body name="b"><inertial pos="0 0 0" mass="-1" diaginertia="0.1 0.1 0.1"/></body>
</worldbody></mujoco>)XML");
                },
                "negative mass rejected");
            expect_throws_as<std::invalid_argument>(
                [] {
                    (void)articulus::mjcf::parse(R"XML(
<mujoco><worldbody>
  <body name="b"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 2 0 0"/></body>
</worldbody></mujoco>)XML");
                },
                "non-PSD inertia rejected");
            expect_throws_as<std::invalid_argument>(
                [] {
                    (void)articulus::mjcf::parse(R"XML(
<mujoco><worldbody>
  <body name="b">
    <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
    <joint name="j" type="hinge" axis="0 0 1" range="1 -1"/>
  </body>
</worldbody></mujoco>)XML");
                },
                "inverted range rejected");
            expect_throws_as<std::invalid_argument>(
                [] {
                    (void)articulus::mjcf::parse(R"XML(
<mujoco><worldbody>
  <body name="b">
    <inertial pos="0 0 0" mass="0" diaginertia="0 0 0"/>
  </body>
</worldbody></mujoco>)XML");
                },
                "zero total mass rejected by default");
        }

        void test_malformed_inputs_and_autonaming()
        {
            const auto reject = [](const char* xml, const char* msg) {
                expect_throws_as<std::invalid_argument>(
                    [&] { (void)articulus::mjcf::parse(xml); }, msg);
            };

            // Malformed numeric lists & non-finite values & booleans
            reject(R"XML(<mujoco><worldbody>
              <body name="b" pos="1 abc 3"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "malformed numeric list in pos");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" pos="1 2"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "wrong vec3 count in pos");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><inertial pos="0 0 0" mass="1 2" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "extra number in scalar mass");
            reject(R"XML(<mujoco><worldbody>
              <body name="b">
                <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                <joint name="j" type="hinge" axis="0 0 1" limited="maybe" range="-1 1"/>
              </body>
            </worldbody></mujoco>)XML",
                "malformed boolean in limited");

            // Invalid eulerseq (wrong length, invalid axis character)
            reject(R"XML(<mujoco><compiler eulerseq="xy"/><worldbody>
              <body name="b" euler="0 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "eulerseq length != 3");
            reject(R"XML(<mujoco><compiler eulerseq="xyw"/><worldbody>
              <body name="b" euler="0 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "eulerseq invalid axis char");

            // Orientation errors: conflicting, zaxis, quat, axisangle, xyaxes
            reject(R"XML(<mujoco><worldbody>
              <body name="b" quat="1 0 0 0" euler="0 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "conflicting orientation attributes");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" zaxis="0 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "zero zaxis");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" quat="1 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "quat wrong count");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" quat="0 0 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "quat zero norm");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" axisangle="1 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "axisangle wrong count");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" axisangle="0 0 0 90"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "axisangle zero axis");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" xyaxes="1 0 0 0 1"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "xyaxes wrong count");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" xyaxes="0 0 0 0 1 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "xyaxes zero x-axis");
            reject(R"XML(<mujoco><worldbody>
              <body name="b" xyaxes="1 0 0 2 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/></body>
            </worldbody></mujoco>)XML",
                "xyaxes collinear axes");

            // Geom fromto, size, mass, density
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="capsule" fromto="0 0 0 1 0" size="0.1"/></body>
            </worldbody></mujoco>)XML",
                "fromto wrong count");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="capsule" fromto="1 2 3 1 2 3" size="0.1"/></body>
            </worldbody></mujoco>)XML",
                "fromto coincident endpoints");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="sphere"/></body>
            </worldbody></mujoco>)XML",
                "sphere geom missing size");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="box" size="0.1 0.2"/></body>
            </worldbody></mujoco>)XML",
                "box geom wrong size count");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="ellipsoid" size="0.1 0.2"/></body>
            </worldbody></mujoco>)XML",
                "ellipsoid geom wrong size count");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="sphere" size="-0.1"/></body>
            </worldbody></mujoco>)XML",
                "negative geom size");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="sphere" size="0.1" mass="-1"/></body>
            </worldbody></mujoco>)XML",
                "negative geom mass");
            reject(R"XML(<mujoco><worldbody>
              <body name="b"><geom type="sphere" size="0.1" density="-10"/></body>
            </worldbody></mujoco>)XML",
                "negative geom density");

            // Joint validation: zero axis, negative dynamics, unsupported type
            reject(R"XML(<mujoco><worldbody>
              <body name="b">
                <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                <joint name="j" type="hinge" axis="0 0 0"/>
              </body>
            </worldbody></mujoco>)XML",
                "zero joint axis");
            reject(R"XML(<mujoco><worldbody>
              <body name="b">
                <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                <joint name="j" type="hinge" axis="0 0 1" armature="-0.1"/>
              </body>
            </worldbody></mujoco>)XML",
                "negative joint armature");
            reject(R"XML(<mujoco><worldbody>
              <body name="b">
                <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                <joint name="j" type="hinge" axis="0 0 1" damping="-0.1"/>
              </body>
            </worldbody></mujoco>)XML",
                "negative joint damping");
            reject(R"XML(<mujoco><worldbody>
              <body name="b">
                <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                <joint name="j" type="hinge" axis="0 0 1" frictionloss="-0.1"/>
              </body>
            </worldbody></mujoco>)XML",
                "negative joint frictionloss");
            reject(R"XML(<mujoco><worldbody>
              <body name="b">
                <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
                <joint name="j" type="universal"/>
              </body>
            </worldbody></mujoco>)XML",
                "unsupported joint type");

            // <include> without file attribute via load_file
            const auto tmp_dir = std::filesystem::temp_directory_path() / "articulus_mjcf_nofile";
            std::filesystem::remove_all(tmp_dir);
            std::filesystem::create_directories(tmp_dir);
            {
                std::ofstream f(tmp_dir / "missing_file.xml");
                f << R"XML(<mujoco><include/></mujoco>)XML";
            }
            expect_throws_as<std::invalid_argument>(
                [&] { (void)articulus::mjcf::load_file((tmp_dir / "missing_file.xml").string()); },
                "<include> without file attribute rejected");
            std::filesystem::remove_all(tmp_dir);

            // Auto-naming of unnamed bodies and joints (including unnamed <freejoint/>)
            const std::string unnamed_xml = R"XML(
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <freejoint/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.1 0.1 0.1"/>
      <body pos="0 0 -0.5">
        <joint type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
        <body pos="0 0 -0.5">
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.5" diaginertia="0.02 0.02 0.02"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>)XML";
            const Model<double> auto_model = articulus::mjcf::parse(unnamed_xml);
            expect(auto_model.num_bodies() == 4, "world + 3 unnamed bodies");
            expect(auto_model.nq() == 9 && auto_model.nv() == 8,
                "unnamed freejoint + hinge + slide dims");
            expect(!auto_model.body_name(1).empty() && !auto_model.body_name(2).empty()
                    && !auto_model.body_name(3).empty(),
                "auto-named bodies are non-empty");
            expect(auto_model.body_name(1) != auto_model.body_name(2)
                    && auto_model.body_name(2) != auto_model.body_name(3),
                "auto-named bodies are distinct");
        }

        void test_official_menagerie_assets()
        {
#if defined(ARTICULUS_ASSET_MJCF_DIR)
            const std::filesystem::path mjcf_dir(ARTICULUS_ASSET_MJCF_DIR);
            struct AssetSpec
            {
                const char* rel_path;
                bool constrain_mimic;
                int expected_nq;
                int expected_nv;
                std::size_t expected_mimics;
                double expected_mass;
                const char* required_frame;
            };
            const AssetSpec specs[] = {
                { "go2/go2.xml", false, 19, 18, 0, 15.21, "imu" },
                { "panda/panda.xml", true, 8, 8, 1, 17.45, "hand" },
                { "ur5e/ur5e.xml", false, 6, 6, 0, 20.99, "attachment_site" },
                { "humanoid/humanoid.xml", false, 28, 27, 0, 40.84, "head" },
            };

            for (const AssetSpec& spec : specs) {
                const auto path = mjcf_dir / spec.rel_path;
                expect(std::filesystem::exists(path),
                    std::string("MJCF asset exists: ") + spec.rel_path);

                articulus::mjcf::MjcfOptions opts;
                opts.constrain_mimic_joints = spec.constrain_mimic;
                opts.apply_joint_dynamics = true;
                const Model<double> model = articulus::mjcf::load_file(path.string(), opts);

                expect(model.nq() == spec.expected_nq, std::string(spec.rel_path) + " expected nq");
                expect(model.nv() == spec.expected_nv, std::string(spec.rel_path) + " expected nv");
                expect(model.mimic_joints().size() == spec.expected_mimics,
                    std::string(spec.rel_path) + " expected mimic count");
                expect(model.frame_index(spec.required_frame) >= 0,
                    std::string(spec.rel_path) + " has frame " + spec.required_frame);

                double total_mass = 0.0;
                for (int b = 0; b < model.num_bodies(); ++b) {
                    total_mass += model.inertia()[static_cast<std::size_t>(b)].mass;
                }
                expect_near(total_mass, spec.expected_mass, 0.05,
                    std::string(spec.rel_path) + " total mass");

                // Verify ABA inverts RNEA and CRBA agrees with RNEA mass matrix at a non-zero state
                std::vector<double> q(static_cast<std::size_t>(model.nq()), 0.0);
                std::vector<double> v(static_cast<std::size_t>(model.nv()), 0.0);
                std::vector<double> a(static_cast<std::size_t>(model.nv()), 0.0);
                std::vector<double> zeros(static_cast<std::size_t>(model.nv()), 0.0);
                neutral(model, q.data());
                for (int i = 0; i < model.nv(); ++i) {
                    v[static_cast<std::size_t>(i)] = 0.15 * std::sin(0.7 * (i + 1));
                    a[static_cast<std::size_t>(i)] = 0.25 * std::cos(0.5 * (i + 1));
                }
                std::vector<double> q_pert(static_cast<std::size_t>(model.nq()), 0.0);
                integrate(model, q.data(), v.data(), 1.0, q_pert.data());

                Workspace<double> ws(model);
                std::vector<double> tau(static_cast<std::size_t>(model.nv()));
                std::vector<double> a_rec(static_cast<std::size_t>(model.nv()));
                rnea(model, ws, q_pert.data(), v.data(), a.data(), tau.data());
                aba(model, ws, q_pert.data(), v.data(), tau.data(), a_rec.data());
                for (int i = 0; i < model.nv(); ++i) {
                    expect_near(a_rec[static_cast<std::size_t>(i)], a[static_cast<std::size_t>(i)],
                        1e-11, std::string(spec.rel_path) + " aba inverts rnea");
                }

                // CRBA symmetry + M*a == rnea(q, 0, a) - rnea(q, 0, 0)
                std::vector<double> M(static_cast<std::size_t>(model.nv() * model.nv()), 0.0);
                std::vector<double> tau_a(static_cast<std::size_t>(model.nv()));
                std::vector<double> tau_0(static_cast<std::size_t>(model.nv()));
                crba(model, ws, q_pert.data(), M.data());
                rnea(model, ws, q_pert.data(), zeros.data(), a.data(), tau_a.data());
                rnea(model, ws, q_pert.data(), zeros.data(), zeros.data(), tau_0.data());
                for (int i = 0; i < model.nv(); ++i) {
                    double ma = 0.0;
                    for (int j = 0; j < model.nv(); ++j) {
                        const double mij = M[static_cast<std::size_t>(i * model.nv() + j)];
                        const double mji = M[static_cast<std::size_t>(j * model.nv() + i)];
                        expect_near(mij, mji, 1e-12, std::string(spec.rel_path) + " CRBA symmetry");
                        ma += mij * a[static_cast<std::size_t>(j)];
                    }
                    expect_near(ma,
                        tau_a[static_cast<std::size_t>(i)] - tau_0[static_cast<std::size_t>(i)],
                        1e-11, std::string(spec.rel_path) + " CRBA matches RNEA");
                }
            }
#endif
        }

    } // namespace

    TestCases cases()
    {
        return {
            { "urdf_mjcf_dynamics_parity", &test_urdf_mjcf_dynamics_parity },
            { "orientations_defaults_and_joint_pos_ref",
                &test_orientations_defaults_and_joint_pos_ref },
            { "multi_joint_body_and_inertia_from_geom",
                &test_multi_joint_body_and_inertia_from_geom },
            { "mimic_equality_and_free_floating_and_include",
                &test_mimic_equality_and_free_floating_and_include },
            { "include_order_and_security_and_validation",
                &test_include_order_and_security_and_validation },
            { "malformed_inputs_and_autonaming", &test_malformed_inputs_and_autonaming },
            { "official_menagerie_assets", &test_official_menagerie_assets },
        };
    }

} // namespace articulus_test::mjcf
