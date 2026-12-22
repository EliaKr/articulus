#include "../support/go2_fixture.hpp"
#include <articulus/articulus.hpp>

#include <array>
#include <clocale>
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

namespace articulus_test::urdf_parser
{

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

    // A two-link chain whose first link has mass `mass` (as written) and whose second link,
    // optionally without <inertial>, hangs from a revolute joint.
    std::string chain_urdf(const std::string& mass, bool massless_tip, const std::string& axis2)
    {
        const std::string inertial = "<inertial><mass value=\"" + mass
            + "\"/><inertia ixx=\"0.1\" ixy=\"0\" ixz=\"0\" iyy=\"0.1\" iyz=\"0\" "
              "izz=\"0.1\"/></inertial>";
        const std::string limit = "<limit lower=\"-1\" upper=\"1\" effort=\"1\" velocity=\"1\"/>";
        return "<robot name=\"t\"><link name=\"base\"/><link name=\"l1\">" + inertial
            + "</link><link name=\"tip\">" + (massless_tip ? std::string() : inertial)
            + "</link><joint name=\"j1\" type=\"revolute\"><parent link=\"base\"/><child "
              "link=\"l1\"/><axis xyz=\"0 0 1\"/>"
            + limit
            + "</joint><joint name=\"j2\" type=\"revolute\"><parent link=\"l1\"/><child "
              "link=\"tip\"/><origin xyz=\"0.3 0 0\"/><axis xyz=\""
            + axis2 + "\"/>" + limit + "</joint></robot>";
    }

    void test_numeric_attributes()
    {
        expect_near(
            articulus::total_mass(articulus::urdf::parse(chain_urdf("1.5", false, "0 1 0"))), 3.0,
            1e-15, "decimal mass");
        expect_near(
            articulus::total_mass(articulus::urdf::parse(chain_urdf(" 1.5e0 ", false, "0 1 0"))),
            3.0, 1e-15, "surrounding whitespace and an exponent are accepted");
        for (const char* text : { "1,5", "2kg", "1.5.2", "", "nan", "inf" }) {
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::urdf::parse(chain_urdf(text, false, "0 1 0")); },
                std::string("malformed mass '") + text + "' must fail");
        }

        // The C locale must not change how numbers are read.
        const char* previous = std::setlocale(LC_NUMERIC, nullptr);
        const std::string saved = previous != nullptr ? previous : "C";
        for (const char* name : { "de_DE.UTF-8", "de_DE.utf8", "el_GR.UTF-8", "el_GR.utf8" }) {
            if (std::setlocale(LC_NUMERIC, name) != nullptr) {
                const double mass = articulus::total_mass(
                    articulus::urdf::parse(chain_urdf("1.5", false, "0 1 0")));
                std::setlocale(LC_NUMERIC, saved.c_str());
                expect_near(mass, 3.0, 1e-15, "URDF numbers do not depend on the locale");
                break;
            }
        }
        std::setlocale(LC_NUMERIC, saved.c_str());
    }

    void test_joint_space_inertia_check()
    {
        expect_throws_as<std::invalid_argument>(
            [] { articulus::urdf::parse(chain_urdf("1", true, "0 1 0")); },
            "a massless link on a moving joint must fail");
        articulus::urdf::UrdfOptions kinematics_only;
        kinematics_only.check_inertia = false;
        const auto model = articulus::urdf::parse(chain_urdf("1", true, "0 1 0"), kinematics_only);
        expect(model.nv() == 2, "check_inertia = false loads the model");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::check_joint_space_inertia(model); },
            "check_joint_space_inertia rejects it");

        // Zero total mass is rejected by default (check_inertia=true) even for fixed-only robots.
        const char* massless_fixed = "<robot name=\"m\"><link name=\"base\"/></robot>";
        expect_throws_as<std::invalid_argument>(
            [&] { (void)articulus::urdf::parse(massless_fixed); },
            "zero total mass URDF must fail with check_inertia=true");
        expect(articulus::urdf::parse(massless_fixed, kinematics_only).num_bodies() == 1,
            "zero total mass URDF loads with check_inertia=false");

        // A massless link between two joints is fine when the child's inertia reaches the first
        // joint (a universal joint).
        const char* universal = R"xml(
<robot name="u">
  <link name="base"/><link name="cross"/>
  <link name="arm"><inertial><origin xyz="0 0 0.2"/><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial></link>
  <joint name="ux" type="revolute"><parent link="base"/><child link="cross"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="uy" type="revolute"><parent link="cross"/><child link="arm"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>)xml";
        expect(articulus::urdf::parse(universal).nv() == 2, "a universal joint loads");
    }

    // The full inertia tensor must be positive semi-definite, not only its diagonal; a
    // tensor that is so up to the file's printed rounding still loads.
    // <dynamics> belongs to joints that move: a fixed joint's is not read (a negative damping
    // there no longer fails), a revolute joint's still is.
    void test_fixed_joint_dynamics_are_ignored()
    {
        const auto robot = [](const std::string& type) {
            return std::string("<robot name=\"d\"><link name=\"base\"/><link name=\"tip\">")
                + "<inertial><mass value=\"1\"/><inertia ixx=\"0.1\" ixy=\"0\" ixz=\"0\" "
                + "iyy=\"0.1\" iyz=\"0\" izz=\"0.1\"/></inertial></link>"
                + "<joint name=\"j\" type=\"" + type + "\"><parent link=\"base\"/>"
                + "<child link=\"tip\"/><axis xyz=\"0 0 1\"/>"
                + (type == "fixed"
                        ? ""
                        : "<limit lower=\"-1\" upper=\"1\" effort=\"1\" velocity=\"1\"/>")
                + "<dynamics damping=\"-1\" friction=\"-1\"/></joint></robot>";
        };
        articulus::urdf::parse(robot("fixed"));
        expect_throws_as<std::invalid_argument>([&] { articulus::urdf::parse(robot("revolute")); },
            "a revolute joint's negative damping must fail");
    }

    // A mimic joint whose source is its own descendant names both joints.
    void test_mimic_source_after_its_joint()
    {
        const std::string inertial = "<inertial><mass value=\"1\"/><inertia ixx=\"0.1\" "
                                     "ixy=\"0\" ixz=\"0\" iyy=\"0.1\" iyz=\"0\" "
                                     "izz=\"0.1\"/></inertial>";
        const auto joint = [](const char* name, const char* parent, const char* child,
                               const char* extra) {
            return std::string("<joint name=\"") + name + "\" type=\"revolute\"><parent link=\""
                + parent + "\"/><child link=\"" + child
                + "\"/><axis xyz=\"0 0 1\"/><limit lower=\"-1\" upper=\"1\" effort=\"1\" "
                  "velocity=\"1\"/>"
                + extra + "</joint>";
        };
        const std::string xml = "<robot name=\"m\"><link name=\"base\"/><link name=\"a\">"
            + inertial + "</link><link name=\"b\">" + inertial + "</link>"
            + joint("first", "base", "a", "<mimic joint=\"second\"/>")
            + joint("second", "a", "b", "") + "</robot>";
        articulus::urdf::UrdfOptions options;
        options.constrain_mimic_joints = true;
        std::string message;
        try {
            articulus::urdf::parse(xml, options);
        } catch (const std::invalid_argument& error) {
            message = error.what();
        }
        expect(message.find("mimic joint first follows joint second") != std::string::npos,
            "a mimic joint behind its source names both joints, got: " + message);
    }

    void test_inertia_tensor_definiteness()
    {
        const auto link_with = [](const char* inertia) {
            return std::string(
                       "<robot name=\"i\"><link name=\"base\"><inertial><mass value=\"1\"/>")
                + "<inertia " + inertia + "/></inertial></link></robot>";
        };
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::urdf::parse(
                    link_with("ixx=\"1\" ixy=\"2\" ixz=\"0\" iyy=\"1\" iyz=\"0\" izz=\"1\""));
            },
            "an indefinite inertia with a non-negative diagonal must fail");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::urdf::parse(link_with(
                    "ixx=\"1\" ixy=\"0.6\" ixz=\"0.6\" iyy=\"1\" iyz=\"-0.6\" izz=\"1\""));
            },
            "an inertia with positive 2x2 minors but a negative determinant must fail");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::urdf::parse(
                    link_with("ixx=\"1\" ixy=\"1\" ixz=\"0\" iyy=\"1\" iyz=\"0\" izz=\"0.5\""));
            },
            "a PSD inertia violating the triangle inequality must fail");
        articulus::urdf::parse(
            link_with("ixx=\"1\" ixy=\"1\" ixz=\"0\" iyy=\"1\" iyz=\"0\" izz=\"2\""));
        articulus::urdf::parse(
            link_with("ixx=\"0.25\" ixy=\"0.5000001\" ixz=\"0\" iyy=\"1\" iyz=\"0\" izz=\"1.25\""));
        articulus::urdf::parse(
            link_with("ixx=\"0\" ixy=\"0\" ixz=\"0\" iyy=\"0\" iyz=\"0\" izz=\"0\""));
    }

    // An explicit floating joint behind a fixed joint from the root frees the base: with merged
    // fixed joints and free_floating_base no second free joint is added.
    void test_floating_joint_behind_a_fixed_root()
    {
        const char* text = R"xml(
<robot name="f">
  <link name="world"/><link name="base_frame"/>
  <link name="torso"><inertial><mass value="2"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial></link>
  <joint name="mount" type="fixed"><parent link="world"/><child link="base_frame"/></joint>
  <joint name="free" type="floating"><parent link="base_frame"/><child link="torso"/></joint>
</robot>)xml";
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = true;
        options.free_floating_base = true;
        const auto model = articulus::urdf::parse(text, options);
        expect(model.nq() == 7 && model.nv() == 6, "one free joint, not two");
        options.free_floating_base = false;
        const auto fixed = articulus::urdf::parse(text, options);
        expect(fixed.nq() == 7 && fixed.nv() == 6, "the explicit floating joint alone");
    }

    // load_file rejects what is not a regular file.
    void test_load_file_inputs()
    {
        expect_throws_as<std::runtime_error>(
            [] { articulus::urdf::load_file(ARTICULUS_ASSET_URDF_DIR); }, "a directory must fail");
        expect_throws_as<std::runtime_error>(
            [] {
                articulus::urdf::load_file(std::string(ARTICULUS_ASSET_URDF_DIR) + "/missing.urdf");
            },
            "a missing file must fail");
    }

    TestCases cases()
    {
        return {
            { "invalid_urdf_inputs", [] { test_invalid_urdf_inputs(); } },
            { "mimic_joints", [] { test_mimic_joints(); } },
            { "numeric_attributes", [] { test_numeric_attributes(); } },
            { "joint_space_inertia_check", [] { test_joint_space_inertia_check(); } },
            { "inertia_tensor_definiteness", [] { test_inertia_tensor_definiteness(); } },
            { "floating_joint_behind_a_fixed_root",
                [] { test_floating_joint_behind_a_fixed_root(); } },
            { "load_file_inputs", [] { test_load_file_inputs(); } },
            { "fixed_joint_dynamics_are_ignored", [] { test_fixed_joint_dynamics_are_ignored(); } },
            { "mimic_source_after_its_joint", [] { test_mimic_source_after_its_joint(); } },
        };
    }

} // namespace articulus_test::urdf_parser
