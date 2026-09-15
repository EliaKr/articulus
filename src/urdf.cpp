#include <articulus/io/urdf.hpp>

#include <tinyxml2.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace articulus::urdf
{
    namespace
    {

        using tinyxml2::XMLElement;

        bool optional_attribute(const XMLElement* element, const char* name, double& value)
        {
            if (element == nullptr || element->Attribute(name) == nullptr) {
                return false;
            }
            if (element->QueryDoubleAttribute(name, &value) != tinyxml2::XML_SUCCESS
                || !std::isfinite(value)) {
                throw std::runtime_error(std::string("Malformed URDF numeric attribute: ") + name);
            }
            return true;
        }

        double required_attribute(const XMLElement* element, const char* name)
        {
            double value = 0.0;
            if (!optional_attribute(element, name, value)) {
                throw std::runtime_error(std::string("URDF element is missing attribute: ") + name);
            }
            return value;
        }

        Vec3<double> vector_attribute(
            const XMLElement* element, const char* name, Vec3<double> fallback)
        {
            if (element == nullptr) {
                return fallback;
            }
            const char* text = element->Attribute(name);
            if (text == nullptr) {
                return fallback;
            }
            std::istringstream stream(text);
            Vec3<double> result;
            std::string extra;
            if (!(stream >> result.x >> result.y >> result.z) || (stream >> extra)
                || !std::isfinite(result.x) || !std::isfinite(result.y)
                || !std::isfinite(result.z)) {
                throw std::runtime_error(std::string("Malformed URDF vector attribute: ") + name);
            }
            return result;
        }

        SE3<double> origin_pose(const XMLElement* element)
        {
            if (element == nullptr) {
                return SE3<double>::identity();
            }
            const Vec3<double> xyz = vector_attribute(element, "xyz", { });
            const Vec3<double> rpy = vector_attribute(element, "rpy", { });
            const Mat3<double> rotation = Mat3<double>::rotation_z(rpy.z)
                * Mat3<double>::rotation_y(rpy.y) * Mat3<double>::rotation_x(rpy.x);
            return { SO3<double>(rotation), xyz };
        }

        SpatialInertia<double> link_inertia(const XMLElement* link)
        {
            const XMLElement* inertial = link->FirstChildElement("inertial");
            if (inertial == nullptr) {
                return { };
            }

            const XMLElement* mass_element = inertial->FirstChildElement("mass");
            const XMLElement* inertia_element = inertial->FirstChildElement("inertia");
            const double mass = required_attribute(mass_element, "value");
            if (mass < 0.0) {
                throw std::runtime_error("URDF link mass must be non-negative");
            }
            if (inertia_element == nullptr) {
                throw std::runtime_error("URDF inertial element is missing its inertia tensor");
            }

            const Mat3<double> inertia_inertial(required_attribute(inertia_element, "ixx"),
                required_attribute(inertia_element, "ixy"),
                required_attribute(inertia_element, "ixz"),
                required_attribute(inertia_element, "ixy"),
                required_attribute(inertia_element, "iyy"),
                required_attribute(inertia_element, "iyz"),
                required_attribute(inertia_element, "ixz"),
                required_attribute(inertia_element, "iyz"),
                required_attribute(inertia_element, "izz"));
            if (inertia_inertial(0, 0) < 0.0 || inertia_inertial(1, 1) < 0.0
                || inertia_inertial(2, 2) < 0.0) {
                throw std::runtime_error("URDF link inertia diagonal must be non-negative");
            }
            const SE3<double> inertial_origin = origin_pose(inertial->FirstChildElement("origin"));
            const Mat3<double> rotation = inertial_origin.rotation.matrix();
            const Mat3<double> inertia_link = rotation * inertia_inertial * rotation.transpose();
            return SpatialInertia<double>::from_com(
                mass, inertial_origin.translation, inertia_link);
        }

        struct LinkRecord
        {
            std::string name;
            SpatialInertia<double> inertia;
        };

        bool scalar_joint_type(const std::string& type)
        {
            return type == "revolute" || type == "continuous" || type == "prismatic";
        }

        JointLimits<double> joint_limits(const XMLElement* joint, const std::string& type)
        {
            JointLimits<double> result;
            const XMLElement* limit = joint->FirstChildElement("limit");
            if (limit == nullptr) {
                return result;
            }

            double lower = 0.0;
            double upper = 0.0;
            double velocity = 0.0;
            double effort = 0.0;
            const bool has_lower = optional_attribute(limit, "lower", lower);
            const bool has_upper = optional_attribute(limit, "upper", upper);
            const bool has_velocity = optional_attribute(limit, "velocity", velocity);
            const bool has_effort = optional_attribute(limit, "effort", effort);

            if (has_lower != has_upper) {
                throw std::runtime_error("URDF joint position limits require both lower and upper");
            }
            if ((has_lower || has_velocity || has_effort) && !scalar_joint_type(type)) {
                throw std::runtime_error(
                    "URDF position, velocity, and effort limits require a scalar joint");
            }
            if (type == "continuous" && has_lower) {
                throw std::runtime_error("URDF continuous joints cannot have position limits");
            }
            if (has_lower && lower > upper) {
                throw std::runtime_error("URDF joint lower limit exceeds its upper limit");
            }
            if (has_velocity && velocity < 0.0) {
                throw std::runtime_error("URDF joint velocity limit must be non-negative");
            }
            if (has_effort && effort < 0.0) {
                throw std::runtime_error("URDF joint effort limit must be non-negative");
            }

            result.has_position_limits = has_lower;
            result.position_lower = lower;
            result.position_upper = upper;
            result.has_velocity_limit = has_velocity;
            result.velocity = velocity;
            result.has_effort_limit = has_effort;
            result.effort = effort;
            return result;
        }

        void joint_dynamics(const XMLElement* joint, JointInfo<double>& info)
        {
            const XMLElement* dynamics = joint->FirstChildElement("dynamics");
            if (dynamics == nullptr) {
                return;
            }

            double damping = 0.0;
            double friction = 0.0;
            info.has_damping = optional_attribute(dynamics, "damping", damping);
            info.has_friction = optional_attribute(dynamics, "friction", friction);
            if (info.has_damping && damping < 0.0) {
                throw std::runtime_error("URDF joint damping must be non-negative");
            }
            if (info.has_friction && friction < 0.0) {
                throw std::runtime_error("URDF joint friction must be non-negative");
            }
            info.damping = damping;
            info.friction = friction;
        }

        struct JointRecord
        {
            std::string name;
            std::string parent;
            std::string child;
            std::string type;
            SE3<double> origin;
            Vec3<double> axis { 1.0, 0.0, 0.0 };
            JointInfo<double> info;
        };

        JointModel<double> joint_model(const JointRecord& joint)
        {
            if (joint.type == "fixed") {
                return JointModel<double>::fixed();
            }
            if (joint.type == "revolute") {
                return JointModel<double>::revolute(joint.axis);
            }
            if (joint.type == "continuous") {
                return JointModel<double>::continuous_rotation(joint.axis);
            }
            if (joint.type == "prismatic") {
                return JointModel<double>::prismatic(joint.axis);
            }
            if (joint.type == "planar") {
                return JointModel<double>::se2(joint.axis);
            }
            if (joint.type == "spherical") {
                return JointModel<double>::so3();
            }
            if (joint.type == "floating") {
                return JointModel<double>::se3();
            }
            throw std::runtime_error("Unsupported URDF joint type: " + joint.type);
        }

    } // namespace

    Model<double> parse(std::string_view xml)
    {
        tinyxml2::XMLDocument document;
        const auto status = document.Parse(xml.data(), xml.size());
        if (status != tinyxml2::XML_SUCCESS) {
            throw std::runtime_error(
                std::string("Could not parse URDF XML: ") + document.ErrorStr());
        }

        const XMLElement* robot = document.FirstChildElement("robot");
        if (robot == nullptr) {
            throw std::runtime_error("URDF is missing its robot element");
        }

        std::vector<LinkRecord> links;
        std::unordered_map<std::string, int> link_index;
        for (const XMLElement* link = robot->FirstChildElement("link"); link != nullptr;
            link = link->NextSiblingElement("link")) {
            const char* name = link->Attribute("name");
            if (name == nullptr || *name == '\0') {
                throw std::runtime_error("URDF link is missing its name");
            }
            if (!link_index.emplace(name, static_cast<int>(links.size())).second) {
                throw std::runtime_error(std::string("Duplicate URDF link: ") + name);
            }
            links.push_back({ name, link_inertia(link) });
        }
        if (links.empty()) {
            throw std::runtime_error("URDF contains no links");
        }

        std::vector<JointRecord> joints;
        std::vector<bool> is_child(links.size(), false);
        std::unordered_map<std::string, int> joint_index;
        for (const XMLElement* joint = robot->FirstChildElement("joint"); joint != nullptr;
            joint = joint->NextSiblingElement("joint")) {
            JointRecord record;
            const char* name = joint->Attribute("name");
            const char* type = joint->Attribute("type");
            const XMLElement* parent = joint->FirstChildElement("parent");
            const XMLElement* child = joint->FirstChildElement("child");
            if (name == nullptr || type == nullptr || parent == nullptr || child == nullptr) {
                throw std::runtime_error("URDF joint is missing name, type, parent, or child");
            }
            if (*name == '\0' || *type == '\0') {
                throw std::runtime_error("URDF joint name and type must not be empty");
            }
            record.name = name;
            record.type = type;
            if (!joint_index.emplace(record.name, static_cast<int>(joints.size())).second) {
                throw std::runtime_error("Duplicate URDF joint: " + record.name);
            }
            const char* parent_name = parent->Attribute("link");
            const char* child_name = child->Attribute("link");
            if (parent_name == nullptr || child_name == nullptr || *parent_name == '\0'
                || *child_name == '\0') {
                throw std::runtime_error("URDF joint parent/child is missing a link name");
            }
            record.parent = parent_name;
            record.child = child_name;
            if (link_index.find(record.parent) == link_index.end()
                || link_index.find(record.child) == link_index.end()) {
                throw std::runtime_error("URDF joint references an unknown link");
            }
            if (record.parent == record.child) {
                throw std::runtime_error("URDF joint cannot connect a link to itself");
            }
            const int child_index = link_index.at(record.child);
            if (is_child[child_index]) {
                throw std::runtime_error("URDF link has multiple parent joints: " + record.child);
            }
            record.origin = origin_pose(joint->FirstChildElement("origin"));
            const bool has_scalar_axis = scalar_joint_type(record.type);
            const bool has_planar_axis = record.type == "planar";
            record.axis = vector_attribute(joint->FirstChildElement("axis"), "xyz",
                has_scalar_axis || has_planar_axis ? Vec3<double> { 1.0, 0.0, 0.0 }
                                                   : Vec3<double> { })
                              .normalized();
            if (record.axis.squared_norm() == 0.0 && (has_scalar_axis || has_planar_axis)) {
                throw std::runtime_error("Non-fixed URDF joint has a zero axis");
            }
            record.info.name = record.name;
            record.info.limits = joint_limits(joint, record.type);
            joint_dynamics(joint, record.info);
            if (joint->FirstChildElement("mimic") != nullptr) {
                throw std::runtime_error(
                    "URDF mimic joints are not supported by the current model");
            }
            is_child[child_index] = true;
            joints.push_back(std::move(record));
        }

        int root = -1;
        for (int i = 0; i < static_cast<int>(links.size()); ++i) {
            if (!is_child[i]) {
                if (root >= 0) {
                    throw std::runtime_error("URDF contains multiple root links");
                }
                root = i;
            }
        }
        if (root < 0) {
            throw std::runtime_error("URDF contains no root link");
        }

        Model<double> result;
        result.add_root(links[root].name, links[root].inertia);
        std::unordered_map<std::string, int> body_index;
        body_index.emplace(links[root].name, 0);

        std::vector<bool> added(joints.size(), false);
        std::size_t added_count = 0;
        while (added_count < joints.size()) {
            bool progress = false;
            for (std::size_t i = 0; i < joints.size(); ++i) {
                if (added[i] || body_index.find(joints[i].parent) == body_index.end()) {
                    continue;
                }
                const JointRecord& joint = joints[i];
                const int index
                    = result.add_body(joint.child, body_index.at(joint.parent), joint_model(joint),
                        joint.origin, links[link_index.at(joint.child)].inertia, joint.info);
                body_index.emplace(joint.child, index);
                added[i] = true;
                ++added_count;
                progress = true;
            }
            if (!progress) {
                throw std::runtime_error("URDF joint graph is disconnected or cyclic");
            }
        }

        if (body_index.size() != links.size()) {
            throw std::runtime_error("URDF contains a link not connected to the root");
        }
        return result;
    }

    Model<double> load_file(const std::string& path)
    {
        std::ifstream stream(path);
        if (!stream) {
            throw std::runtime_error("Could not open URDF file: " + path);
        }
        std::ostringstream contents;
        contents << stream.rdbuf();
        return parse(contents.str());
    }

} // namespace articulus::urdf
